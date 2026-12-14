//! Exposes extension capabilities and executes requests that belong to them.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Result;
use async_trait::async_trait;
use futures::FutureExt;
use oi_kit_agent::tool_call_state::pending_tool_requests as pending_local_requests;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, ContentBlock, Role, Tool, ToolAnnotations,
};

use crate::agents::extension::{ExtensionConfig, ExtensionInfo};
use crate::agents::extension_manager::{get_tool_owner, McpLease};
use crate::agents::extension_runtime::{ExtensionSource, ToolCallBatch};
use crate::agents::reply_parts::is_tool_visible_to_model;
use crate::agents::state_machine::{
    applied, messages_since_kickoff, not_applicable, Emitter, GooseEffect, Operation,
    OperationResult,
};
use crate::agents::tool_deferral::{dispatcher, stub, ToolDeferralStrategy, SCHEMA_LOADED_FOR};
use crate::agents::tool_execution::ToolCallResult;
use crate::agents::tool_snapshot::ToolSnapshot;
use crate::agents::AgentEvent;
use crate::agents::StateMachineServices;
use crate::conversation::message::{ActionRequiredData, Message, MessageContent, ToolRequest};
use crate::conversation::Conversation;
use crate::session::Session;

pub(super) const EXPIRED_APPROVAL_RESPONSE: &str =
    "Tool approval expired because the advertised tools are no longer available. Request the tool again.";
use std::sync::{Arc, Mutex as StdMutex};
use tracing_futures::Instrument;

const ENABLE_TOOLS: &str = "enable_tools";
const FIND_TOOLS: &str = "find_tools";

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct EnableToolsParams {
    /// Exact MCP tool names to make available on the next response.
    tool_names: Vec<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct FindToolsParams {
    /// A word, a phrase, or an extension name.
    query: String,
}

fn find_tools_tool() -> Result<Tool> {
    let schema: rmcp::model::JsonObject = serde_json::from_value(serde_json::to_value(
        schemars::schema_for!(FindToolsParams),
    )?)?;
    Ok(Tool::new(
        FIND_TOOLS,
        "List the tools that match a word, a phrase, or an extension name. It returns names and \
         one-line descriptions and does not run anything; call enable_tools with one of the names \
         to see the arguments it takes.",
        schema,
    )
    .annotate(ToolAnnotations::new().read_only(true)))
}

/// The first line of a description, trimmed to something that fits a list.
fn one_line(description: &str, limit: usize) -> String {
    let line = description
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default();
    if line.chars().count() <= limit {
        return line.to_string();
    }
    let mut cut: String = line.chars().take(limit.saturating_sub(1)).collect();
    cut.push('…');
    cut
}

fn enable_tools_tool() -> Result<Tool> {
    let schema: rmcp::model::JsonObject = serde_json::from_value(serde_json::to_value(
        schemars::schema_for!(EnableToolsParams),
    )?)?;
    Ok(Tool::new(
        ENABLE_TOOLS,
        "Load the argument schema of a tool named in the system instructions. It returns the definition and does \
         not run the tool; the tool was already callable without this call, so only ask when you need to know its \
         arguments.",
        schema,
    )
    .annotate(ToolAnnotations::new().read_only(true)))
}

/// The tools whose definitions an earlier `enable_tools` in this conversation already
/// returned. Asking for one a second time says so rather than restating the schema: the
/// definition is already in the transcript, and repeating it spends the context twice.
fn described_tools(conversation: &Conversation) -> HashSet<String> {
    let mut requests = HashSet::new();
    let mut described = HashSet::new();
    for content in conversation
        .messages()
        .iter()
        .flat_map(|message| &message.content)
    {
        match content {
            MessageContent::ToolRequest(request)
                if request
                    .tool_call
                    .as_ref()
                    .is_ok_and(|call| call.name == ENABLE_TOOLS) =>
            {
                requests.insert(&request.id);
            }
            MessageContent::ToolResponse(response) if requests.remove(&response.id) => {
                let Ok(result) = &response.tool_result else {
                    continue;
                };
                if result.is_error == Some(true) {
                    continue;
                }
                let Some(value) = result.structured_content.as_ref() else {
                    continue;
                };
                // `tools` is the shape a definition comes back in; `enabled` is the
                // name-only shape older transcripts carry, and it described them too.
                if let Some(tools) = value["tools"].as_array() {
                    described.extend(
                        tools
                            .iter()
                            .filter_map(|tool| tool["name"].as_str().map(str::to_string)),
                    );
                }
                if let Some(names) = value["enabled"].as_array() {
                    described.extend(
                        names
                            .iter()
                            .filter_map(|name| name.as_str().map(str::to_string)),
                    );
                }
            }
            _ => {}
        }
    }
    // A call to a stand-in answers with the definition and names the tool it described;
    // that load counts exactly like an `enable_tools` one.
    for content in conversation
        .messages()
        .iter()
        .flat_map(|message| &message.content)
    {
        let MessageContent::ToolResponse(response) = content else {
            continue;
        };
        let Ok(result) = &response.tool_result else {
            continue;
        };
        let Some(value) = result.structured_content.as_ref() else {
            continue;
        };
        if let Some(name) = value[SCHEMA_LOADED_FOR].as_str() {
            described.insert(name.to_string());
        }
    }
    described
}

fn platform_notification(result: &CallToolResult) -> Option<rmcp::model::ServerNotification> {
    let notification = result.meta.as_ref()?.0.get("platform_notification")?;
    let method = notification.get("method")?.as_str()?;
    Some(rmcp::model::ServerNotification::CustomNotification(
        rmcp::model::CustomNotification::new(
            method.to_string(),
            notification.get("params").cloned(),
        ),
    ))
}

pub(super) fn tool_span(tool_name: &str, tool_call_id: &str, session_id: &str) -> tracing::Span {
    tracing::info_span!(
        target: "goose::state_machine",
        "execute_tool",
        "gen_ai.operation.name" = "execute_tool",
        "gen_ai.tool.name" = %tool_name,
        "gen_ai.tool.call.id" = %tool_call_id,
        "gen_ai.conversation.id" = %session_id,
        "gen_ai.tool.call.arguments" = tracing::field::Empty,
        "gen_ai.tool.call.result" = tracing::field::Empty,
        "error.type" = tracing::field::Empty,
        session.id = %session_id,
    )
}

fn with_telemetry(result: ToolCallResult, span: tracing::Span) -> ToolCallResult {
    let future = async move {
        let result =
            crate::agents::large_response_handler::process_tool_response(result.result.await);
        crate::agents::gen_ai_telemetry::record_tool_result(&tracing::Span::current(), &result);
        match &result {
            Ok(result) if result.is_error == Some(true) => {
                tracing::Span::current().record("error.type", "tool_error");
            }
            Err(_) => {
                tracing::Span::current().record("error.type", "tool_execution_error");
            }
            _ => {}
        }
        result
    }
    .instrument(span);
    ToolCallResult {
        notification_stream: result.notification_stream,
        action_required_stream: result.action_required_stream,
        result: Box::new(future.boxed()),
    }
}

pub(super) fn advertised_working_dir(
    tool_snapshot: &StdMutex<Option<Arc<ToolSnapshot>>>,
    session: &Session,
) -> PathBuf {
    tool_snapshot
        .lock()
        .expect("tool snapshot unavailable")
        .as_ref()
        .filter(|tools| tools.scope_id() == session.id)
        .and_then(|tools| tools.working_dir())
        .map_or_else(|| session.working_dir.clone(), Path::to_path_buf)
}

/// Goose's view of the session's MCP extensions: the lease shared through the
/// [`ToolSnapshot`], minus tools a platform extension already provides and
/// deferred tools the model has not enabled yet.
pub struct GooseExtensions {
    services: Arc<StateMachineServices>,
    tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
    deferral: Arc<ToolDeferral>,
}

impl GooseExtensions {
    pub fn new(
        services: Arc<StateMachineServices>,
        tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
        deferral: Arc<ToolDeferral>,
    ) -> Self {
        Self {
            services,
            tools,
            deferral,
        }
    }

    async fn snapshot(&self, session: &Session) -> Result<Arc<ToolSnapshot>> {
        ToolSnapshot::for_session(&self.tools, &self.services, &session.id).await
    }
}

#[async_trait]
impl ExtensionSource<Session, ExtensionConfig> for GooseExtensions {
    async fn advertise(&self, session: &Session) -> Result<McpLease> {
        Ok(self.snapshot(session).await?.mcp.clone())
    }

    async fn advertised(
        &self,
        session: &Session,
        conversation: &Conversation,
    ) -> Result<Option<McpLease>> {
        let tools = self
            .tools
            .lock()
            .expect("tool snapshot unavailable")
            .clone();
        if let Some(tools) = tools {
            return Ok(Some(tools.mcp.clone()));
        }
        let messages = messages_since_kickoff(conversation)?;
        let pending = pending_tool_requests(messages);
        if !requests_can_resolve_tools(messages, executed(&pending)) {
            return Ok(None);
        }
        self.advertise(session).await.map(Some)
    }

    async fn tools(&self, session: &Session, lease: &McpLease) -> Result<Vec<Tool>> {
        let snapshot = self.snapshot(session).await?;
        let platform_names: HashSet<_> = snapshot
            .platform_tools()
            .await
            .into_iter()
            .map(|tool| tool.name.to_string())
            .collect();
        let mut tools: Vec<_> = lease
            .tools()
            .await
            .into_iter()
            .filter(|tool| !platform_names.contains(tool.name.as_ref()))
            .collect();
        if self.deferral.publishes_deferred_names() {
            // A withheld schema never enters the tool block — not even after the model
            // has loaded its definition. The block renders at the head of the prompt and
            // the head is what the cache holds, so promoting a tool here would throw the
            // whole prefix away for the one request that discovered it. The name is in
            // the prompt (see `prompt_parts`) and a call to a name the block does not
            // carry still dispatches, so the definition travels in the transcript and
            // the head never moves. The roster is the session's capability list and
            // it does not shrink, or the head would drift for the opposite reason.
            //
            // Under `stub` the name stays in the block behind a one-property stand-in,
            // because an engine whose tool-call grammar enumerates the request's tools
            // cannot name a missing one at all. The stand-in is fixed for the session,
            // so the head is as stable as the removal is.
            tools = if self.deferral.uses_index() {
                // One call verb per extension. The head then costs O(extensions) instead of
                // O(tools): a name and an argument bag travel in the verb's arguments, which
                // no grammar constrains, and `find_tools`/`enable_tools` are how the model
                // learns what exists. Sorted by owner so the block is byte-stable; each verb
                // carries its extension's bare tool names in metadata (never sent to the
                // provider) so a call written in the recipe's spelling still resolves.
                let mut kept = Vec::new();
                let mut owners: std::collections::BTreeMap<String, Vec<String>> =
                    Default::default();
                for tool in tools {
                    if self.deferral.defers(&tool) {
                        let owner = owner_of(&tool);
                        let prefix = format!("{owner}__");
                        let bare = tool
                            .name
                            .strip_prefix(&prefix)
                            .unwrap_or(tool.name.as_ref())
                            .to_string();
                        owners.entry(owner).or_default().push(bare);
                    } else {
                        kept.push(tool);
                    }
                }
                for names in owners.values_mut() {
                    names.sort();
                }
                kept.extend(
                    owners
                        .into_iter()
                        .map(|(owner, names)| dispatcher(&owner, &names)),
                );
                kept
            } else if self.deferral.uses_stubs() {
                tools
                    .into_iter()
                    .map(|tool| {
                        if self.deferral.defers(&tool) {
                            stub(&tool)
                        } else {
                            tool
                        }
                    })
                    .collect()
            } else {
                tools.retain(|tool| !self.deferral.defers(tool));
                tools
            };
        }
        Ok(tools)
    }

    fn decorate(
        &self,
        session: &Session,
        request: &ToolRequest,
        result: ToolCallResult,
    ) -> ToolCallResult {
        traced(session, request, result)
    }

    /// The withheld tools stay runnable. Their schemas are out of the tool block, but
    /// their names are in the prompt and their definitions arrive in the transcript, so
    /// a call is neither a surprise nor a capability the session did not have.
    async fn callable(&self, _session: &Session, lease: &McpLease) -> Result<Vec<String>> {
        if !self.deferral.publishes_deferred_names() {
            return Ok(Vec::new());
        }
        Ok(self
            .deferral
            .deferred(lease)
            .await
            .into_iter()
            .map(|tool| tool.name.to_string())
            .collect())
    }

    async fn prompt_parts(
        &self,
        _session: &Session,
        lease: &McpLease,
    ) -> Result<Vec<(String, String)>> {
        #[cfg(feature = "code-mode")]
        if self
            .snapshot(_session)
            .await?
            .is_enabled(crate::agents::platform_extensions::code_execution::EXTENSION_NAME)
        {
            return Ok(Vec::new());
        }
        let mut extensions = lease.instructions().await;
        if extensions.is_empty() {
            return Ok(Vec::new());
        }
        // HashMap order shuffles across restarts and would bust the prompt cache.
        extensions.sort_by(|a, b| a.name.cmp(&b.name));
        let publishes = self.deferral.publishes_deferred_names();
        let mut parts = extension_prompt_parts(&extensions, publishes);
        if publishes {
            let deferred = self.deferral.deferred(lease).await;
            if self.deferral.uses_index() {
                // The index is the head: extension names and counts, never tool names. The
                // head therefore costs O(extensions) and does not move when a tool is added,
                // removed or discovered — which is the point of withholding everything.
                let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
                for tool in &deferred {
                    *counts.entry(owner_of(tool)).or_default() += 1;
                }
                let index = counts
                    .iter()
                    .map(|(owner, count)| format!("{owner} ({count} tools)"))
                    .collect::<Vec<_>>()
                    .join(", ");
                parts.push((
                    "mcp_tools".to_string(),
                    format!(
                        "Tools are reached through one call verb per extension: call `<extension>__call` \
                         with `tool` set to the tool's name and `arguments` set to its arguments. Tool names \
                         are not in your tool list, and calling one directly does not work. The first call \
                         to a tool returns its definition and does not run it; every call after that runs. \
                         For example, `nextcloud__call` with {{\"tool\": \"nc_calendar_list_events\", \
                         \"arguments\": {{\"calendar_name\": \"Personal\"}}}}. Extensions: {index}. Call \
                         find_tools with a word or an extension name to see what an extension offers."
                    ),
                ));
                return Ok(parts);
            }
            // The roster is the head and therefore fixed for the life of the session:
            // every name in it stays in it. Soft-enabled means exactly this — the name
            // is callable as it stands, and only its argument schema is withheld.
            let mut names: Vec<_> = deferred
                .into_iter()
                .map(|tool| tool.name.to_string())
                .collect();
            names.sort();
            let instruction = if self.deferral.uses_stubs() {
                "Every one of them is callable as it stands. They appear in your tool list with a single \
                 `arguments_json` property because their argument schemas are withheld: call one to load its \
                 definition — that call returns the schema and does not run the tool — then call it again with \
                 the real arguments serialized as a JSON object in arguments_json. enable_tools does the same \
                 thing by name, and loading a definition never changes your tool list."
            } else {
                "Every one of them is callable as it stands. They are missing from \
                 your tool list because their argument schemas are withheld, not because they are unavailable — so \
                 call one directly whenever you already know the arguments it takes, and call enable_tools with its \
                 exact name only when you need to see the arguments it takes. Loading a definition does not make a \
                 tool callable, and enable_tools does not execute one."
            };
            parts.push((
                "mcp_tools".to_string(),
                format!(
                    "Tools you can call, by name: {}. {instruction}",
                    names.join(", ")
                ),
            ));
        }
        Ok(parts)
    }
}

fn executed(pending: &[(ToolRequest, ToolDisposition)]) -> impl Iterator<Item = &ToolRequest> {
    pending
        .iter()
        .filter(|(_, disposition)| *disposition == ToolDisposition::Execute)
        .map(|(request, _)| request)
}

pub(super) fn traced(
    session: &Session,
    request: &ToolRequest,
    result: ToolCallResult,
) -> ToolCallResult {
    let tool_call = request
        .tool_call
        .as_ref()
        .expect("selected calls are parsed");
    let span = tool_span(&tool_call.name, &request.id, &session.id);
    crate::agents::gen_ai_telemetry::record_tool_arguments(&span, tool_call);
    with_telemetry(result, span)
}

/// Whether MCP tools are listed in the prompt instead of advertised, until
/// the model enables them with `enable_tools`.
pub struct ToolDeferral {
    strategy: ToolDeferralStrategy,
    always_load_tools: HashSet<String>,
}

impl ToolDeferral {
    pub fn new(strategy: ToolDeferralStrategy, always_load_tools: Vec<String>) -> Self {
        Self {
            strategy,
            always_load_tools: always_load_tools.into_iter().collect(),
        }
    }

    fn publishes_deferred_names(&self) -> bool {
        self.strategy.defers_tools()
    }

    /// Whether a withheld tool travels as a stand-in instead of being removed.
    fn uses_stubs(&self) -> bool {
        self.strategy.uses_stubs()
    }

    /// Whether names and schemas are both behind a per-extension call verb.
    fn uses_index(&self) -> bool {
        self.strategy.uses_index()
    }

    fn defers(&self, tool: &Tool) -> bool {
        if !is_tool_visible_to_model(tool) || self.always_load_tools.contains(tool.name.as_ref()) {
            return false;
        }
        // A zero-argument tool is normally declared, because there is nothing to withhold
        // and an undeclared call is never emitted. Under `index` that reasoning inverts:
        // every name is behind a call verb, so declaring one only gives the model a
        // fallback it can loop on — which is exactly what Qwen4 did with
        // `nc_calendar_list_calendars` (108 calls in a row) while it wanted another tool.
        self.strategy.uses_index() || !takes_no_arguments(tool)
    }

    async fn deferred(&self, lease: &McpLease) -> Vec<Tool> {
        lease
            .tools()
            .await
            .into_iter()
            .filter(|tool| self.defers(tool))
            .collect()
    }
}

/// A tool that takes no arguments has nothing to withhold: its schema is a name, a
/// description and an empty `properties`, which costs almost nothing to declare.
///
/// Deferring it costs a turn *every* time, and on the engine served here it costs more
/// than that — an undeclared zero-argument call is never emitted. Measured against
/// ERNIE-5.5-Flash with the definition in the transcript: `properties: {}` re-requests
/// the definition on every hop of a four-hop loop, whether the roster spells the name
/// bare or as `name()`, and whether or not the result says "call it with {}". Give the
/// same tool one optional property and the call is emitted immediately; declare it in
/// the tool block and the call is emitted immediately. So: no properties, no deferral.
fn takes_no_arguments(tool: &Tool) -> bool {
    tool.input_schema
        .get("properties")
        .and_then(|properties| properties.as_object())
        .is_none_or(|properties| properties.is_empty())
}

/// The extension a tool belongs to: its owner metadata, or the qualifier in its name.
fn owner_of(tool: &Tool) -> String {
    get_tool_owner(tool)
        .or_else(|| {
            tool.name
                .split_once("__")
                .map(|(owner, _)| owner.to_string())
        })
        .unwrap_or_else(|| "tools".to_string())
}

/// A tool's definition as it travels in the transcript: name, description and schema.
fn definition_entry(tool: &Tool) -> serde_json::Value {
    serde_json::json!({
        "name": tool.name,
        "description": tool.description.as_deref().unwrap_or_default(),
        "input_schema": serde_json::Value::Object(tool.input_schema.as_ref().clone()),
    })
}

/// Advertises and answers `enable_tools` while [`ToolDeferral`] applies.
pub struct ToolDeferralOperation {
    tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
    deferral: Arc<ToolDeferral>,
}

impl ToolDeferralOperation {
    pub fn new(
        tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
        deferral: Arc<ToolDeferral>,
    ) -> Self {
        Self { tools, deferral }
    }

    async fn enable_tools(
        &self,
        lease: &McpLease,
        call: &CallToolRequestParams,
        described: &HashSet<String>,
    ) -> CallToolResult {
        let params = serde_json::from_value::<EnableToolsParams>(serde_json::Value::Object(
            call.arguments.clone().unwrap_or_default(),
        ));
        let params = match params {
            Ok(params) => params,
            Err(error) => {
                return CallToolResult::error(vec![ContentBlock::text(error.to_string())])
            }
        };
        let tools: Vec<_> = lease
            .tools()
            .await
            .into_iter()
            .filter(is_tool_visible_to_model)
            .collect();
        // A call verb is advertised, so a model that reads its tool list will ask for the
        // verb's definition as if it were a tool. Say what it is instead of calling it an
        // unknown name — the error costs a hop and, on a small model, the whole attempt.
        let mut verbs = Vec::new();
        let mut wanted = Vec::new();
        for name in &params.tool_names {
            match name.strip_suffix(crate::agents::tool_deferral::DISPATCHER_SUFFIX) {
                Some(owner) if tools.iter().any(|tool| owner_of(tool) == owner) => {
                    verbs.push(name.clone())
                }
                _ => wanted.push(name.clone()),
            }
        }
        let params = EnableToolsParams { tool_names: wanted };
        if let Some(name) = params
            .tool_names
            .iter()
            .find(|name| !tools.iter().any(|tool| tool.name == name.as_str()))
        {
            let close = nearest_names(&tools, name);
            return CallToolResult::error(vec![ContentBlock::text(if close.is_empty() {
                format!("Unknown MCP tool: {name}")
            } else {
                format!(
                    "Unknown MCP tool: {name}. The closest names are: {}.",
                    close.join(", ")
                )
            })]);
        }
        // The definition is the answer, and it lands in the transcript as an ordinary
        // tool result: an append at the tail, which costs the prefix nothing. It is not
        // what makes the tool callable — the name was callable when the roster listed it
        // — so nothing here changes the tool block, and asking again for a definition the
        // transcript already holds says so instead of restating it.
        let mut entries = Vec::with_capacity(params.tool_names.len());
        for name in &params.tool_names {
            if described.contains(name) {
                entries.push(serde_json::json!({"name": name, "already_returned": true}));
                continue;
            }
            let tool = tools
                .iter()
                .find(|tool| tool.name == name.as_str())
                .expect("every requested name was found above");
            entries.push(definition_entry(tool));
        }
        let note = if self.deferral.uses_index() {
            "Call these through their extension's `__call` verb: {\"tool\": \"<name>\", \"arguments\": {…}}. \
             They are not in your tool list and calling one directly will not work."
        } else {
            "Call these by name exactly as written. They are callable whether or not they appear in your \
             tool list; that list only carries the schemas of tools that were loaded up front."
        };
        let mut payload = serde_json::json!({"tools": entries, "note": note});
        if !verbs.is_empty() {
            payload["verbs"] = serde_json::json!(verbs);
            payload["verbs_note"] = serde_json::json!(
                "A `__call` entry is a verb, not a tool: call it with the tool's name in `tool` and its \
                 arguments in `arguments`."
            );
        }
        CallToolResult::structured(payload)
    }

    /// Answers `find_tools`: names and one-line descriptions, ranked by how much of the query
    /// they carry. Nothing here runs a tool, and the answer is an ordinary tail append.
    async fn find_tools(&self, lease: &McpLease, call: &CallToolRequestParams) -> CallToolResult {
        let params = serde_json::from_value::<FindToolsParams>(serde_json::Value::Object(
            call.arguments.clone().unwrap_or_default(),
        ));
        let Ok(params) = params else {
            return CallToolResult::error(vec![ContentBlock::text(
                "find_tools takes a `query`: a word, a phrase, or an extension name.",
            )]);
        };
        let query = params.query.trim().to_ascii_lowercase();
        if query.is_empty() {
            return CallToolResult::error(vec![ContentBlock::text(
                "find_tools takes a `query`: a word, a phrase, or an extension name.",
            )]);
        }
        let tokens: Vec<&str> = query.split_whitespace().collect();
        let tools: Vec<_> = lease
            .tools()
            .await
            .into_iter()
            .filter(is_tool_visible_to_model)
            .collect();
        let mut scored: Vec<(usize, &Tool)> = tools
            .iter()
            .filter_map(|tool| {
                let name = tool.name.to_ascii_lowercase();
                let owner = owner_of(tool).to_ascii_lowercase();
                let description = tool
                    .description
                    .as_deref()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let mut score = 0;
                for token in &tokens {
                    if name.contains(token) {
                        score += 3;
                    }
                    if owner == *token {
                        score += 2;
                    } else if owner.contains(token) {
                        score += 1;
                    }
                    if description.contains(token) {
                        score += 1;
                    }
                }
                (score > 0).then_some((score, tool))
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        if scored.is_empty() {
            return CallToolResult::structured(serde_json::json!({
                "tools": [],
                "note": format!("Nothing matches {query:?}. Try a single word, or an extension name."),
            }));
        }
        let entries: Vec<_> = scored
            .iter()
            .take(15)
            .map(|(_, tool)| {
                serde_json::json!({
                    "name": tool.name,
                    "description": one_line(tool.description.as_deref().unwrap_or_default(), 140),
                })
            })
            .collect();
        CallToolResult::structured(serde_json::json!({
            "tools": entries,
            "note": "Call one through its extension's `__call` verb, with the name in `tool` and its \
                     arguments in `arguments`; call enable_tools with the name to see the arguments first.",
        }))
    }
}

/// The names closest to `name`, for a misspelling in the roster: a 300-name list on a
/// slow model is worth one hop, not two. Case-insensitive, ranked by how much of the
/// name is shared, and silent when nothing is plausibly close.
fn nearest_names(tools: &[Tool], name: &str) -> Vec<String> {
    let wanted = name.to_ascii_lowercase();
    let mut scored: Vec<(usize, String)> = tools
        .iter()
        .filter_map(|tool| {
            let candidate = tool.name.to_ascii_lowercase();
            let shared = longest_common_prefix(&wanted, &candidate)
                + longest_common_suffix(&wanted, &candidate);
            (shared >= 4 || candidate.contains(&wanted) || wanted.contains(&candidate))
                .then_some((shared, tool.name.to_string()))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(3).map(|(_, name)| name).collect()
}

fn longest_common_prefix(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count()
}

fn longest_common_suffix(a: &str, b: &str) -> usize {
    a.bytes()
        .rev()
        .zip(b.bytes().rev())
        .take_while(|(x, y)| x == y)
        .count()
}

#[async_trait]
impl Operation<Session, GooseEffect> for ToolDeferralOperation {
    fn name(&self) -> &'static str {
        "tool_deferral"
    }

    async fn inference_tools(&self, _session: &Session) -> Result<Vec<Tool>> {
        Ok(if !self.deferral.publishes_deferred_names() {
            Vec::new()
        } else if self.deferral.uses_index() {
            vec![find_tools_tool()?, enable_tools_tool()?]
        } else {
            vec![enable_tools_tool()?]
        })
    }

    async fn run(
        &self,
        _session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let messages = messages_since_kickoff(conversation)?;
        let requests: Vec<_> = pending_tool_requests(messages)
            .into_iter()
            .filter(|(request, disposition)| {
                *disposition == ToolDisposition::Execute
                    && request
                        .tool_call
                        .as_ref()
                        .is_ok_and(|call| call.name == ENABLE_TOOLS || call.name == FIND_TOOLS)
            })
            .collect();
        if requests.is_empty() {
            return not_applicable();
        }
        let tools = self
            .tools
            .lock()
            .expect("tool snapshot unavailable")
            .clone();
        let Some(tools) = tools.filter(|_| self.deferral.publishes_deferred_names()) else {
            return not_applicable();
        };
        let mut response = Message::user();
        let described = described_tools(conversation);
        for (request, _) in requests {
            let call = request
                .tool_call
                .as_ref()
                .expect("selected calls are parsed");
            let result = if call.name == FIND_TOOLS {
                self.find_tools(&tools.mcp, call).await
            } else {
                self.enable_tools(&tools.mcp, call, &described).await
            };
            response.add_tool_response_with_metadata(
                request.id,
                Ok(result),
                request.metadata.as_ref(),
            );
        }
        let response = emit.message(response);
        applied([response.into()])
    }
}

/// Answers the first call to a stand-in with the tool's definition instead of running it.
///
/// A stand-in exists so the name stays legal on an engine whose tool-call grammar
/// enumerates the tools it was sent, and it carries the arguments as a string because
/// only a string escapes that grammar. What it cannot carry is the schema — that is the
/// withheld half. So the first call loads it: deterministic, one hop, and a plain tail
/// append in the transcript. Every call after it runs against the schema the transcript
/// now holds. This runs before approval, so a schema load never asks for one.
pub struct StubDefinitionOperation {
    tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
    deferral: Arc<ToolDeferral>,
}

impl StubDefinitionOperation {
    pub fn new(
        tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
        deferral: Arc<ToolDeferral>,
    ) -> Self {
        Self { tools, deferral }
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for StubDefinitionOperation {
    fn name(&self) -> &'static str {
        "stub_definitions"
    }

    async fn run(
        &self,
        _session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        if !(self.deferral.uses_stubs() || self.deferral.uses_index()) {
            return not_applicable();
        }
        let Some(tools) = self
            .tools
            .lock()
            .expect("tool snapshot unavailable")
            .clone()
        else {
            return not_applicable();
        };
        let messages = messages_since_kickoff(conversation)?;
        let described = described_tools(conversation);
        let lease_tools = tools.mcp.tools().await;
        let mut response = Message::user();
        for (request, disposition) in pending_tool_requests(messages) {
            if disposition != ToolDisposition::Execute {
                continue;
            }
            let Ok(call) = &request.tool_call else {
                continue;
            };
            if call.name == ENABLE_TOOLS
                || call.name == FIND_TOOLS
                || described.contains(call.name.as_ref())
            {
                continue;
            }
            let Some(tool) = lease_tools
                .iter()
                .find(|tool| tool.name == call.name)
                .filter(|tool| self.deferral.defers(tool))
            else {
                continue;
            };
            let result = CallToolResult::structured(serde_json::json!({
                SCHEMA_LOADED_FOR: tool.name,
                "tools": [definition_entry(tool)],
                "note": "This call returned the argument schema and did not run the tool. Call it again \
                         with the real arguments serialized as a JSON object in arguments_json.",
            }));
            response.add_tool_response_with_metadata(
                request.id,
                Ok(result),
                request.metadata.as_ref(),
            );
        }
        if response.content.is_empty() {
            return not_applicable();
        }
        let response = emit.message(response);
        applied([response.into()])
    }
}

/// Answers calls whose advertised tools are gone, rather than running them
/// against tools the user never approved them for.
pub struct ExpiredToolsOperation {
    tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
}

impl ExpiredToolsOperation {
    pub fn new(tools: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>) -> Self {
        Self { tools }
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for ExpiredToolsOperation {
    fn name(&self) -> &'static str {
        "expired_tools"
    }

    async fn run(
        &self,
        _session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let messages = messages_since_kickoff(conversation)?;
        let pending = pending_tool_requests(messages);
        if pending.is_empty()
            || self
                .tools
                .lock()
                .expect("tool snapshot unavailable")
                .is_some()
            || requests_can_resolve_tools(messages, executed(&pending))
        {
            return not_applicable();
        }
        let mut response = Message::user();
        for (request, disposition) in pending {
            let result = match disposition {
                ToolDisposition::Execute => {
                    CallToolResult::error(vec![ContentBlock::text(EXPIRED_APPROVAL_RESPONSE)])
                }
                ToolDisposition::ParseError(parse_error) => {
                    CallToolResult::error(vec![ContentBlock::text(format!(
                        "The tool call could not be parsed: {parse_error}. Correct the arguments and try again."
                    ))])
                }
            };
            response.add_tool_response_with_metadata(
                request.id,
                Ok(result),
                request.metadata.as_ref(),
            );
        }
        let response = emit.message(response);
        applied([response.into()])
    }
}

pub(super) fn pending_tool_requests(messages: &[Message]) -> Vec<(ToolRequest, ToolDisposition)> {
    pending_local_requests(messages)
        .map(|request| {
            let disposition = match &request.tool_call {
                Ok(_) => ToolDisposition::Execute,
                Err(error) => ToolDisposition::ParseError(error.to_string()),
            };
            (request.clone(), disposition)
        })
        .collect()
}

pub(super) fn requests_can_resolve_tools<'a>(
    messages: &[Message],
    requests: impl IntoIterator<Item = &'a ToolRequest>,
) -> bool {
    let mut requests = requests.into_iter().peekable();
    requests.peek().is_some()
        && requests.all(|request| {
            request_was_generated_by_operation(messages, request)
                && !request_has_approval_history(messages, request)
        })
}

fn request_was_generated_by_operation(messages: &[Message], request: &ToolRequest) -> bool {
    messages.iter().any(|message| {
        message.role == Role::Assistant
            && message.metadata.inference.is_none()
            && message.content.iter().any(|content| {
                content
                    .as_tool_request()
                    .is_some_and(|item| item.id == request.id)
            })
    })
}

fn request_has_approval_history(messages: &[Message], request: &ToolRequest) -> bool {
    messages.iter().any(|message| {
        message.content.iter().any(|content| match content {
            MessageContent::ActionRequired(action) => matches!(
                &action.data,
                ActionRequiredData::ToolConfirmation { id, .. }
                    | ActionRequiredData::ToolConfirmationResponse { id, .. }
                    if id == &request.id
            ),
            _ => false,
        })
    })
}

#[derive(Clone, Eq, PartialEq)]
pub(super) enum ToolDisposition {
    Execute,
    ParseError(String),
}

/// The extension block, as a header part plus one part per extension. Prompt
/// extras are joined with a blank line, so this renders the same text as one
/// combined part while keeping each extension's tokens attributable.
pub(super) fn extension_prompt_parts(
    extensions: &[ExtensionInfo],
    defer_tools: bool,
) -> Vec<(String, String)> {
    let mut parts = vec![(
        "extensions".to_string(),
        "# Extensions\n\n\
         Extensions provide additional tools and context from different data sources and applications.\n\
         You can dynamically enable or disable extensions as needed to help complete tasks.\n\n\
         Because you dynamically load extensions, your conversation history may refer to interactions with extensions that are not currently active. The currently active extensions are below."
            .to_string(),
    )];
    if !defer_tools {
        parts[0].1.push_str(
            " Each of these extensions provides tools that are in your tool specification.",
        );
    }
    for extension in extensions {
        let mut lines = vec![format!("## {}", extension.name)];
        if extension.has_resources {
            lines.push(format!("{} supports resources.", extension.name));
        }
        if !extension.instructions.is_empty() {
            lines.push(format!("### Instructions\n{}", extension.instructions));
        }
        parts.push((format!("extension:{}", extension.name), lines.join("\n\n")));
    }
    parts
}

pub(super) struct ToolExecution {
    batch: ToolCallBatch,
}

impl ToolExecution {
    pub(super) fn new() -> Self {
        Self {
            batch: ToolCallBatch::new().with_result_notification(platform_notification),
        }
    }

    pub(super) fn finalize_cancellation(&self, emit: &Emitter) -> Vec<GooseEffect> {
        let (actions, response) = self.batch.take();
        if let Some(response) = &response {
            emit.emit(AgentEvent::Message(response.user_visible_content()));
        }
        actions
            .into_iter()
            .chain(response)
            .map(GooseEffect::from)
            .collect()
    }

    pub(super) async fn run(
        &self,
        calls: Vec<(ToolRequest, ToolCallResult)>,
        session: &Session,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let calls = calls
            .into_iter()
            .map(|(request, result)| {
                let result = traced(session, &request, result);
                (request, result)
            })
            .collect();
        let (actions, response) = self.batch.run(calls, emit).await?;
        emit.emit(AgentEvent::Message(response.user_visible_content()));
        applied(actions.into_iter().chain([response]).map(GooseEffect::from))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tool_with_no_arguments_is_never_deferred() {
        let deferral = ToolDeferral::new(ToolDeferralStrategy::Lookup, Vec::new());
        let schema = |json: serde_json::Value| json.as_object().expect("an object").clone();
        let no_arguments = schema(serde_json::json!({"type": "object", "properties": {}}));
        let takes_one = schema(serde_json::json!({
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }));
        // nothing to withhold, and an undeclared zero-argument call is never emitted
        assert!(!deferral.defers(&Tool::new("now", "The time.", no_arguments)));
        assert!(deferral.defers(&Tool::new("search", "Find it.", takes_one)));
    }

    #[test]
    fn extension_prompt_parts_render_one_block_per_extension() {
        let extensions = vec![
            ExtensionInfo::new("developer", "Shell things.", false),
            ExtensionInfo::new("memory", "", true),
        ];

        let parts = extension_prompt_parts(&extensions, false);

        let keys: Vec<&str> = parts.iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(
            keys,
            ["extensions", "extension:developer", "extension:memory"]
        );
        let rendered = parts
            .iter()
            .map(|(_, value)| value.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        assert!(rendered.ends_with(
            "## developer\n\n### Instructions\nShell things.\n\n## memory\n\nmemory supports resources."
        ));
    }

    #[test]
    fn externally_dispatched_observations_are_not_pending_execution() {
        use crate::conversation::message::TOOL_META_EXTERNAL_DISPATCH_KEY;

        let message = Message::assistant().with_tool_request_with_metadata(
            "external",
            Ok(CallToolRequestParams::new("registered__tool")),
            None,
            Some(serde_json::json!({ TOOL_META_EXTERNAL_DISPATCH_KEY: true })),
        );

        assert!(pending_tool_requests(&[message]).is_empty());
    }

    #[test]
    fn unanswered_requests_are_pending() {
        let message = Message::assistant().with_tool_request(
            "operation-generated",
            Ok(CallToolRequestParams::new("registered__tool")),
        );

        let pending = pending_tool_requests(&[message]);

        assert_eq!(pending.len(), 1);
        assert!(matches!(pending[0].1, ToolDisposition::Execute));
    }

    #[test]
    fn reads_platform_notification_from_tool_result() {
        let meta = serde_json::json!({
            "platform_notification": {
                "method": "platform_event",
                "params": { "event_type": "app_updated" }
            }
        });
        let result = CallToolResult::success(Vec::new()).with_meta(Some(rmcp::model::MetaObject(
            meta.as_object().unwrap().clone(),
        )));

        let Some(rmcp::model::ServerNotification::CustomNotification(notification)) =
            platform_notification(&result)
        else {
            panic!("expected a custom notification");
        };
        assert_eq!(notification.method, "platform_event");
        assert_eq!(
            notification.params,
            Some(serde_json::json!({ "event_type": "app_updated" }))
        );
    }
}
