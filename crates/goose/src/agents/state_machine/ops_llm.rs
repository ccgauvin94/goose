//! Goose integration for the reusable inference operation.

use std::collections::HashSet;
use std::sync::{Arc, Mutex as StdMutex};

use async_trait::async_trait;
use futures::StreamExt;
use oi_kit_agent::compaction::CompactionEffect;
use oi_kit_agent::inference::InferenceEffect;
pub use oi_kit_agent::inference::InferenceRunner;
use oi_kit_providers::base::{MessageStream, ModelInfo, Provider};
use oi_kit_providers::conversation::message::{Message, MessageContent, MessageContentBlock};
use oi_kit_providers::conversation::token_usage::ProviderUsage;
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use rmcp::model::{CallToolRequestParams, ErrorCode, ErrorData};
use uuid::Uuid;

use crate::agents::extension_manager::{get_tool_owner, recover_mangled_tool_name};
use crate::agents::reply_parts::is_tool_visible_to_model;
use crate::agents::state_machine::GooseEffect;
use crate::agents::tool_deferral::ToolDeferralStrategy;
use crate::agents::tool_snapshot::ToolSnapshot;

pub(super) const CALL_TOOL_TOOL_NAME: &str = "call_tool";
const ENABLE_TOOLS_TOOL_NAME: &str = "enable_tools";

#[derive(serde::Deserialize)]
struct CallToolParams {
    tool: String,
    #[serde(default)]
    arguments_json: serde_json::Value,
}

pub(super) use oi_kit_agent::inference::chat_span;

pub struct GooseInferenceProvider {
    inner: Arc<dyn Provider>,
    tool_snapshot: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
    deferral: ToolDeferralStrategy,
}

impl GooseInferenceProvider {
    pub fn new(
        inner: Arc<dyn Provider>,
        tool_snapshot: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
        deferral: ToolDeferralStrategy,
    ) -> Self {
        Self {
            inner,
            tool_snapshot,
            deferral,
        }
    }
}

impl InferenceEffect for GooseEffect {
    fn record_usage(usage: ProviderUsage) -> Self {
        GooseEffect::RecordUsage(Box::new(usage))
    }
}

impl CompactionEffect for GooseEffect {
    fn compact(conversation: oi_kit_providers::conversation::Conversation) -> Self {
        GooseEffect::CompactConversation(conversation)
    }
}

fn parse_call_tool_arguments(
    raw: &serde_json::Map<String, serde_json::Value>,
) -> Result<(String, serde_json::Map<String, serde_json::Value>), String> {
    let params: CallToolParams = serde_json::from_value(serde_json::Value::Object(raw.clone()))
        .map_err(|error| {
            format!(
                "call_tool expects {{\"tool\": \"<exact MCP tool name>\", \"arguments_json\": \"<JSON object string>\"}}: {error}"
            )
        })?;
    let tool = params.tool.trim().to_string();
    if tool.is_empty() {
        return Err("call_tool requires a non-empty `tool` name".to_string());
    }
    let raw_arguments = params.arguments_json;
    let arguments = match raw_arguments {
        serde_json::Value::Null => serde_json::Map::new(),
        serde_json::Value::Object(map) => map,
        serde_json::Value::String(raw) => {
            let raw = raw.trim();
            if raw.is_empty() {
                serde_json::Map::new()
            } else {
                match serde_json::from_str::<serde_json::Value>(raw) {
                    Ok(serde_json::Value::Object(map)) => map,
                    Ok(_) => {
                        return Err(
                            "call_tool `arguments_json` must be a JSON object string (for example \"{}\")"
                                .to_string(),
                        )
                    }
                    Err(error) => {
                        return Err(format!(
                            "call_tool `arguments_json` is not valid JSON: {error}"
                        ))
                    }
                }
            }
        }
        _ => {
            return Err(
                "call_tool `arguments_json` must be a JSON object or a JSON object string (for example \"{}\")"
                    .to_string(),
            )
        }
    };
    Ok((tool, arguments))
}

fn resolve_call_tool(
    request: &mut rmcp::model::CallToolRequestParams,
    available_tools: &[rmcp::model::Tool],
) -> Result<(), String> {
    let raw = request.arguments.clone().unwrap_or_default();
    let (name, arguments) = parse_call_tool_arguments(&raw)?;
    let available: Vec<_> = available_tools
        .iter()
        .filter(|tool| {
            tool.name.as_ref() != CALL_TOOL_TOOL_NAME
                && tool.name.as_ref() != ENABLE_TOOLS_TOOL_NAME
        })
        .cloned()
        .collect();
    let resolved = available
        .iter()
        .find(|tool| tool.name.as_ref() == name)
        .map(|tool| tool.name.to_string())
        .or_else(|| {
            let owners: Vec<_> = available
                .iter()
                .map(|tool| (tool.name.as_ref(), get_tool_owner(tool)))
                .collect();
            recover_mangled_tool_name(
                &name,
                owners.iter().map(|(name, owner)| (*name, owner.as_deref())),
            )
        })
        .ok_or_else(|| format!("Unknown MCP tool in call_tool: {name}"))?;
    request.name = resolved.into();
    request.arguments = Some(arguments);
    Ok(())
}

/// Rewrite historical MCP tool calls back into the fixed `call_tool` envelope
/// for provider replay, so the model always sees wrapper examples instead of
/// direct names it is not allowed to call. Leaked tool-call text that a
/// previous engine returned as plain content is stripped so it cannot be
/// imitated.
fn rewrite_history_for_wrapper(
    messages: &[Message],
    advertised_tools: &[rmcp::model::Tool],
    available_tools: &[rmcp::model::Tool],
) -> Vec<Message> {
    let advertised: HashSet<&str> = advertised_tools
        .iter()
        .map(|tool| tool.name.as_ref())
        .collect();
    let mut rewritten = Vec::with_capacity(messages.len());
    for message in messages {
        let mut message = message.clone();
        let mut stripped_leaked_text = false;
        let assistant = message.role == rmcp::model::Role::Assistant;
        for content in &mut message.content {
            match content {
                MessageContent::ToolRequest(request) => {
                    let Ok(call) = &mut request.tool_call else {
                        continue;
                    };
                    if advertised.contains(call.name.as_ref()) {
                        continue;
                    }
                    let arguments =
                        serde_json::Value::Object(call.arguments.clone().unwrap_or_default());
                    let arguments_json =
                        serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string());
                    let mut wrapper_arguments = serde_json::Map::new();
                    wrapper_arguments.insert(
                        "tool".to_string(),
                        serde_json::Value::String(call.name.to_string()),
                    );
                    wrapper_arguments.insert(
                        "arguments_json".to_string(),
                        serde_json::Value::String(arguments_json),
                    );
                    call.name = CALL_TOOL_TOOL_NAME.into();
                    call.arguments = Some(wrapper_arguments);
                }
                MessageContent::Text(text) if assistant && text.text.contains("[TOOL_CALLS]") => {
                    let (remainder, calls) =
                        parse_leaked_tool_calls(&text.text, advertised_tools, available_tools);
                    if !calls.is_empty() {
                        text.text = remainder;
                        stripped_leaked_text = true;
                    }
                }
                _ => {}
            }
        }
        if stripped_leaked_text {
            message.content.retain(|content| match content {
                MessageContent::Text(text) => !text.text.trim().is_empty(),
                _ => true,
            });
            let has_content = message.content.iter().any(|content| match content {
                MessageContent::Thinking(_) | MessageContent::RedactedThinking(_) => false,
                MessageContent::Text(text) => !text.text.trim().is_empty(),
                _ => true,
            });
            if !has_content {
                continue;
            }
        }
        rewritten.push(message);
    }
    rewritten
}

/// Recover a Mistral-style `[TOOL_CALLS]name[ARGS]{json}` envelope that an
/// engine returned as plain text because the name was not in its offered tool
/// list. Valid calls become normal tool requests before the message is stored.
fn parse_leaked_tool_calls(
    text: &str,
    advertised_tools: &[rmcp::model::Tool],
    available_tools: &[rmcp::model::Tool],
) -> (String, Vec<MessageContentBlock>) {
    let mut remainder = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    loop {
        let Some((before, after_marker)) = rest.split_once("[TOOL_CALLS]") else {
            remainder.push_str(rest);
            break;
        };
        remainder.push_str(before);
        let Some((name, json_slice)) = after_marker.split_once("[ARGS]") else {
            remainder.push_str("[TOOL_CALLS]");
            remainder.push_str(after_marker);
            break;
        };
        let name = name.trim();
        let mut stream =
            serde_json::Deserializer::from_str(json_slice).into_iter::<serde_json::Value>();
        let Some(Ok(serde_json::Value::Object(arguments))) = stream.next() else {
            remainder.push_str("[TOOL_CALLS]");
            remainder.push_str(after_marker);
            break;
        };
        let Some(mut tail) = json_slice.get(stream.byte_offset()..) else {
            remainder.push_str("[TOOL_CALLS]");
            remainder.push_str(after_marker);
            break;
        };
        let hidden_mcp_tool = available_tools
            .iter()
            .any(|tool| tool.name.as_ref() == name)
            && !advertised_tools
                .iter()
                .any(|tool| tool.name.as_ref() == name);
        let known = name == CALL_TOOL_TOOL_NAME
            || hidden_mcp_tool
            || advertised_tools
                .iter()
                .any(|tool| tool.name.as_ref() == name);
        if !known {
            remainder.push_str("[TOOL_CALLS]");
            remainder.push_str(after_marker);
            break;
        }
        let request = if hidden_mcp_tool {
            let arguments_json = serde_json::to_string(&serde_json::Value::Object(arguments))
                .unwrap_or_else(|_| "{}".to_string());
            let mut wrapper_arguments = serde_json::Map::new();
            wrapper_arguments.insert(
                "tool".to_string(),
                serde_json::Value::String(name.to_string()),
            );
            wrapper_arguments.insert(
                "arguments_json".to_string(),
                serde_json::Value::String(arguments_json),
            );
            CallToolRequestParams::new(CALL_TOOL_TOOL_NAME).with_arguments(wrapper_arguments)
        } else {
            CallToolRequestParams::new(name.to_string()).with_arguments(arguments)
        };
        let id = format!("call_leaked_{}", Uuid::new_v4());
        calls.push(MessageContentBlock::tool_request(id, Ok(request)));
        if let Some(after_close) = tail.strip_prefix("[/TOOL_CALLS]") {
            tail = after_close;
        }
        rest = tail;
    }
    (remainder, calls)
}

fn recover_leaked_tool_calls(
    message: &mut Message,
    advertised_tools: &[rmcp::model::Tool],
    available_tools: &[rmcp::model::Tool],
    wrapper: bool,
) {
    if !wrapper
        || message.role != rmcp::model::Role::Assistant
        || available_tools.is_empty()
        || !message
            .content
            .iter()
            .any(|content| matches!(content, MessageContent::Text(text) if text.text.contains("[TOOL_CALLS]")))
    {
        return;
    }
    let content = std::mem::take(&mut message.content);
    let mut rebuilt = Vec::with_capacity(content.len());
    for content in content {
        match content {
            MessageContent::Text(text) if text.text.contains("[TOOL_CALLS]") => {
                let (remainder, calls) =
                    parse_leaked_tool_calls(&text.text, advertised_tools, available_tools);
                if calls.is_empty() {
                    rebuilt.push(MessageContent::Text(text));
                } else {
                    if !remainder.trim().is_empty() {
                        rebuilt.push(MessageContent::text(remainder));
                    }
                    rebuilt.extend(calls);
                }
            }
            other => rebuilt.push(other),
        }
    }
    message.content = rebuilt;
}

fn prepare_tool_requests(
    message: &mut Message,
    advertised_tools: &[rmcp::model::Tool],
    available_tools: &[rmcp::model::Tool],
    wrapper: bool,
) {
    let tool_owners = advertised_tools
        .iter()
        .map(|tool| (tool.name.as_ref(), get_tool_owner(tool)))
        .collect::<Vec<_>>();
    let available_owners = available_tools
        .iter()
        .map(|tool| (tool.name.as_ref(), get_tool_owner(tool)))
        .collect::<Vec<_>>();

    for content in &mut message.content {
        let oi_kit_providers::conversation::message::MessageContent::ToolRequest(request) = content
        else {
            continue;
        };
        let Ok(tool_call) = &mut request.tool_call else {
            continue;
        };

        if wrapper && tool_call.name.as_ref() == CALL_TOOL_TOOL_NAME {
            if let Err(error) = resolve_call_tool(tool_call, available_tools) {
                request.tool_call = Err(ErrorData::new(ErrorCode::INVALID_PARAMS, error, None));
                continue;
            }
        }

        if !advertised_tools
            .iter()
            .any(|tool| tool.name == tool_call.name)
        {
            if let Some(recovered) = recover_mangled_tool_name(
                &tool_call.name,
                tool_owners
                    .iter()
                    .map(|(name, owner)| (*name, owner.as_deref())),
            ) {
                tool_call.name = recovered.into();
            } else if wrapper
                && !available_tools
                    .iter()
                    .any(|tool| tool.name == tool_call.name)
            {
                if let Some(recovered) = recover_mangled_tool_name(
                    &tool_call.name,
                    available_owners
                        .iter()
                        .map(|(name, owner)| (*name, owner.as_deref())),
                ) {
                    tool_call.name = recovered.into();
                }
            }
        }

        let Some(tool) = advertised_tools
            .iter()
            .find(|tool| tool.name == tool_call.name)
            .or_else(|| {
                wrapper
                    .then(|| {
                        available_tools
                            .iter()
                            .find(|tool| tool.name == tool_call.name)
                    })
                    .flatten()
            })
        else {
            continue;
        };
        let schema = serde_json::Value::Object(tool.input_schema.as_ref().clone());
        tool_call.arguments =
            crate::agents::reply_parts::coerce_tool_arguments(tool_call.arguments.clone(), &schema);

        let Some(meta) = &tool.meta else {
            continue;
        };
        let Ok(serde_json::Value::Object(meta)) = serde_json::to_value(meta) else {
            continue;
        };
        match request.tool_meta.as_mut() {
            Some(serde_json::Value::Object(existing)) => {
                for (key, value) in meta {
                    existing.entry(key).or_insert(value);
                }
            }
            None => request.tool_meta = Some(serde_json::Value::Object(meta)),
            Some(_) => {}
        }
    }
}

#[async_trait]
impl Provider for GooseInferenceProvider {
    fn get_name(&self) -> &str {
        self.inner.get_name()
    }

    fn provider_session_id(&self) -> Option<String> {
        self.inner.provider_session_id()
    }

    async fn resume(&self, session_id: &str) -> Result<(), ProviderError> {
        self.inner.resume(session_id).await
    }

    async fn stream(
        &self,
        model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[rmcp::model::Tool],
    ) -> Result<MessageStream, ProviderError> {
        let (tools, toolshim_tools, system_prompt) =
            crate::agents::reply_parts::prepare_tools_for_provider(
                tools.to_vec(),
                system.to_string(),
                model_config,
            );
        let advertised_tools = tools
            .iter()
            .chain(toolshim_tools.iter())
            .cloned()
            .collect::<Vec<_>>();
        let wrapper = self.deferral.is_wrapper()
            && !{
                #[cfg(feature = "code-mode")]
                {
                    self.tool_snapshot
                        .lock()
                        .expect("tool snapshot unavailable")
                        .as_ref()
                        .is_some_and(|snapshot| {
                            snapshot.is_enabled(
                                crate::agents::platform_extensions::code_execution::EXTENSION_NAME,
                            )
                        })
                }
                #[cfg(not(feature = "code-mode"))]
                {
                    false
                }
            };
        let available_tools: Vec<rmcp::model::Tool> = if wrapper {
            let snapshot = self
                .tool_snapshot
                .lock()
                .expect("tool snapshot unavailable")
                .clone();
            match snapshot {
                Some(snapshot) => snapshot
                    .tools()
                    .await
                    .into_iter()
                    .filter(is_tool_visible_to_model)
                    .collect(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let messages_for_provider = if wrapper {
            rewrite_history_for_wrapper(messages, &advertised_tools, &available_tools)
        } else {
            messages.to_vec()
        };
        let session_id = crate::session_context::current_session_id().unwrap_or_default();
        let stream = crate::agents::reply_parts::stream_response_from_provider(
            self.inner.clone(),
            model_config.clone(),
            &session_id,
            &system_prompt,
            &messages_for_provider,
            &tools,
            &toolshim_tools,
        )
        .await?;
        Ok(Box::pin(stream.map(move |result| {
            result.map(|(message, usage)| {
                let message = message.map(|mut message| {
                    recover_leaked_tool_calls(
                        &mut message,
                        &advertised_tools,
                        &available_tools,
                        wrapper,
                    );
                    prepare_tool_requests(
                        &mut message,
                        &advertised_tools,
                        &available_tools,
                        wrapper,
                    );
                    message
                });
                (message, usage)
            })
        })))
    }

    async fn get_context_limit(&self, model: &str, override_limit: Option<usize>) -> usize {
        self.inner.get_context_limit(model, override_limit).await
    }

    async fn fetch_model_info(&self, model_name: &str) -> Result<ModelInfo, ProviderError> {
        self.inner.fetch_model_info(model_name).await
    }
}

#[cfg(test)]
mod canonicalization_tests {
    use super::*;
    use rmcp::{model::CallToolRequestParams, object};

    fn request(name: &str) -> Message {
        Message::assistant()
            .with_tool_request("request", Ok(CallToolRequestParams::new(name.to_string())))
    }

    fn tool_request(message: &Message) -> &oi_kit_providers::conversation::message::ToolRequest {
        message.content[0].as_tool_request().unwrap()
    }

    fn tool_name(message: &Message) -> &str {
        tool_request(message)
            .tool_call
            .as_ref()
            .unwrap()
            .name
            .as_ref()
    }

    #[test]
    fn canonicalizes_mangled_names_against_advertised_tools() {
        let advertised = vec![rmcp::model::Tool::new(
            "developer__shell",
            "run a shell command",
            object!({ "type": "object" }),
        )];
        let mut message = request("developer.shell");

        prepare_tool_requests(&mut message, &advertised, &[], false);

        assert_eq!(tool_name(&message), "developer__shell");
    }

    #[test]
    fn canonicalizes_owner_qualified_unprefixed_tool_aliases() {
        let advertised = vec![rmcp::model::Tool::new(
            "shell",
            "run a shell command",
            object!({ "type": "object" }),
        )
        .with_meta(rmcp::model::MetaObject(object!({
            "goose_extension": "developer"
        })))];
        let mut message = request("developer.shell");

        prepare_tool_requests(&mut message, &advertised, &[], false);

        assert_eq!(tool_name(&message), "shell");

        let mut message = request("developer__shell");

        prepare_tool_requests(&mut message, &advertised, &[], false);

        assert_eq!(tool_name(&message), "shell");
    }

    #[test]
    fn leaves_unrecoverable_names_unmodified() {
        let advertised = vec![rmcp::model::Tool::new(
            "developer__shell",
            "run a shell command",
            object!({ "type": "object" }),
        )];
        let mut message = request("developer.shell!");

        prepare_tool_requests(&mut message, &advertised, &[], false);

        assert_eq!(tool_name(&message), "developer.shell!");
    }

    #[test]
    fn coerces_arguments_and_merges_tool_metadata() {
        use crate::conversation::message::TOOL_META_EXTERNAL_DISPATCH_KEY;

        let advertised = vec![rmcp::model::Tool::new(
            "set_enabled",
            "set a flag",
            object!({
                "type": "object",
                "properties": {
                    "count": { "type": "integer" },
                    "enabled": { "type": "boolean" }
                }
            }),
        )
        .with_meta(rmcp::model::MetaObject(object!({
            "ui": { "visibility": ["model"] }
        })))];
        let mut message = Message::assistant().with_tool_request_with_metadata(
            "request",
            Ok(
                CallToolRequestParams::new("set_enabled").with_arguments(object!({
                    "count": "4",
                    "enabled": "true"
                })),
            ),
            None,
            Some(serde_json::json!({ TOOL_META_EXTERNAL_DISPATCH_KEY: true })),
        );

        prepare_tool_requests(&mut message, &advertised, &[], false);

        let request = tool_request(&message);
        let arguments = request
            .tool_call
            .as_ref()
            .unwrap()
            .arguments
            .as_ref()
            .unwrap();
        assert_eq!(arguments["count"], 4);
        assert_eq!(arguments["enabled"], true);
        assert!(request.was_executed_externally());
        assert_eq!(
            request.tool_meta.as_ref().unwrap()["ui"]["visibility"][0],
            "model"
        );
    }

    #[test]
    fn preserves_arguments_for_map_schemas() {
        let advertised = vec![rmcp::model::Tool::new(
            "add_values",
            "add named values",
            object!({
                "type": "object",
                "additionalProperties": { "type": "integer" }
            }),
        )];
        let mut message = Message::assistant().with_tool_request(
            "request",
            Ok(CallToolRequestParams::new("add_values")
                .with_arguments(object!({ "left": 2, "right": 3 }))),
        );

        prepare_tool_requests(&mut message, &advertised, &[], false);

        assert_eq!(
            tool_request(&message)
                .tool_call
                .as_ref()
                .unwrap()
                .arguments
                .as_ref()
                .unwrap(),
            &object!({ "left": 2, "right": 3 })
        );
    }

    #[test]
    fn call_tool_wrapper_resolves_the_real_tool_and_coerces_arguments() {
        let advertised = vec![rmcp::model::Tool::new(
            CALL_TOOL_TOOL_NAME,
            "run a tool",
            object!({
                "type": "object",
                "properties": {
                    "tool": { "type": "string" },
                    "arguments_json": { "type": "string" }
                }
            }),
        )];
        let available = vec![rmcp::model::Tool::new(
            "calculator__add",
            "add a value",
            object!({
                "type": "object",
                "properties": { "value": { "type": "integer" } }
            }),
        )];
        let mut message = Message::assistant().with_tool_request(
            "request",
            Ok(
                CallToolRequestParams::new("call_tool").with_arguments(object!({
                    "tool": "calculator__add",
                    "arguments_json": "{\"value\":\"4\"}"
                })),
            ),
        );

        prepare_tool_requests(&mut message, &advertised, &available, true);

        let call = tool_request(&message)
            .tool_call
            .as_ref()
            .expect("rewritten call");
        assert_eq!(call.name.as_ref(), "calculator__add");
        assert_eq!(call.arguments.as_ref().unwrap()["value"], 4);
    }

    #[test]
    fn call_tool_wrapper_rejects_an_unknown_tool_name() {
        let advertised = vec![rmcp::model::Tool::new(
            CALL_TOOL_TOOL_NAME,
            "run a tool",
            object!({"type": "object"}),
        )];
        let available = vec![rmcp::model::Tool::new(
            "calculator__add",
            "add a value",
            object!({"type": "object"}),
        )];
        let mut message = Message::assistant().with_tool_request(
            "request",
            Ok(
                CallToolRequestParams::new("call_tool").with_arguments(object!({
                    "tool": "calculator__missing",
                    "arguments_json": "{}"
                })),
            ),
        );

        prepare_tool_requests(&mut message, &advertised, &available, true);

        assert!(tool_request(&message).tool_call.is_err());
    }

    #[test]
    fn call_tool_wrapper_accepts_arguments_as_an_object_too() {
        let advertised = vec![rmcp::model::Tool::new(
            CALL_TOOL_TOOL_NAME,
            "run a tool",
            object!({"type": "object"}),
        )];
        let available = vec![rmcp::model::Tool::new(
            "calculator__add",
            "add a value",
            object!({
                "type": "object",
                "properties": { "value": { "type": "integer" } }
            }),
        )];
        let mut message = Message::assistant().with_tool_request(
            "request",
            Ok(
                CallToolRequestParams::new("call_tool").with_arguments(object!({
                    "tool": "calculator__add",
                    "arguments_json": { "value": 4 }
                })),
            ),
        );

        prepare_tool_requests(&mut message, &advertised, &available, true);

        let call = tool_request(&message)
            .tool_call
            .as_ref()
            .expect("rewritten call");
        assert_eq!(call.name.as_ref(), "calculator__add");
        assert_eq!(call.arguments.as_ref().unwrap()["value"], 4);
    }

    #[test]
    fn wrapper_history_replays_direct_calls_as_call_tool() {
        let advertised = vec![
            rmcp::model::Tool::new(
                CALL_TOOL_TOOL_NAME,
                "run a tool",
                object!({"type": "object"}),
            ),
            rmcp::model::Tool::new(
                ENABLE_TOOLS_TOOL_NAME,
                "load definitions",
                object!({"type": "object"}),
            ),
        ];
        let available = vec![rmcp::model::Tool::new(
            "nextcloud__nc_calendar_update_todo",
            "update a todo",
            object!({
                "type": "object",
                "properties": { "calendar_name": { "type": "string" } }
            }),
        )];
        let direct = Message::assistant().with_tool_request(
            "request",
            Ok(
                CallToolRequestParams::new("nextcloud__nc_calendar_update_todo")
                    .with_arguments(object!({"calendar_name": "watch-list"})),
            ),
        );
        let advertised_call = Message::assistant().with_tool_request(
            "enable",
            Ok(CallToolRequestParams::new(ENABLE_TOOLS_TOOL_NAME)
                .with_arguments(object!({"tool_names": ["nextcloud__nc_calendar_update_todo"]}))),
        );

        let rewritten =
            rewrite_history_for_wrapper(&[direct, advertised_call], &advertised, &available);

        assert_eq!(rewritten.len(), 2);
        let call = tool_request(&rewritten[0])
            .tool_call
            .as_ref()
            .expect("valid call");
        assert_eq!(call.name.as_ref(), CALL_TOOL_TOOL_NAME);
        let arguments = call.arguments.as_ref().unwrap();
        assert_eq!(arguments["tool"], "nextcloud__nc_calendar_update_todo");
        let arguments_json: serde_json::Value =
            serde_json::from_str(arguments["arguments_json"].as_str().unwrap()).unwrap();
        assert_eq!(arguments_json["calendar_name"], "watch-list");
        assert_eq!(
            tool_name(&rewritten[1]),
            ENABLE_TOOLS_TOOL_NAME,
            "advertised wrapper calls keep their names"
        );
    }

    #[test]
    fn wrapper_history_strips_leaked_tool_call_text() {
        let advertised = vec![rmcp::model::Tool::new(
            CALL_TOOL_TOOL_NAME,
            "run a tool",
            object!({"type": "object"}),
        )];
        let available = vec![rmcp::model::Tool::new(
            "nextcloud__nc_calendar_update_todo",
            "update a todo",
            object!({"type": "object"}),
        )];
        let with_prose = Message::assistant().with_text(
            "I'll update it.\n[TOOL_CALLS]nextcloud__nc_calendar_update_todo[ARGS]{\"calendar_name\":\"watch-list\"}",
        );
        let only_leak = Message::assistant().with_text(
            "[TOOL_CALLS]nextcloud__nc_calendar_update_todo[ARGS]{\"calendar_name\":\"watch-list\"}",
        );
        let user_text = "[TOOL_CALLS]nextcloud__nc_calendar_update_todo[ARGS]{}";
        let user = Message::user().with_text(user_text);

        let rewritten =
            rewrite_history_for_wrapper(&[with_prose, only_leak, user], &advertised, &available);

        assert_eq!(rewritten.len(), 2);
        assert_eq!(rewritten[0].as_concat_text().trim(), "I'll update it.");
        assert!(!rewritten[0].as_concat_text().contains("[TOOL_CALLS]"));
        assert_eq!(
            rewritten[1].as_concat_text(),
            user_text,
            "user text must never be sanitized"
        );
    }

    #[test]
    fn leaked_mistral_tool_call_text_is_recovered_and_resolved() {
        let advertised = vec![rmcp::model::Tool::new(
            CALL_TOOL_TOOL_NAME,
            "run a tool",
            object!({"type": "object"}),
        )];
        let available = vec![rmcp::model::Tool::new(
            "nextcloud__nc_calendar_update_todo",
            "update a todo",
            object!({
                "type": "object",
                "properties": { "calendar_name": { "type": "string" } }
            }),
        )];
        let mut message = Message::assistant().with_text(
            "Updating now.\n[TOOL_CALLS]nextcloud__nc_calendar_update_todo[ARGS]{\"calendar_name\":\"watch-list\"}[/TOOL_CALLS]\nAll set.",
        );

        recover_leaked_tool_calls(&mut message, &advertised, &available, true);

        assert!(message
            .content
            .iter()
            .any(|content| matches!(content, MessageContent::ToolRequest(_))));
        assert_eq!(
            message
                .content
                .iter()
                .filter_map(|content| match content {
                    MessageContent::Text(text) => Some(text.text.as_str()),
                    _ => None,
                })
                .collect::<String>()
                .trim(),
            "Updating now.\n\nAll set."
        );
        assert!(!message.as_concat_text().contains("[TOOL_CALLS]"));

        prepare_tool_requests(&mut message, &advertised, &available, true);

        let call = message
            .content
            .iter()
            .find_map(|content| content.as_tool_request())
            .and_then(|request| request.tool_call.as_ref().ok())
            .expect("recovered call");
        assert_eq!(call.name.as_ref(), "nextcloud__nc_calendar_update_todo");
        assert_eq!(
            call.arguments.as_ref().unwrap()["calendar_name"],
            "watch-list"
        );
    }

    #[test]
    fn leaked_text_with_unknown_tool_stays_text() {
        let advertised = vec![rmcp::model::Tool::new(
            CALL_TOOL_TOOL_NAME,
            "run a tool",
            object!({"type": "object"}),
        )];
        let available = vec![rmcp::model::Tool::new(
            "calculator__add",
            "add a value",
            object!({"type": "object"}),
        )];
        let original = "[TOOL_CALLS]calculator__missing[ARGS]{\"value\":1}";
        let mut message = Message::assistant().with_text(original);

        recover_leaked_tool_calls(&mut message, &advertised, &available, true);

        assert_eq!(message.as_concat_text(), original);
        assert!(!message
            .content
            .iter()
            .any(|content| matches!(content, MessageContent::ToolRequest(_))));
    }
}
