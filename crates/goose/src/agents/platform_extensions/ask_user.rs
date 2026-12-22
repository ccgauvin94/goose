use std::sync::Arc;
use std::time::Duration;

use crate::action_required_manager::{ActionRequiredManager, ElicitationOutcome};
use crate::agents::platform_extensions::{PlatformExtension, PlatformExtensionContext};
use crate::agents::tool_execution::ToolCallContext;
use crate::session::SessionType;
use anyhow::Result;
use async_trait::async_trait;
use indoc::indoc;
use oi_kit_agent::mcp::client::Error;
use rmcp::model::{
    CallToolResult, ContentBlock, Implementation, InitializeResult, JsonObject, ServerCapabilities,
    Tool, ToolAnnotations,
};
use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

pub static EXTENSION_NAME: &str = "ask_user";
pub const ASK_USER_TOOL_NAME: &str = "ask_user";

const MIN_OPTIONS: usize = 2;
const MAX_OPTIONS: usize = 5;
const ANSWER_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct AskOption {
    /// Short option label shown to the user (1-6 words).
    label: String,
    /// Optional one-line explanation of what choosing this option means.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct AskUserParams {
    /// Short title for the question, e.g. "Database" or "Next step".
    #[serde(default)]
    header: Option<String>,
    /// The question to ask the user, in one or two sentences.
    question: String,
    /// 2-5 mutually exclusive choices; put your recommended option first.
    options: Vec<AskOption>,
}

fn normalize_params(mut params: AskUserParams) -> std::result::Result<AskUserParams, String> {
    params.question = params.question.trim().to_string();
    if params.question.is_empty() {
        return Err("question must not be empty".to_string());
    }
    params.header = params
        .header
        .map(|header| header.trim().to_string())
        .filter(|header| !header.is_empty());

    if !(MIN_OPTIONS..=MAX_OPTIONS).contains(&params.options.len()) {
        return Err(format!(
            "options must contain between {MIN_OPTIONS} and {MAX_OPTIONS} choices (got {})",
            params.options.len()
        ));
    }

    let mut seen = std::collections::HashSet::new();
    for (index, option) in params.options.iter_mut().enumerate() {
        option.label = option.label.trim().to_string();
        if option.label.is_empty() {
            return Err(format!("option {} has an empty label", index + 1));
        }
        if !seen.insert(option.label.to_ascii_lowercase()) {
            return Err(format!("duplicate option label: {}", option.label));
        }
        option.description = option
            .description
            .take()
            .map(|description| description.trim().to_string())
            .filter(|description| !description.is_empty());
    }
    Ok(params)
}

fn build_request(params: &AskUserParams) -> (String, Value) {
    let options: Vec<Value> = params
        .options
        .iter()
        .map(|option| {
            let mut choice = json!({"const": option.label, "title": option.label});
            if let Some(description) = &option.description {
                choice["description"] = json!(description);
            }
            choice
        })
        .collect();

    let schema = json!({
        "type": "object",
        "title": params.header.clone().unwrap_or_else(|| "Question".to_string()),
        "description": params.question,
        "properties": {
            "choice": {
                "type": "string",
                "title": "Your answer",
                "oneOf": options
            }
        },
        "required": ["choice"]
    });
    (params.question.clone(), schema)
}

fn describe_outcome(outcome: ElicitationOutcome) -> String {
    match outcome {
        ElicitationOutcome::Accept(data) => {
            let choice = data
                .get("choice")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|choice| !choice.is_empty());
            match choice {
                Some(choice) => format!("The user chose: {choice}"),
                None => "The user accepted without choosing an option.".to_string(),
            }
        }
        ElicitationOutcome::Decline => "The user declined to answer.".to_string(),
        ElicitationOutcome::Cancel => "The user cancelled the question.".to_string(),
    }
}

async fn ask_with_manager(
    action_required: Arc<ActionRequiredManager>,
    session_id: String,
    tool_call_request_id: String,
    params: AskUserParams,
) -> std::result::Result<Vec<ContentBlock>, String> {
    let (message, schema) = build_request(&params);
    match action_required
        .request_and_wait(
            session_id,
            tool_call_request_id,
            message,
            schema,
            ANSWER_TIMEOUT,
        )
        .await
    {
        Ok(outcome) => Ok(vec![ContentBlock::text(describe_outcome(outcome))]),
        Err(error) if error.to_string().contains("Timeout waiting for user response") => Ok(vec![
            ContentBlock::text(
                "The user did not answer within 5 minutes. Continue without their answer, or ask again later.",
            ),
        ]),
        Err(error) => Err(format!("Could not ask the user: {error}")),
    }
}

pub struct AskUserClient {
    info: InitializeResult,
    context: PlatformExtensionContext,
}

impl AskUserClient {
    pub fn new(context: PlatformExtensionContext) -> Result<Self> {
        let info = InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                Implementation::new(EXTENSION_NAME.to_string(), "1.0.0".to_string())
                    .with_title("Ask User"),
            )
            .with_instructions(
                indoc! {r#"
                Ask the user a clarifying question with 2-5 selectable options using `ask_user`.

                Use it when a decision genuinely belongs to the user or the request is ambiguous enough
                that guessing would waste work — choosing an approach, a destination, or which of
                several valid interpretations to pursue. Write a concise question, short option labels
                with optional one-line descriptions, and put your recommended option first. The user's
                selection returns as the tool result.

                Do not use it for questions you can answer from files, code, or tool results, and never
                call it in scheduled or background runs where no one is present to answer.
            "#}
                .to_string(),
            );
        Ok(Self { info, context })
    }

    fn get_tools() -> Vec<Tool> {
        let schema = schema_for!(AskUserParams);
        let schema_value =
            serde_json::to_value(schema).expect("Failed to serialize AskUserParams schema");
        vec![Tool::new(
            ASK_USER_TOOL_NAME.to_string(),
            indoc! {r#"
                Ask the user a clarifying question with 2-5 selectable options.

                Use this when a decision belongs to the user or the request is ambiguous enough
                that guessing would waste work. Provide a concise `question` and 2-5 mutually
                exclusive `options` (short labels with optional one-line descriptions); put your
                recommended choice first. The selected option comes back as the tool result.
            "#}
            .to_string(),
            schema_value
                .as_object()
                .expect("schema is an object")
                .clone(),
        )
        .annotate(ToolAnnotations::from_raw(
            Some("Ask the user".to_string()),
            Some(true),
            Some(false),
            Some(false),
            Some(false),
        ))]
    }

    async fn is_interactive(&self, session_id: &str) -> bool {
        self.context
            .session_manager
            .get_session(session_id, false)
            .await
            .is_ok_and(|session| {
                matches!(session.session_type, SessionType::User | SessionType::Acp)
            })
    }

    async fn handle_ask(
        &self,
        ctx: &ToolCallContext,
        arguments: Option<JsonObject>,
    ) -> std::result::Result<Vec<ContentBlock>, String> {
        if !self.is_interactive(&ctx.session_id).await {
            return Err(
                "ask_user is only available in interactive chats; no one is here to answer."
                    .to_string(),
            );
        }
        let arguments = arguments.ok_or_else(|| "Missing arguments".to_string())?;
        let params: AskUserParams = serde_json::from_value(Value::Object(arguments))
            .map_err(|error| format!("Invalid arguments: {error}"))?;
        let params = normalize_params(params)?;
        let tool_call_request_id = ctx
            .tool_call_request_id
            .clone()
            .ok_or_else(|| "ask_user requires an active tool call".to_string())?;
        ask_with_manager(
            self.context.session_manager.action_required(),
            ctx.session_id.clone(),
            tool_call_request_id,
            params,
        )
        .await
    }
}

#[async_trait]
impl PlatformExtension for AskUserClient {
    async fn list_tools(&self, session_id: &str) -> Result<Vec<Tool>, Error> {
        if self.is_interactive(session_id).await {
            Ok(Self::get_tools())
        } else {
            Ok(Vec::new())
        }
    }

    async fn call_tool(
        &self,
        ctx: &ToolCallContext,
        name: &str,
        arguments: Option<JsonObject>,
        _cancellation_token: CancellationToken,
    ) -> Result<CallToolResult, Error> {
        let content = match name {
            ASK_USER_TOOL_NAME => self.handle_ask(ctx, arguments).await,
            _ => Err(format!("Unknown tool: {name}")),
        };
        match content {
            Ok(content) => Ok(CallToolResult::success(content)),
            Err(error) => Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                "Error: {error}"
            ))])),
        }
    }

    fn get_info(&self) -> Option<&InitializeResult> {
        Some(&self.info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::message::{ActionRequiredData, MessageContent};

    fn elicitation_fields(
        message: &crate::conversation::message::Message,
    ) -> (String, String, Value) {
        let MessageContent::ActionRequired(action) = &message.content[0] else {
            panic!("expected an ActionRequired message");
        };
        let ActionRequiredData::Elicitation {
            id,
            message,
            requested_schema,
        } = &action.data
        else {
            panic!("expected an elicitation");
        };
        (id.clone(), message.clone(), requested_schema.clone())
    }

    fn params(options: &[(&str, Option<&str>)]) -> AskUserParams {
        AskUserParams {
            header: Some("Database".to_string()),
            question: "Which database should this use?".to_string(),
            options: options
                .iter()
                .map(|(label, description)| AskOption {
                    label: label.to_string(),
                    description: description.map(str::to_string),
                })
                .collect(),
        }
    }

    #[test]
    fn schema_is_a_required_single_choice_enum() {
        let params = normalize_params(params(&[
            ("SQLite", Some("No extra service")),
            ("Postgres", None),
        ]))
        .unwrap();
        let (message, schema) = build_request(&params);
        assert_eq!(message, "Which database should this use?");
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["title"], "Database");
        assert_eq!(schema["description"], "Which database should this use?");
        assert_eq!(schema["required"], json!(["choice"]));
        let choice = &schema["properties"]["choice"];
        assert_eq!(choice["type"], "string");
        let options = choice["oneOf"].as_array().unwrap();
        assert_eq!(options.len(), 2);
        assert_eq!(options[0]["const"], "SQLite");
        assert_eq!(options[0]["title"], "SQLite");
        assert_eq!(options[0]["description"], "No extra service");
        assert_eq!(options[1]["const"], "Postgres");
        assert!(options[1].get("description").is_none());
    }

    #[test]
    fn validation_rejects_bad_option_sets() {
        assert!(normalize_params(params(&[("Only one", None)])).is_err());
        assert!(normalize_params(params(&[
            ("One", None),
            ("Two", None),
            ("Three", None),
            ("Four", None),
            ("Five", None),
            ("Six", None),
        ]))
        .is_err());
        assert!(normalize_params(params(&[("Same", None), ("same", None)])).is_err());
        assert!(normalize_params(params(&[("  ", None), ("Valid", None)])).is_err());
        let mut blank = params(&[("A", None), ("B", None)]);
        blank.question = "   ".to_string();
        assert!(normalize_params(blank).is_err());
        assert!(normalize_params(params(&[("A", None), ("B", None)])).is_ok());
    }

    #[test]
    fn outcome_text_names_the_choice_or_refusal() {
        assert_eq!(
            describe_outcome(ElicitationOutcome::Accept(json!({"choice": "SQLite"}))),
            "The user chose: SQLite"
        );
        assert_eq!(
            describe_outcome(ElicitationOutcome::Accept(json!({}))),
            "The user accepted without choosing an option."
        );
        assert_eq!(
            describe_outcome(ElicitationOutcome::Decline),
            "The user declined to answer."
        );
        assert_eq!(
            describe_outcome(ElicitationOutcome::Cancel),
            "The user cancelled the question."
        );
    }

    #[tokio::test]
    async fn ask_waits_for_the_form_answer_and_returns_it() {
        let manager = Arc::new(ActionRequiredManager::new());
        let mut receiver = manager
            .register_action_required_stream("session-1".to_string(), "call-1".to_string())
            .await;

        let ask = tokio::spawn(ask_with_manager(
            manager.clone(),
            "session-1".to_string(),
            "call-1".to_string(),
            params(&[("SQLite", None), ("Postgres", None)]),
        ));

        let message = tokio::time::timeout(Duration::from_secs(2), receiver.recv())
            .await
            .expect("action required message arrives")
            .expect("stream stays open");
        let (elicitation_id, elicitation_message, schema) = elicitation_fields(&message);
        assert_eq!(elicitation_message, "Which database should this use?");
        assert_eq!(
            schema["properties"]["choice"]["oneOf"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        manager
            .claim_response("session-1", &elicitation_id)
            .await
            .expect("claim pending elicitation")
            .submit(ElicitationOutcome::Accept(json!({"choice": "Postgres"})))
            .expect("submit answer");

        let result = tokio::time::timeout(Duration::from_secs(2), ask)
            .await
            .expect("ask completes")
            .expect("task joins")
            .expect("ask succeeds");
        let text = format!("{:?}", result);
        assert!(text.contains("The user chose: Postgres"), "{text}");
    }

    #[tokio::test]
    async fn decline_returns_a_plain_tool_result() {
        let manager = Arc::new(ActionRequiredManager::new());
        let mut receiver = manager
            .register_action_required_stream("session-1".to_string(), "call-2".to_string())
            .await;
        let ask = tokio::spawn(ask_with_manager(
            manager.clone(),
            "session-1".to_string(),
            "call-2".to_string(),
            params(&[("A", None), ("B", None)]),
        ));
        let message = receiver.recv().await.unwrap();
        let (elicitation_id, _, _) = elicitation_fields(&message);
        manager
            .claim_response("session-1", &elicitation_id)
            .await
            .unwrap()
            .submit(ElicitationOutcome::Decline)
            .unwrap();
        let result = ask.await.unwrap().unwrap();
        assert!(format!("{:?}", result).contains("The user declined to answer."));
    }
}
