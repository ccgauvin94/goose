//! Goose-specific inference request preparation.

use crate::agents::tool_deferral::{deferred_tool_names, ToolDeferralStrategy};
use crate::agents::tool_snapshot::ToolSnapshot;
use crate::agents::PromptManager;
use crate::agents::StateMachineServices;
use crate::config::GooseMode;
use crate::session::Session;
use crate::tool_inspection::ToolInspectionManager;
use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::inference::{InferenceRequestPreparer, PreparedInferenceRequest};
use oi_kit_agent::operation::{messages_since_kickoff, InferenceInput};
use oi_kit_providers::conversation::message::Message;
use oi_kit_providers::conversation::Conversation;
use std::collections::HashSet;
use std::sync::{Arc, Mutex as StdMutex};

pub struct GooseInferenceRequestPreparer<'a> {
    pub(crate) services: Arc<StateMachineServices>,
    pub(crate) tool_snapshot: Arc<StdMutex<Option<Arc<ToolSnapshot>>>>,
    pub(crate) tool_inspection_manager: &'a ToolInspectionManager,
    pub(crate) context_limit: usize,
    pub(crate) deferral: ToolDeferralStrategy,
    pub(crate) always_load_tools: HashSet<String>,
}

#[async_trait]
impl InferenceRequestPreparer<Session> for GooseInferenceRequestPreparer<'_> {
    async fn prepare_session(&self, session: &Session) -> Result<Option<Session>> {
        let (session, lease) = self.services.current_session_snapshot(session).await?;
        *self
            .tool_snapshot
            .lock()
            .expect("tool snapshot unavailable") = Some(Arc::new(lease));
        Ok(Some(session))
    }

    async fn prepare(
        &self,
        session: &Session,
        conversation: &Conversation,
        input: InferenceInput,
    ) -> Result<PreparedInferenceRequest> {
        #[cfg(feature = "code-mode")]
        let code_execution_mode = self
            .tool_snapshot
            .lock()
            .expect("tool snapshot unavailable")
            .as_ref()
            .is_some_and(|lease| {
                lease.is_enabled(crate::agents::platform_extensions::code_execution::EXTENSION_NAME)
            });
        #[cfg(not(feature = "code-mode"))]
        let code_execution_mode = false;

        let goose_mode = session.goose_mode;
        let snapshot = if self.deferral.is_wrapper() {
            self.tool_snapshot
                .lock()
                .expect("tool snapshot unavailable")
                .clone()
        } else {
            None
        };
        if goose_mode == GooseMode::SmartApprove {
            if let Some(snapshot) = snapshot.as_ref() {
                // wrapper mode hides MCP tools from the request's tool list; their
                // read-only hints still have to reach permission inspection or every
                // call falls through to the LLM read-only detector.
                let mut annotation_tools = input.tools.clone();
                annotation_tools.extend(snapshot.tools().await);
                self.tool_inspection_manager
                    .apply_tool_annotations(&annotation_tools);
            } else {
                self.tool_inspection_manager
                    .apply_tool_annotations(&input.tools);
            }
        }
        let tools =
            crate::agents::reply_parts::prepare_inference_tools(input.tools, code_execution_mode);
        let system_prompt =
            PromptManager::new().build_system_prompt(session, input.prompt_parts, goose_mode)?;
        let turn = messages_since_kickoff(conversation)?;
        let turn_start = turn
            .first()
            .and_then(|message| chrono::DateTime::from_timestamp(message.created, 0))
            .map(|timestamp| timestamp.with_timezone(&chrono::Local))
            .unwrap_or_else(chrono::Local::now);
        let last = turn
            .iter()
            .rev()
            .find(|message| message.is_turn_context())
            .map(Message::as_concat_text);
        let context_limit = Some(self.context_limit);
        let additional_messages = crate::agents::moim::turn_context_event(
            &session.working_dir,
            context_limit,
            input.moim_parts,
            turn_start,
        )
        .filter(|event| Some(event.as_concat_text()) != last)
        .into_iter()
        .collect();
        let permitted_tools = if self.deferral.is_wrapper() && !code_execution_mode {
            match snapshot {
                Some(snapshot) => {
                    let names = deferred_tool_names(&snapshot, &self.always_load_tools).await;
                    (!names.is_empty()).then_some(names)
                }
                None => None,
            }
        } else {
            None
        };
        Ok(PreparedInferenceRequest {
            system_prompt,
            tools,
            additional_messages,
            permitted_tools,
        })
    }
}
