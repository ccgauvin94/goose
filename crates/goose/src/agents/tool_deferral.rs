//! How much of a tool's schema goose hands the model up front.

use std::collections::HashSet;

use crate::agents::reply_parts::is_tool_visible_to_model;
use crate::agents::tool_snapshot::ToolSnapshot;

/// The `GOOSE_TOOL_DEFERRAL` setting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ToolDeferralStrategy {
    /// Every schema is sent with the request. The default.
    #[default]
    Off,
    /// Schemas are withheld and the model asks for them with `enable_tools`,
    /// then calls the real tool name directly. Requires an engine that lets
    /// the model call a tool not in the request's tool list.
    Lookup,
    /// Engine-agnostic deferral. The model sees two fixed tools, `enable_tools`
    /// (loads definitions into the transcript tail) and `call_tool` (dispatches
    /// by name inside its arguments). The real MCP tool names never enter the
    /// request's tool list, so engines that validate offered names or build a
    /// grammar over them still work, and the head stays fixed for the session.
    Wrapper,
}

impl ToolDeferralStrategy {
    /// `lookup` and `wrapper` are matched exactly; anything else, including
    /// an unset value, is `off`.
    pub(crate) fn from_setting(value: Option<&str>) -> Self {
        match value {
            Some("lookup") => Self::Lookup,
            Some("wrapper") => Self::Wrapper,
            _ => Self::Off,
        }
    }

    /// Whether MCP tool schemas are kept out of the eager tool list at all.
    pub(crate) fn defers_tools(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(crate) fn is_wrapper(self) -> bool {
        matches!(self, Self::Wrapper)
    }
}

/// The MCP tool names a deferring strategy withholds from the eager schemas:
/// model-visible tools not pinned eager by `GOOSE_TOOL_DEFERRAL_ALWAYS_LOAD`.
/// Platform extension tools are never deferred.
pub(crate) async fn deferred_tool_names(
    snapshot: &ToolSnapshot,
    always_load_tools: &HashSet<String>,
) -> Vec<String> {
    let platform_names: HashSet<_> = snapshot
        .platform_tools()
        .await
        .into_iter()
        .map(|tool| tool.name.to_string())
        .collect();
    snapshot
        .mcp
        .tools()
        .await
        .into_iter()
        .filter(is_tool_visible_to_model)
        .filter(|tool| !platform_names.contains(tool.name.as_ref()))
        .filter(|tool| !always_load_tools.contains(tool.name.as_ref()))
        .map(|tool| tool.name.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::ToolDeferralStrategy;

    #[test]
    fn lookup_and_wrapper_are_recognised() {
        assert_eq!(
            ToolDeferralStrategy::from_setting(Some("lookup")),
            ToolDeferralStrategy::Lookup
        );
        assert_eq!(
            ToolDeferralStrategy::from_setting(Some("wrapper")),
            ToolDeferralStrategy::Wrapper
        );
    }

    #[test]
    fn everything_else_is_off() {
        for value in [
            None,
            Some(""),
            Some("off"),
            Some("true"),
            Some("stub"),
            Some("index"),
            Some("provider"),
            Some("LOOKUP"),
            Some(" wrapper"),
        ] {
            assert_eq!(
                ToolDeferralStrategy::from_setting(value),
                ToolDeferralStrategy::Off,
                "{value:?} must not enable deferral"
            );
        }
    }

    #[test]
    fn only_deferring_strategies_defer_and_only_wrapper_wraps() {
        assert!(!ToolDeferralStrategy::Off.defers_tools());
        assert!(ToolDeferralStrategy::Lookup.defers_tools());
        assert!(ToolDeferralStrategy::Wrapper.defers_tools());
        assert!(!ToolDeferralStrategy::Lookup.is_wrapper());
        assert!(ToolDeferralStrategy::Wrapper.is_wrapper());
    }
}
