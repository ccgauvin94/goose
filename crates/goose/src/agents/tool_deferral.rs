//! How much of a tool's schema goose hands the model up front.
//!
//! One strategy withholds MCP tool schemas: the prompt publishes discovery
//! (goose's own `enable_tools` loop), and the provider does not see a withheld
//! schema until the transcript carries it.

use std::collections::HashSet;

use crate::agents::reply_parts::is_tool_visible_to_model;
use crate::agents::tool_snapshot::ToolSnapshot;

/// The `GOOSE_TOOL_DEFERRAL` setting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ToolDeferralStrategy {
    /// Every schema is sent with the request. The default.
    #[default]
    Off,
    /// Schemas are withheld and the model asks for them with `enable_tools`.
    /// Portable across providers, because goose does the publishing.
    Lookup,
}

impl ToolDeferralStrategy {
    /// `lookup` is matched exactly; anything else, including an unset value, is
    /// `off`. `lookup` keeps the semantics it had when the setting was a boolean.
    pub(crate) fn from_setting(value: Option<&str>) -> Self {
        match value {
            Some("lookup") => Self::Lookup,
            _ => Self::Off,
        }
    }

    /// Whether MCP tool schemas are kept out of the request at all.
    pub(crate) fn defers_tools(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// The MCP tool names the request withholds: the non-platform, model-visible
/// tools not pinned eager by `GOOSE_TOOL_DEFERRAL_ALWAYS_LOAD`. The set is fixed
/// for the session — nothing is promoted out of it.
pub(crate) async fn deferred_tool_names(
    snapshot: &ToolSnapshot,
    always_load_tools: &HashSet<String>,
) -> Vec<String> {
    snapshot
        .mcp
        .tools()
        .await
        .into_iter()
        .filter(is_tool_visible_to_model)
        .filter(|tool| !always_load_tools.contains(tool.name.as_ref()))
        .map(|tool| tool.name.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::ToolDeferralStrategy;

    #[test]
    fn lookup_is_recognised() {
        assert_eq!(
            ToolDeferralStrategy::from_setting(Some("lookup")),
            ToolDeferralStrategy::Lookup
        );
    }

    #[test]
    fn everything_else_is_off() {
        for value in [
            None,
            Some(""),
            Some("off"),
            Some("true"),
            Some("LOOKUP"),
            Some(" lookup"),
        ] {
            assert_eq!(
                ToolDeferralStrategy::from_setting(value),
                ToolDeferralStrategy::Off,
                "{value:?} must not enable deferral"
            );
        }
    }

    #[test]
    fn only_lookup_defers_tools() {
        assert!(!ToolDeferralStrategy::Off.defers_tools());
        assert!(ToolDeferralStrategy::Lookup.defers_tools());
    }
}
