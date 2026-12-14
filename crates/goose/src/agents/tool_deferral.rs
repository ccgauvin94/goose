//! How much of a tool's schema goose hands the model up front.
//!
//! Two strategies withhold MCP tool schemas, and they differ in what stands in for
//! the withheld definition:
//!
//! * `lookup` removes the tool from the request and publishes its name in the prompt.
//!   The model asks for the definition with `enable_tools`, and calling a name the
//!   request does not carry works only on a provider that lets it name one anyway.
//! * `stub` keeps the name in the request behind a one-property stand-in: the real
//!   arguments travel as JSON text in `arguments_json`, which no guided decoder
//!   constrains. The first call returns the definition instead of running the tool.
//!
//! `stub` exists because a grammar-constrained engine (llama.cpp's tool grammar, and
//! anything else that builds the name slot from the request's tools) cannot emit a
//! name it was not given: the name is a closed enumeration there, so `lookup` silently
//! collapses to "only the zero-argument tools are callable" — measured on Qwen4-35B-A3B
//! as 99 calls to `nc_calendar_list_calendars` in a row after the definition of
//! `nc_calendar_list_events` had been loaded. A stand-in keeps the name legal, and the
//! string envelope keeps the arguments expressible, for ~56 tokens a tool instead of
//! ~610.

use std::collections::HashSet;
use std::sync::Arc;

use rmcp::model::{JsonObject, MetaObject, Tool};
use serde_json::{json, Value};

use crate::agents::reply_parts::is_tool_visible_to_model;
use crate::agents::tool_snapshot::ToolSnapshot;

/// The `GOOSE_TOOL_DEFERRAL` setting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ToolDeferralStrategy {
    /// Every schema is sent with the request. The default.
    #[default]
    Off,
    /// Schemas are withheld and the model asks for them with `enable_tools`.
    /// Portable only across providers that let the model name an undeclared tool.
    Lookup,
    /// Schemas are withheld and a one-property stand-in carries each name, so the name
    /// stays legal on an engine whose tool-call grammar enumerates the tools it was sent.
    Stub,
    /// Schemas and names are both withheld; one call verb per extension carries them, and
    /// the prompt indexes extensions rather than tools. The head stops growing with the
    /// tool surface: `find_tools` and `enable_tools` are the only way to see names.
    Index,
}

impl ToolDeferralStrategy {
    /// An unset value and anything unrecognised are `off`; the setting is matched
    /// exactly so a typo fails safe.
    pub(crate) fn from_setting(value: Option<&str>) -> Self {
        match value {
            Some("lookup") => Self::Lookup,
            Some("stub") => Self::Stub,
            Some("index") => Self::Index,
            _ => Self::Off,
        }
    }

    /// Whether MCP tool schemas are kept out of the request at all.
    pub(crate) fn defers_tools(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether a withheld tool is represented by a stand-in rather than removed.
    pub(crate) fn uses_stubs(self) -> bool {
        matches!(self, Self::Stub)
    }

    /// Whether names and schemas are both behind a per-extension call verb.
    pub(crate) fn uses_index(self) -> bool {
        matches!(self, Self::Index)
    }
}

/// Set on a stand-in so the tool-call path can tell it from the real definition.
pub(crate) const STUB_META_KEY: &str = "goose_stub_tool";

/// The one property a stand-in carries: the real arguments, as JSON text.
pub(crate) const ARGUMENTS_JSON: &str = "arguments_json";

/// Named on a definition returned by a stand-in call, so the transcript records that
/// the schema is loaded without having to guess from the payload's shape.
pub(crate) const SCHEMA_LOADED_FOR: &str = "schema_loaded_for";

/// The schema every stand-in publishes: one property, deliberately unconstrained.
///
/// The property has to exist or the model cannot express a call at all, and it has to be
/// *open* — a `{"type": "string"}` slot makes both engines double-encode the arguments,
/// while an unconstrained slot lets them emit the object directly. Measured: 39 tokens a
/// stand-in against 21 for the provider's bare wrapper, i.e. ~18 tokens of schema for a
/// tool whose real definition costs hundreds.
pub(crate) fn stub_schema() -> JsonObject {
    json!({
        "type": "object",
        "properties": {ARGUMENTS_JSON: {}},
    })
    .as_object()
    .cloned()
    .unwrap_or_default()
}

/// The stand-in for `tool`: same name, same annotations, same owner metadata — only the
/// description and the argument schema are replaced, so dispatch, approval and argument
/// coercion still recognise the tool by name.
pub(crate) fn stub(tool: &Tool) -> Tool {
    let mut stub = tool.clone();
    // No description: the roster states the convention once, and 285 copies of a sentence
    // cost more than the schemas this whole strategy exists to withhold.
    stub.description = None;
    stub.input_schema = Arc::new(stub_schema());
    stub.output_schema = None;
    let mut meta = tool
        .meta
        .as_ref()
        .map(|meta| meta.0.clone())
        .unwrap_or_default();
    meta.insert(STUB_META_KEY.to_string(), Value::Bool(true));
    stub.meta = Some(MetaObject(meta));
    stub
}

/// Whether the request carries this tool as a stand-in rather than its definition.
pub(crate) fn is_stub(tool: &Tool) -> bool {
    tool.meta
        .as_ref()
        .and_then(|meta| meta.0.get(STUB_META_KEY))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Set on a per-extension call verb, naming the extension it dispatches into.
pub(crate) const DISPATCHER_META_KEY: &str = "goose_index_dispatcher";

/// The suffix that makes a call verb out of an extension name: `nextcloud__call`.
pub(crate) const DISPATCHER_SUFFIX: &str = "__call";

/// The two fields a call verb takes: the tool's name, and its arguments.
pub(crate) const TOOL_FIELD: &str = "tool";
pub(crate) const ARGUMENTS_FIELD: &str = "arguments";

/// What a call verb publishes: a name to resolve and an argument bag to hand on.
///
/// The name is a string on purpose — a guided decoder can constrain a tool's *name* slot to
/// the tools it was sent, but it cannot constrain the inside of a string, which is how a
/// name that is not in the block stays callable. The bag is unconstrained for the same
/// reason one level down.
pub(crate) fn dispatcher_schema() -> JsonObject {
    json!({
        "type": "object",
        "properties": {
            TOOL_FIELD: {"type": "string"},
            ARGUMENTS_FIELD: {},
        },
        "required": [TOOL_FIELD],
    })
    .as_object()
    .cloned()
    .unwrap_or_default()
}

/// The extension's bare tool names, carried on the verb's metadata.
///
/// The provider never sees this — only name, description and schema are serialised — so the
/// list costs no tokens. It is what lets a call written in the recipe's spelling
/// (`google-calendar_get_event`) be resolved to the tool that exists (`get_event`) instead of
/// being prefixed into a name nobody answers to.
pub(crate) const DISPATCHER_TOOLS_META_KEY: &str = "goose_index_tools";

/// The call verb for one extension: fixed for the session, ~47 tokens, and the only thing
/// that extension costs the head no matter how many tools sit behind it.
pub(crate) fn dispatcher(owner: &str, tools: &[String]) -> Tool {
    let mut meta = JsonObject::new();
    meta.insert(
        DISPATCHER_META_KEY.to_string(),
        Value::String(owner.to_string()),
    );
    meta.insert(
        "goose_extension".to_string(),
        Value::String(owner.to_string()),
    );
    meta.insert(
        DISPATCHER_TOOLS_META_KEY.to_string(),
        Value::Array(
            tools
                .iter()
                .map(|name| Value::String(name.clone()))
                .collect(),
        ),
    );
    let mut tool = Tool::new(
        format!("{owner}{DISPATCHER_SUFFIX}"),
        format!("Call a {owner} tool by name."),
        dispatcher_schema(),
    );
    tool.meta = Some(MetaObject(meta));
    tool
}

/// The extension a call verb dispatches into, if this tool is one.
pub(crate) fn dispatcher_owner(tool: &Tool) -> Option<String> {
    tool.meta
        .as_ref()
        .and_then(|meta| meta.0.get(DISPATCHER_META_KEY))
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// The bare tool names a call verb can reach.
pub(crate) fn dispatcher_tools(tool: &Tool) -> Vec<String> {
    tool.meta
        .as_ref()
        .and_then(|meta| meta.0.get(DISPATCHER_TOOLS_META_KEY))
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(|name| name.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn common_prefix(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count()
}

fn common_suffix(a: &str, b: &str) -> usize {
    a.bytes()
        .rev()
        .zip(b.bytes().rev())
        .take_while(|(x, y)| x == y)
        .count()
}

/// The bare tool name the model meant, resolved against what the extension actually has.
///
/// Small models write the name the recipe prose used (`google-calendar_get_event`, one
/// underscore) or drop a level (`GetLiveContext` for `homeassistant__GetLiveContext`).
/// Prefixing those blindly produced `google-calendar__google-calendar_get_event`, which no
/// tool answers to — 25 such failures in the first two days of `index`. So: exact,
/// case-insensitive, owner-prefix-stripped, suffix, then a unique nearest.
pub(crate) fn resolve_tool_name(owner: &str, raw: &str, known: &[String]) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty() || known.is_empty() {
        return None;
    }
    if let Some(hit) = known.iter().find(|name| name.eq_ignore_ascii_case(raw)) {
        return Some(hit.clone());
    }
    for prefix in [format!("{owner}__"), format!("{owner}_")] {
        if let Some(rest) = raw.strip_prefix(&prefix) {
            if let Some(hit) = known.iter().find(|name| name.eq_ignore_ascii_case(rest)) {
                return Some(hit.clone());
            }
        }
    }
    let lower = raw.to_ascii_lowercase();
    let mut suffix: Vec<&String> = known
        .iter()
        .filter(|name| {
            let name = name.to_ascii_lowercase();
            name.ends_with(&format!("__{lower}")) || name.ends_with(&lower)
        })
        .collect();
    suffix.sort();
    suffix.dedup();
    if suffix.len() == 1 {
        return Some(suffix[0].clone());
    }
    let mut scored: Vec<(usize, &String)> = known
        .iter()
        .filter_map(|name| {
            let candidate = name.to_ascii_lowercase();
            let shared = common_prefix(&lower, &candidate) + common_suffix(&lower, &candidate);
            (shared >= 4).then_some((shared, name))
        })
        .collect();
    scored.sort_by_key(|(shared, _)| std::cmp::Reverse(*shared));
    if let Some((best, hit)) = scored.first() {
        if scored.iter().filter(|(shared, _)| shared == best).count() == 1 {
            return Some((*hit).clone());
        }
    }
    None
}

/// Resolve a name against every verb in the request. Used when the extension the model named
/// has no such tool: a small model that wrote `assistant-state__thread_note` meant
/// `notify__thread_note`, and one unique hit across the verbs is worth taking.
pub(crate) fn resolve_across(tools: &[Tool], raw: &str) -> Option<(String, String)> {
    let mut hits: Vec<(String, String)> = tools
        .iter()
        .filter_map(|tool| {
            let owner = dispatcher_owner(tool)?;
            let bare = resolve_tool_name(&owner, raw, &dispatcher_tools(tool))?;
            Some((owner, bare))
        })
        .collect();
    hits.sort();
    hits.dedup();
    (hits.len() == 1).then(|| hits.remove(0))
}

/// The real call a call verb carries: the tool's name, resolved against the extension's
/// tools, and the arguments it was given. `None` when the call names nothing.
pub(crate) fn dispatcher_call(
    owner: &str,
    arguments: Option<&JsonObject>,
    known: &[String],
) -> Option<(String, Option<JsonObject>)> {
    let arguments = arguments?;
    let raw = arguments.get(TOOL_FIELD)?.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let bare = resolve_tool_name(owner, raw, known).unwrap_or_else(|| {
        let prefix = format!("{owner}__");
        raw.strip_prefix(&prefix).unwrap_or(raw).to_string()
    });
    let name = format!("{owner}__{bare}");
    let inner = match arguments.get(ARGUMENTS_FIELD) {
        Some(Value::Object(object)) => Some(object.clone()),
        Some(Value::String(text)) => {
            serde_json::from_str::<Value>(text.trim())
                .ok()
                .and_then(|value| match value {
                    Value::Object(object) => Some(object),
                    _ => None,
                })
        }
        _ => None,
    };
    Some((name, inner))
}

/// The arguments a stand-in carried, unwrapped from `arguments_json`.
///
/// Both shapes reach here because both engines reach for a different one: a string holding
/// JSON (what a `{"type": "string"}` slot produces) and the object itself (what the
/// unconstrained slot produces). `None` only when there were no arguments at all, and a
/// call that ignored the envelope is returned unchanged — an engine that does not constrain
/// tool names may emit the real arguments directly, and those must reach the tool as they
/// always have. So is a value that is neither: the tool's own validation should say what is
/// wrong, not goose quietly substituting an empty call.
pub(crate) fn unwrapped_arguments(arguments: Option<JsonObject>) -> Option<JsonObject> {
    let arguments = arguments?;
    if arguments.len() != 1 {
        return Some(arguments);
    }
    match arguments.get(ARGUMENTS_JSON) {
        Some(Value::Object(inner)) => Some(inner.clone()),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Some(JsonObject::new());
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(inner)) => Some(inner),
                _ => Some(arguments),
            }
        }
        _ => Some(arguments),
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
    use rmcp::model::Tool;
    use serde_json::json;

    use super::{
        is_stub, stub, unwrapped_arguments, ToolDeferralStrategy, ARGUMENTS_JSON,
        SCHEMA_LOADED_FOR, STUB_META_KEY,
    };

    #[test]
    fn lookup_is_recognised() {
        assert_eq!(
            ToolDeferralStrategy::from_setting(Some("lookup")),
            ToolDeferralStrategy::Lookup
        );
        assert_eq!(
            ToolDeferralStrategy::from_setting(Some("stub")),
            ToolDeferralStrategy::Stub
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
            Some("stubs"),
        ] {
            assert_eq!(
                ToolDeferralStrategy::from_setting(value),
                ToolDeferralStrategy::Off,
                "{value:?} must not enable deferral"
            );
        }
    }

    #[test]
    fn every_deferring_strategy_defers() {
        assert!(!ToolDeferralStrategy::Off.defers_tools());
        assert!(ToolDeferralStrategy::Lookup.defers_tools());
        assert!(ToolDeferralStrategy::Stub.defers_tools());
        assert!(!ToolDeferralStrategy::Lookup.uses_stubs());
        assert!(ToolDeferralStrategy::Stub.uses_stubs());
    }

    fn real_tool() -> Tool {
        Tool::new(
            "nextcloud__nc_calendar_list_events",
            "List calendar events in a window.",
            json!({
                "type": "object",
                "properties": {
                    "calendar_id": {"type": "integer"},
                    "start": {"type": "string"},
                    "end": {"type": "string"}
                },
                "required": ["calendar_id"]
            })
            .as_object()
            .unwrap()
            .clone(),
        )
    }

    #[test]
    fn a_stub_keeps_the_name_and_swaps_only_the_schema() {
        let stub = stub(&real_tool());
        assert_eq!(stub.name, real_tool().name);
        assert!(is_stub(&stub));
        assert!(!is_stub(&real_tool()));
        assert_eq!(
            stub.input_schema
                .get("properties")
                .unwrap()
                .as_object()
                .unwrap()
                .keys()
                .collect::<Vec<_>>(),
            vec![ARGUMENTS_JSON]
        );
        assert!(
            !serde_json::Value::Object(stub.input_schema.as_ref().clone())
                .to_string()
                .contains("calendar_id")
        );
    }

    #[test]
    fn the_envelope_unwraps_to_the_real_arguments() {
        let mut arguments = rmcp::model::JsonObject::new();
        arguments.insert(
            ARGUMENTS_JSON.to_string(),
            json!("{\"calendar_id\": 21, \"start\": \"2026-12-08\"}"),
        );
        assert_eq!(
            unwrapped_arguments(Some(arguments)),
            Some(
                json!({"calendar_id": 21, "start": "2026-12-08"})
                    .as_object()
                    .unwrap()
                    .clone()
            )
        );
    }

    #[test]
    fn the_object_a_stand_in_carries_unwraps_too() {
        // The unconstrained slot lets both engines emit the object itself rather than a
        // string holding one, which avoids double-encoding on the way in.
        let mut arguments = rmcp::model::JsonObject::new();
        arguments.insert(
            ARGUMENTS_JSON.to_string(),
            json!({"calendar_id": 21, "start": "2026-12-08"}),
        );
        assert_eq!(
            unwrapped_arguments(Some(arguments)),
            Some(
                json!({"calendar_id": 21, "start": "2026-12-08"})
                    .as_object()
                    .unwrap()
                    .clone()
            )
        );
    }

    #[test]
    fn arguments_that_did_not_use_the_envelope_pass_through() {
        let direct = json!({"calendar_id": 21}).as_object().unwrap().clone();
        assert_eq!(unwrapped_arguments(Some(direct.clone())), Some(direct));

        // A string that is not an object is left for the tool's own validation.
        let mut malformed = rmcp::model::JsonObject::new();
        malformed.insert(ARGUMENTS_JSON.to_string(), json!("not json"));
        assert_eq!(
            unwrapped_arguments(Some(malformed.clone())),
            Some(malformed)
        );

        let mut empty = rmcp::model::JsonObject::new();
        empty.insert(ARGUMENTS_JSON.to_string(), json!(""));
        assert_eq!(
            unwrapped_arguments(Some(empty)),
            Some(rmcp::model::JsonObject::new())
        );
    }

    #[test]
    fn prose_spellings_resolve_to_the_real_names() {
        use super::resolve_tool_name;
        let known: Vec<String> = ["get_event", "list_events", "list_calendars"]
            .iter()
            .map(|name| name.to_string())
            .collect();
        for raw in [
            "get_event",
            "google-calendar_get_event",
            "google-calendar__get_event",
        ] {
            assert_eq!(
                resolve_tool_name("google-calendar", raw, &known),
                Some("get_event".to_string()),
                "{raw} must resolve"
            );
        }
        assert_eq!(
            resolve_tool_name("google-calendar", "nonsense_xyz", &known),
            None
        );
    }

    #[test]
    fn a_dropped_level_resolves_too() {
        use super::resolve_tool_name;
        let known = vec!["homeassistant__GetLiveContext".to_string()];
        assert_eq!(
            resolve_tool_name("hass", "GetLiveContext", &known),
            Some("homeassistant__GetLiveContext".to_string())
        );
    }

    #[test]
    fn the_marker_names_the_tool_whose_schema_was_loaded() {
        // The transcript records the load by the tool's name, not by payload shape.
        assert_eq!(SCHEMA_LOADED_FOR, "schema_loaded_for");
        assert_eq!(STUB_META_KEY, "goose_stub_tool");
    }
}
