//! T-27 atomic 42 registration baseline and strict schema tests plus `describe_call` presenter summary.

use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::Value;

use super::openfile::open_file_in_panel_tool_spec;
use super::sidebar::sidebar_control_tool_spec;
use crate::tools::{is_read_only, tool_specs};

#[derive(Debug, Deserialize)]
struct SpecRow {
    name: String,
    description: String,
    parameters_json: String,
}

#[test]
fn tool_specs_original_39_names_and_schemas_preserved_and_new_3_strict() {
    let specs = tool_specs();
    assert_eq!(specs.len(), 42, "tool_specs must equal 42 after T-27");
    let baseline: Vec<SpecRow> = serde_json::from_str(include_str!("baseline39.json"))
        .expect("baseline39.json must be valid JSON array of 39 rows");
    assert_eq!(
        baseline.len(),
        39,
        "baseline fixture must hold exactly 39 rows"
    );

    for (idx, base) in baseline.iter().enumerate() {
        let live = &specs[idx];
        assert_eq!(
            live.name, base.name,
            "original tool {idx} name must keep relative order"
        );
        assert_eq!(
            live.description, base.description,
            "original tool {} description must stay byte-identical",
            base.name
        );
        assert_eq!(
            live.parameters_json, base.parameters_json,
            "original tool {} parameters_json must stay byte-identical (C17/R-005)",
            base.name
        );
    }

    let present_live = specs
        .iter()
        .find(|s| s.name == "present")
        .expect("present present");
    let present_base = baseline
        .iter()
        .find(|r| r.name == "present")
        .expect("baseline present");
    assert_eq!(
        present_live.parameters_json, present_base.parameters_json,
        "present schema must stay byte-identical"
    );
    assert_eq!(
        present_live.description, present_base.description,
        "present description must stay byte-identical"
    );

    let new_names = ["sidebar_control", "open_file_in_panel", "browser_control"];
    for (offset, expected_name) in new_names.iter().enumerate() {
        assert_eq!(
            specs[39 + offset].name,
            *expected_name,
            "appended new tool at slot {} must be {expected_name}",
            39 + offset
        );
    }

    for s in &specs {
        let v: Value = serde_json::from_str(&s.parameters_json)
            .unwrap_or_else(|e| panic!("schema for {} must parse as JSON: {e}", s.name));
        assert_eq!(
            v.get("type").and_then(Value::as_str),
            Some("object"),
            "all 42 schemas must be type:object per C17 (offender: {})",
            s.name
        );
    }
    for name in new_names {
        let spec = specs
            .iter()
            .find(|s| s.name == name)
            .expect("new tool registered");
        let v: Value = serde_json::from_str(&spec.parameters_json).expect("new schema JSON");
        assert_eq!(
            v.get("additionalProperties").and_then(Value::as_bool),
            Some(false),
            "each new UI panel tool schema must have additionalProperties:false ({name})"
        );
        assert!(!is_read_only(name), "is_read_only({name}) must be false");
    }

    let unique: BTreeSet<&str> = specs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(unique.len(), 42, "all 42 tool names must be unique");

    // Sidebar spec matches the approved 100014 contract (also pinned in sidebar tests).
    assert_eq!(sidebar_control_tool_spec().name, "sidebar_control");
    assert_eq!(open_file_in_panel_tool_spec().name, "open_file_in_panel");
}

#[test]
fn ui_panel_tools_describe_call_summaries_non_empty() {
    let d_side = crate::tools::describe_call(
        "sidebar_control",
        r#"{"action":"set_width","width_px":320}"#,
    );
    assert!(
        !d_side.is_empty(),
        "describe_call(sidebar_control) must be non-empty"
    );
    assert!(
        d_side.contains("sidebar") && d_side.contains("set_width"),
        "sidebar describe_call must name action, got: {d_side}"
    );

    let d_file = crate::tools::describe_call("open_file_in_panel", r#"{"path":"src/main.rs"}"#);
    assert!(
        !d_file.is_empty(),
        "describe_call(open_file_in_panel) must be non-empty"
    );
    assert!(
        d_file.contains("src/main.rs"),
        "open_file describe_call must name path, got: {d_file}"
    );

    let d_web = crate::tools::describe_call(
        "browser_control",
        r#"{"action":"navigate","url":"https://example.com"}"#,
    );
    assert!(
        !d_web.is_empty(),
        "describe_call(browser_control) must be non-empty"
    );
    assert!(
        d_web.contains("browser") && d_web.contains("https://example.com"),
        "browser describe_call must name action and url, got: {d_web}"
    );
}
