//! Strict schema and argument validator tests for `sidebar_control` (`C18` `T-24`).

use serde_json::{json, Value};

use super::{sidebar_control_tool_spec, validate_sidebar_control_args, SidebarControlAction};

const EXPECTED_DESC: &str = "Control the user's left sidebar visibility and width so you can open, expand, narrow, or collapse it. action='show' expands it, 'hide' collapses it, 'toggle' flips it, 'set_width' sets width_px (220..480). Changes the visible left sidebar only for the calling foreground chat.";

fn spec_schema_value() -> Value {
    serde_json::from_str(&sidebar_control_tool_spec().parameters_json)
        .expect("sidebar_control parameters_json must be valid JSON")
}

fn refusal_err(res: Result<SidebarControlAction, String>) -> String {
    match res {
        Ok(v) => panic!("expected refusal Err but got Ok({v:?})"),
        Err(e) => e,
    }
}

fn assert_refusal_contains(args: &Value, needles: &[&str]) {
    let err = refusal_err(validate_sidebar_control_args(args));
    for n in needles {
        assert!(
            err.contains(n),
            "refusal for {args} must contain {n:?}, got: {err}"
        );
    }
}

fn check_schema_contract() {
    let spec = sidebar_control_tool_spec();
    assert_eq!(
        spec.name, "sidebar_control",
        "sidebar_control spec name must be sidebar_control"
    );
    assert_eq!(
        spec.description, EXPECTED_DESC,
        "sidebar_control description must match approved contract verbatim"
    );
    let s = spec_schema_value();
    assert_eq!(
        s.get("additionalProperties").and_then(Value::as_bool),
        Some(false),
        "sidebar_control schema must set additionalProperties:false"
    );
    assert_eq!(
        s.get("type").and_then(Value::as_str),
        Some("object"),
        "sidebar_control schema type must be object"
    );
    assert_eq!(
        s.get("required"),
        Some(&json!(["action"])),
        "sidebar_control required must be exactly [action]"
    );
    let props = s.get("properties").expect("properties object present");
    let action = props.get("action").expect("action property present");
    assert_eq!(action.get("type").and_then(Value::as_str), Some("string"));
    assert_eq!(
        action.get("enum"),
        Some(&json!(["show", "hide", "toggle", "set_width"])),
        "action enum must be show/hide/toggle/set_width"
    );
    let wp = props.get("width_px").expect("width_px property present");
    assert_eq!(
        wp.get("type").and_then(Value::as_str),
        Some("integer"),
        "width_px schema type must be integer"
    );
    assert_eq!(
        wp.get("minimum").and_then(Value::as_i64),
        Some(220),
        "width_px schema minimum must be 220"
    );
    assert_eq!(
        wp.get("maximum").and_then(Value::as_i64),
        Some(480),
        "width_px schema maximum must be 480"
    );
    assert!(
        props.get("width_px").is_some() && s.get("required") == Some(&json!(["action"])),
        "width_px must stay optional at schema level (conditional rule at validator)"
    );
}

fn check_valid_actions_and_invariants() {
    assert_eq!(
        validate_sidebar_control_args(&json!({"action": "show"})),
        Ok(SidebarControlAction::Show)
    );
    assert_eq!(
        validate_sidebar_control_args(&json!({"action": "hide"})),
        Ok(SidebarControlAction::Hide)
    );
    assert_eq!(
        validate_sidebar_control_args(&json!({"action": "toggle"})),
        Ok(SidebarControlAction::Toggle)
    );
    assert_eq!(
        validate_sidebar_control_args(&json!({"action": "set_width", "width_px": 220})),
        Ok(SidebarControlAction::SetWidth(220))
    );
    assert_eq!(
        validate_sidebar_control_args(&json!({"action": "set_width", "width_px": 276})),
        Ok(SidebarControlAction::SetWidth(276))
    );
    assert_eq!(
        validate_sidebar_control_args(&json!({"action": "set_width", "width_px": 480})),
        Ok(SidebarControlAction::SetWidth(480))
    );

    assert!(
        !crate::tools::is_read_only("sidebar_control"),
        "is_read_only(sidebar_control) must be false (ReadOnly excludes it)"
    );
    let specs = crate::tools::tool_specs();
    assert_eq!(specs.len(), 42, "tool_specs() must be 42 after T-27");
    for expected_ui in ["sidebar_control", "open_file_in_panel", "browser_control"] {
        assert!(
            specs.iter().any(|sp| sp.name == expected_ui),
            "{expected_ui} must be registered in tool_specs after T-27"
        );
    }
}

fn check_invalid_args() {
    assert_refusal_contains(&json!({"action": "set_width"}), &["width_px", "required"]);
    for a in ["show", "hide", "toggle"] {
        assert_refusal_contains(
            &json!({"action": a, "width_px": 300}),
            &["width_px", "forbidden"],
        );
    }
    assert_refusal_contains(
        &json!({"action": "set_width", "width_px": 219}),
        &["width_px", "220..480"],
    );
    assert_refusal_contains(
        &json!({"action": "set_width", "width_px": 481}),
        &["width_px", "220..480"],
    );
    assert_refusal_contains(
        &json!({"action": "set_width", "width_px": 300.5}),
        &["width_px"],
    );
    assert_refusal_contains(
        &json!({"action": "set_width", "width_px": "300"}),
        &["width_px"],
    );
    assert_refusal_contains(
        &json!({"action": "set_width", "width_px": true}),
        &["width_px"],
    );
    assert_refusal_contains(
        &json!({"action": "set_width", "width_px": null}),
        &["width_px"],
    );
    assert_refusal_contains(
        &json!({"action": "show", "extra": 1}),
        &["additionalProperties"],
    );
    assert_refusal_contains(&json!({}), &["action", "required"]);
    assert_refusal_contains(&json!({"action": "resize"}), &["action", "one of"]);
    assert_refusal_contains(&json!({"action": 123}), &["action", "string"]);
    assert_refusal_contains(&json!(123), &["arguments", "object"]);
}

#[test]
fn sidebar_control_tool_schema_and_args_strict() {
    check_schema_contract();
    check_valid_actions_and_invariants();
    check_invalid_args();
}
