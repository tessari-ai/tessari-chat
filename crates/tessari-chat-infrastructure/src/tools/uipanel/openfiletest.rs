//! Schema and strict argument validator tests for `open_file_in_panel` (`C19`).

use std::path::Path;

use serde_json::{json, Value};

use super::openfile::{open_file_in_panel_tool_spec, validate_open_file_in_panel_args};
use super::port::PanelFileKind;

const EXPECTED_OPEN_DESC: &str = "Open an existing workspace file in the right side panel so the user can view it right now (image, video, audio, PDF/HTML, code or text, or file details). path must resolve inside the chat working roots and be a regular file. Pass focus=false only when the user asked for background display. Different from present, which only declares final deliverables.";

fn expect_open_err(args: &Value, needle: &str, label: &str) {
    match validate_open_file_in_panel_args(args) {
        Ok(v) => panic!("{label}: expected refusal containing '{needle}', got Ok({v:?})"),
        Err(e) => assert!(
            e.contains(needle),
            "{label}: expected refusal containing '{needle}', got: {e}"
        ),
    }
}

#[test]
fn open_file_in_panel_tool_schema_and_args_strict() {
    let spec = open_file_in_panel_tool_spec();
    assert_eq!(
        spec.name, "open_file_in_panel",
        "spec name must be open_file_in_panel"
    );
    assert_eq!(
        spec.description, EXPECTED_OPEN_DESC,
        "open_file_in_panel description must match 100014 contract verbatim"
    );
    let parsed: Value = serde_json::from_str(&spec.parameters_json).expect("parse parameters_json");
    let expected_schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["path"],
        "properties": {
            "path": {
                "type": "string",
                "minLength": 1,
                "description": "Path of an existing regular file inside the chat working roots (workspace-relative or absolute inside roots)."
            },
            "focus": {
                "type": "boolean",
                "default": true,
                "description": "When true (default) and the calling chat is foreground, open or expand the right side panel and show this file. Never lets background chats take over the visible panel."
            }
        }
    });
    assert_eq!(
        parsed, expected_schema,
        "open_file_in_panel schema JSON must equal 100014 contract"
    );
    assert!(
        !crate::tools::is_read_only("open_file_in_panel"),
        "is_read_only(open_file_in_panel) must be false"
    );

    let def_focus = validate_open_file_in_panel_args(&json!({"path": "docs/a.png"}))
        .expect("valid path without focus must succeed");
    assert_eq!(def_focus.path, "docs/a.png", "path must be preserved");
    assert!(def_focus.focus, "focus default must be true when omitted");
    let no_focus = validate_open_file_in_panel_args(&json!({"path": "docs/a.png", "focus": false}))
        .expect("explicit focus=false must succeed");
    assert!(!no_focus.focus, "explicit focus=false must be preserved");

    expect_open_err(&json!({"path": ""}), "path", "empty path refused");
    expect_open_err(&json!({}), "path", "missing path refused");
    expect_open_err(&json!({"path": 5}), "path", "non-string path refused");
    expect_open_err(
        &json!({"path": "a.txt", "extra": 1}),
        "extra",
        "unknown key refused",
    );
    expect_open_err(
        &json!({"path": "a.txt", "focus": "yes"}),
        "focus",
        "non-bool focus refused",
    );

    let kinds = [
        ("pic.png", PanelFileKind::Image),
        ("x.JPG", PanelFileKind::Image),
        ("m.mp4", PanelFileKind::Video),
        ("a.wav", PanelFileKind::Audio),
        ("p.html", PanelFileKind::Html),
        ("p.htm", PanelFileKind::Html),
        ("d.pdf", PanelFileKind::Pdf),
        ("n.md", PanelFileKind::Markdown),
        ("n.markdown", PanelFileKind::Markdown),
        ("m.rs", PanelFileKind::Code),
        ("s.py", PanelFileKind::Code),
        ("t.txt", PanelFileKind::Text),
        ("blob.zzz", PanelFileKind::Other),
        ("noext", PanelFileKind::Other),
    ];
    for (name, expected) in kinds {
        assert_eq!(
            PanelFileKind::from_path(Path::new(name)),
            expected,
            "PanelFileKind mapping mismatch for {name}"
        );
    }
}
