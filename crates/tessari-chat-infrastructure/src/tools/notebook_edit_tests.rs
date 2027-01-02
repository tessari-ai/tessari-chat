//! Contract tests for upstream Claude Code `NotebookEdit` (RED before implementation).
//! Source anchors (retrieved 2026-12-25):
//! `agent-sdk/typescript.md` `NotebookEditInput` lines 3716-3722 and
//! `tools-reference.md` `NotebookEdit tool behavior` lines 470-486.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::{describe_call, execute_tool_with_roots, is_read_only, tool_specs};

fn temp_ws(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tessari-nb-edit-{tag}-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create temp dir: {e}"));
    dir.canonicalize()
        .unwrap_or_else(|e| panic!("canonicalize temp dir: {e}"))
}

fn sample_nb() -> Value {
    json!({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3"}},
        "cells": [
            {
                "cell_type": "code",
                "id": "c1",
                "metadata": {"tags": ["keep-tag"]},
                "source": ["print('old')\n"],
                "execution_count": 4,
                "outputs": [{"output_type": "stream", "name": "stdout", "text": "old\n"}]
            },
            {
                "cell_type": "markdown",
                "id": "m2",
                "metadata": {},
                "source": ["# Keep heading\n"]
            }
        ]
    })
}

fn write_nb(path: &Path, nb: &Value) {
    std::fs::write(
        path,
        serde_json::to_string_pretty(nb).unwrap_or_else(|e| panic!("ser json: {e}")),
    )
    .unwrap_or_else(|e| panic!("write nb: {e}"));
}

fn read_nb(path: &Path) -> Value {
    let s = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read nb: {e}"));
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("parse nb: {e}"))
}

fn spec_for() -> tessari_chat_core::engines::ToolSpec {
    tool_specs()
        .into_iter()
        .find(|s| s.name == "NotebookEdit")
        .unwrap_or_else(|| panic!("missing NotebookEdit schema in tool_specs()"))
}

#[test]
fn notebook_edit_schema_matches_upstream_fields_and_order() {
    let s = spec_for();
    assert!(!is_read_only("NotebookEdit"), "NotebookEdit writes files");
    assert_eq!(
        tool_specs().len(),
        42,
        "37 base + NotebookEdit + ReportFindings + 3 UI panel tools = 42"
    );
    let raw = &s.parameters_json;
    let order = [
        "\"notebook_path\":",
        "\"cell_id\":",
        "\"new_source\":",
        "\"cell_type\":",
        "\"edit_mode\":",
    ];
    let mut prev = None;
    for key in order {
        let pos = raw
            .find(key)
            .unwrap_or_else(|| panic!("key {key} absent in {raw}"));
        if let Some(p) = prev {
            assert!(pos > p, "{key} order in {raw}");
        }
        prev = Some(pos);
    }
    let sc: Value = serde_json::from_str(raw).unwrap_or_else(|e| panic!("valid schema json: {e}"));
    assert_eq!(sc["type"], "object");
    assert_eq!(sc["additionalProperties"], false);
    assert_eq!(sc["required"], json!(["notebook_path", "new_source"]));
    assert!(sc["properties"].get("file_path").is_none());
    assert_eq!(
        sc["properties"]["cell_type"]["enum"],
        json!(["code", "markdown"])
    );
    assert_eq!(
        sc["properties"]["edit_mode"]["enum"],
        json!(["replace", "insert", "delete"])
    );
    assert_eq!(sc["properties"]["edit_mode"]["default"], "replace");
    assert!(
        s.description.len() > 40,
        "description non-trivial: {}",
        s.description
    );
    assert_eq!(
        describe_call(
            "NotebookEdit",
            r#"{"notebook_path":"notebooks/a.ipynb","new_source":"x","cell_id":"c1"}"#
        ),
        "notebooks/a.ipynb"
    );
}

#[test]
fn notebook_edit_replace_clears_code_outputs_and_preserves_rest() {
    let ws = temp_ws("replace");
    let nb_path = ws.join("analysis.ipynb");
    write_nb(&nb_path, &sample_nb());
    let out = execute_tool_with_roots(
        "NotebookEdit",
        &json!({
            "notebook_path": "analysis.ipynb",
            "cell_id": "c1",
            "new_source": "print('new')\n"
        })
        .to_string(),
        ws.to_str(),
        &[],
    );
    let msg = out.unwrap_or_else(|e| panic!("replace failed: {e}"));
    assert!(msg.contains("replace"), "mode in confirmation: {msg}");
    let after = read_nb(&nb_path);
    let cells = after["cells"]
        .as_array()
        .unwrap_or_else(|| panic!("cells array"));
    assert_eq!(cells.len(), 2);
    assert_eq!(cells[0]["source"], json!("print('new')\n"));
    assert!(
        cells[0]["execution_count"].is_null(),
        "execution count cleared"
    );
    assert_eq!(cells[0]["outputs"], json!([]), "outputs cleared");
    assert_eq!(cells[0]["metadata"], json!({"tags": ["keep-tag"]}));
    assert_eq!(cells[0]["id"], "c1");
    assert_eq!(cells[1]["source"], json!(["# Keep heading\n"]));
    assert_eq!(after["nbformat"], json!(4));
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn notebook_edit_insert_start_after_target_and_delete_modes() {
    let ws = temp_ws("modes");
    let nb_path = ws.join("book.ipynb");
    write_nb(&nb_path, &sample_nb());

    let out_ins0 = execute_tool_with_roots(
        "NotebookEdit",
        &json!({
            "notebook_path": "book.ipynb",
            "new_source": "# Top note",
            "cell_type": "markdown",
            "edit_mode": "insert"
        })
        .to_string(),
        ws.to_str(),
        &[],
    );
    out_ins0.unwrap_or_else(|e| panic!("insert at start failed: {e}"));
    let after = read_nb(&nb_path);
    let cells = after["cells"]
        .as_array()
        .unwrap_or_else(|| panic!("cells array"));
    assert_eq!(cells.len(), 3);
    assert_eq!(cells[0]["cell_type"], "markdown");
    assert_eq!(cells[0]["source"], json!("# Top note"));
    let new_id = cells[0]["id"].as_str().unwrap_or("");
    assert!(!new_id.is_empty(), "inserted cell must have an id");

    let out_ins_after = execute_tool_with_roots(
        "NotebookEdit",
        &json!({
            "notebook_path": "book.ipynb",
            "cell_id": "c1",
            "new_source": "x = 1",
            "cell_type": "code",
            "edit_mode": "insert"
        })
        .to_string(),
        ws.to_str(),
        &[],
    );
    out_ins_after.unwrap_or_else(|e| panic!("insert after c1 failed: {e}"));
    let after2 = read_nb(&nb_path);
    let cells2 = after2["cells"]
        .as_array()
        .unwrap_or_else(|| panic!("cells array"));
    assert_eq!(cells2.len(), 4);
    assert_eq!(cells2[1]["id"], "c1");
    assert_eq!(cells2[2]["source"], json!("x = 1"));
    assert_eq!(cells2[2]["cell_type"], "code");
    assert_eq!(cells2[2]["outputs"], json!([]));
    assert!(cells2[2]["execution_count"].is_null());
    let ins_code_id = cells2[2]["id"].as_str().unwrap_or("");
    assert!(!ins_code_id.is_empty() && ins_code_id != "c1");

    let out_del = execute_tool_with_roots(
        "NotebookEdit",
        &json!({
            "notebook_path": "book.ipynb",
            "cell_id": "c1",
            "new_source": "",
            "edit_mode": "delete"
        })
        .to_string(),
        ws.to_str(),
        &[],
    );
    out_del.unwrap_or_else(|e| panic!("delete failed: {e}"));
    let after3 = read_nb(&nb_path);
    let cells3 = after3["cells"]
        .as_array()
        .unwrap_or_else(|| panic!("cells array"));
    assert_eq!(cells3.len(), 3);
    assert!(cells3.iter().all(|c| c["id"] != "c1"));
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn notebook_edit_refusals_name_cause_and_confine_sandbox() {
    let parent = temp_ws("sandbox");
    let ws = parent.join("work");
    std::fs::create_dir_all(&ws).unwrap_or_else(|e| panic!("mkdir work: {e}"));
    let outside_nb = parent.join("outside.ipynb");
    write_nb(&outside_nb, &sample_nb());
    let before_bytes = std::fs::read(&outside_nb).unwrap_or_else(|e| panic!("read outside: {e}"));

    let sandbox_err = execute_tool_with_roots(
        "NotebookEdit",
        &json!({
            "notebook_path": "../outside.ipynb",
            "cell_id": "c1",
            "new_source": "pwned"
        })
        .to_string(),
        ws.to_str(),
        &[],
    );
    let serr = sandbox_err.err().unwrap_or_default();
    assert!(!serr.is_empty(), "sandbox traversal must be refused");
    assert!(
        !serr.contains("unknown tool"),
        "reached sandbox guard, not unknown tool: {serr}"
    );
    let after_bytes =
        std::fs::read(&outside_nb).unwrap_or_else(|e| panic!("read outside after: {e}"));
    assert_eq!(before_bytes, after_bytes, "outside notebook unchanged");

    write_nb(&ws.join("nb.ipynb"), &sample_nb());
    let cases: Vec<(Value, &[&str])> = vec![
        (
            json!({"notebook_path": "nb.ipynb", "new_source": "x", "edit_mode": "replace"}),
            &["cell_id"],
        ),
        (
            json!({"notebook_path": "nb.ipynb", "cell_id": "missing-c1", "new_source": "x", "edit_mode": "delete"}),
            &["c1"],
        ),
        (
            json!({"notebook_path": "nb.ipynb", "new_source": "x", "edit_mode": "insert"}),
            &["cell_type", "insert"],
        ),
        (
            json!({"notebook_path": "nb.ipynb", "cell_id": "missing-cell", "new_source": "x"}),
            &["missing-cell"],
        ),
        (
            json!({"notebook_path": "absent.ipynb", "cell_id": "c1", "new_source": "x"}),
            &["absent.ipynb"],
        ),
    ];
    for (args, needles) in cases {
        let r = execute_tool_with_roots("NotebookEdit", &args.to_string(), ws.to_str(), &[]);
        let e = r.err().unwrap_or_default().to_lowercase();
        assert!(!e.is_empty(), "expected refusal for {args}");
        assert!(
            !e.contains("unknown tool"),
            "dispatch must reach NotebookEdit: {e}"
        );
        for n in needles {
            assert!(
                e.contains(&n.to_lowercase()),
                "refusal '{e}' must name '{n}' for {args}"
            );
        }
    }

    let raw_bytes = [0xff_u8, 0xfe, 0x41, 0x80];
    std::fs::write(ws.join("bad.ipynb"), raw_bytes)
        .unwrap_or_else(|e| panic!("write bad bytes: {e}"));
    let bad_utf = execute_tool_with_roots(
        "NotebookEdit",
        &json!({"notebook_path": "bad.ipynb", "cell_id": "c1", "new_source": "x"}).to_string(),
        ws.to_str(),
        &[],
    )
    .err()
    .unwrap_or_default()
    .to_lowercase();
    assert!(
        bad_utf.contains("utf"),
        "non-UTF-8 refusal names utf: {bad_utf}"
    );
    let _ = std::fs::remove_dir_all(&parent);
}
