//! Schema parity tests for the dsh-compatible tool surface.

use super::*;
use std::path::PathBuf;

fn root(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dsh-schema-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp root");
    dir.canonicalize().expect("canonical temp root")
}

fn spec(name: &str) -> ToolSpec {
    tool_specs()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("missing tool spec {name}"))
}

#[test]
fn schema_properties_preserve_dsh_parameter_order_in_raw_json() {
    for (tool, expected_keys) in [
        ("read", &["file_path", "offset", "limit"][..]),
        ("write", &["file_path", "content"][..]),
        (
            "edit",
            &["file_path", "old_string", "new_string", "replace_all"][..],
        ),
        (
            "bash",
            &[
                "description",
                "command",
                "timeoutMs",
                "workdir",
                "run_in_background",
            ][..],
        ),
    ] {
        let s = spec(tool);
        let raw = &s.parameters_json;
        let start =
            raw.find("\"properties\":{").expect("properties start") + "\"properties\":{".len();
        let end = raw.find("},\"required\"").expect("properties end");
        assert!(end > start, "well-formed properties slice for {tool}");
        let slice = &raw[start..end];
        let mut prev: Option<usize> = None;
        for key in expected_keys {
            let pos = slice
                .find(&format!("\"{key}\":"))
                .unwrap_or_else(|| panic!("key {key} present in {tool} properties: {slice}"));
            if let Some(p) = prev {
                assert!(
                    pos > p,
                    "{tool} property {key} must follow previous in dsh order: {slice}"
                );
            }
            prev = Some(pos);
        }
    }
}

#[test]
fn tool_specs_offer_thirty_seven_tools_with_draw_table() {
    // User directive 2026-12-25 (R-005 amendment): draw_table is the 37th offered schema;
    // the other 36 names (35 dsh + read_skill_ref) remain exact and unchanged below.
    let specs = tool_specs();
    let mut names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
    names.sort_unstable();
    let mut expected = vec![
        "ask_user_question",
        "bash",
        "create_goal",
        "edit",
        "get_goal",
        "glob",
        "grep",
        "job_kill",
        "job_list",
        "job_output",
        "present",
        "read",
        "read_image",
        "read_skill_ref",
        "skill",
        "todo_write",
        "update_goal",
        "working_directory",
        "write",
        "web_fetch",
        "web_search",
        "str_replace_editor",
        "terminal_open",
        "terminal_send",
        "terminal_read",
        "terminal_signal",
        "terminal_close",
        "terminal_list",
        "load_workspace_dependencies",
        "subagent",
        "subagent_fork",
        "list_agents",
        "send_message",
        "interrupt_agent",
        "list_subagent_models",
        "workflow",
        "draw_table",
        "NotebookEdit",
        "ReportFindings",
    ];
    assert_eq!(expected.len(), 39);
    let dsh_only: Vec<&&str> = expected
        .iter()
        .filter(|n| {
            **n != "draw_table"
                && **n != "read_skill_ref"
                && **n != "NotebookEdit"
                && **n != "ReportFindings"
        })
        .collect();
    assert_eq!(dsh_only.len(), 35, "exact 35 dsh tools preserved");
    expected.sort_unstable();
    assert_eq!(
        names.len(),
        42,
        "offered catalog must contain 42 tools after T-27"
    );
    let new_ui = ["sidebar_control", "open_file_in_panel", "browser_control"];
    let mut baseline_live: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| !new_ui.contains(n))
        .collect();
    baseline_live.sort_unstable();
    assert_eq!(
        baseline_live, expected,
        "original 39 offered names excluding 3 UI panel tools must remain exact baseline set"
    );
    for u in new_ui {
        assert!(names.contains(&u), "{u} must be offered after T-27");
    }

    for s in &specs {
        let schema: serde_json::Value =
            serde_json::from_str(&s.parameters_json).expect("schema json");
        assert_eq!(schema["type"], "object", "type for {}", s.name);
        assert!(
            schema["properties"].is_object(),
            "properties for {}",
            s.name
        );
        if s.name == "job_list"
            || s.name == "get_goal"
            || s.name == "terminal_list"
            || s.name == "load_workspace_dependencies"
            || s.name == "list_agents"
            || s.name == "list_subagent_models"
        {
            assert!(
                schema.get("required").is_none(),
                "schema omits required key: {schema}"
            );
            if s.name != "list_agents" && s.name != "list_subagent_models" {
                assert_eq!(
                    schema["properties"],
                    serde_json::json!({}),
                    "empty properties for {}",
                    s.name
                );
            }
        } else if s.name == "working_directory" {
            assert!(
                schema.get("required").is_none(),
                "working_directory cd is optional without required: {schema}"
            );
        } else {
            assert!(
                schema["required"].is_array(),
                "required array for {}",
                s.name
            );
        }
        assert!(
            !s.description.trim().is_empty(),
            "non-empty description for {}",
            s.name
        );
    }

    let required_of = |name: &str| -> Vec<String> {
        let sc: serde_json::Value =
            serde_json::from_str(&spec(name).parameters_json).expect("test expectation");
        sc["required"]
            .as_array()
            .expect("test expectation")
            .iter()
            .map(|v| v.as_str().expect("test expectation").to_string())
            .collect()
    };
    assert_eq!(required_of("read"), vec!["file_path"]);
    assert_eq!(required_of("write"), vec!["file_path", "content"]);
    assert_eq!(
        required_of("edit"),
        vec!["file_path", "old_string", "new_string"]
    );
    assert_eq!(required_of("glob"), vec!["pattern"]);
    assert_eq!(required_of("grep"), vec!["pattern"]);
    assert_eq!(required_of("bash"), vec!["description", "command"]);
    assert_eq!(required_of("skill"), vec!["name"]);
    assert_eq!(required_of("todo_write"), vec!["todos"]);
    assert_eq!(required_of("read_skill_ref"), vec!["skill"]);

    let read_sc: serde_json::Value =
        serde_json::from_str(&spec("read").parameters_json).expect("test expectation");
    assert_eq!(read_sc["properties"]["file_path"]["type"], "string");
    assert_eq!(read_sc["properties"]["offset"]["type"], "number");
    assert_eq!(read_sc["properties"]["limit"]["type"], "number");
    assert!(read_sc["properties"]["limit"]["description"]
        .as_str()
        .unwrap_or("")
        .contains("2000"));

    let todo_sc: serde_json::Value =
        serde_json::from_str(&spec("todo_write").parameters_json).expect("test expectation");
    let status_enum = todo_sc["properties"]["todos"]["items"]["properties"]["status"]["enum"]
        .as_array()
        .expect("status enum");
    assert_eq!(status_enum.len(), 3);
    assert_eq!(status_enum[0], "pending");
    assert_eq!(status_enum[1], "in_progress");
    assert_eq!(status_enum[2], "completed");

    let skill_spec = spec("skill");
    assert_eq!(
        skill_spec.description,
        "Load the full instructions for a skill. Call it before acting on a task that names or clearly matches a skill in the session skill catalog."
    );
    assert!(spec("write")
        .description
        .contains("Create or fully replace"));
}

#[test]
fn legacy_invented_tools_are_neither_offered_nor_executed() {
    let r = root("no-legacy");
    let wd = r.to_str().expect("test expectation");
    for gone in [
        "list_files",
        "read_file",
        "write_file",
        "append_file",
        "edit_file",
        "run_command",
        "get_working_dir",
        "context_info",
        "list_skills",
        "list_skill_refs",
        "delete_file",
    ] {
        assert!(
            !tool_specs().iter().any(|s| s.name == gone),
            "legacy tool {gone} must not be offered"
        );
        assert!(
            !is_read_only(gone),
            "legacy tool {gone} not marked read-only"
        );
        let res = execute_tool(gone, r#"{"path":"x.txt","content":"bad"}"#, Some(wd));
        assert!(
            res.is_err(),
            "legacy tool {gone} must refuse execution: {res:?}"
        );
    }
    assert!(
        !r.join("x.txt").exists(),
        "deleted write_file handler must not write files"
    );
    let _ = std::fs::remove_dir_all(&r);
}

#[test]
fn skill_prune_ceiling_keeps_large_skill_bodies_whole() {
    let body = "instruction text for skill execution\n".repeat(600); // ~22 KB
    let kept = prune_tool_output_for("skill", &body);
    assert!(
        kept.contains("instruction text for skill execution"),
        "not mid-truncated"
    );
    assert!(
        !kept.contains("omitted"),
        "skill body under 96000 chars not pruned: {}",
        kept.len()
    );
    let bash_big = "x".repeat(20_000);
    assert!(prune_tool_output_for("bash", &bash_big).contains("omitted"));
}

#[test]
fn todo_write_dsh_todos_summary_and_validation() {
    let out = execute_tool(
        "todo_write",
        r#"{"todos":[{"content":"one","status":"completed"},{"content":"two","status":"in_progress"},{"content":"three","status":"pending"}]}"#,
        None,
    )
    .expect("todo_write ok");
    assert_eq!(
        out, "Updated todo list: 1 pending, 1 in progress, 1 completed.",
        "{out}"
    );

    assert!(execute_tool(
        "todo_write",
        r#"{"todos":[{"content":" ","status":"pending"}]}"#,
        None
    )
    .is_err());
    assert!(execute_tool(
        "todo_write",
        r#"{"todos":[{"content":"dup","status":"pending"},{"content":"dup","status":"completed"}]}"#,
        None
    )
    .is_err());
}

#[test]
fn is_read_only_and_describe_call_match_dsh_surface() {
    let read_only_names = [
        "glob",
        "grep",
        "read",
        "skill",
        "todo_write",
        "read_skill_ref",
        "job_output",
        "job_list",
        "get_goal",
        "present",
        "read_image",
        "ask_user_question",
        "terminal_read",
        "terminal_list",
        "load_workspace_dependencies",
        "subagent",
        "subagent_fork",
        "list_agents",
        "send_message",
        "interrupt_agent",
        "list_subagent_models",
        "workflow",
        "draw_table",
        "ReportFindings",
    ];
    assert_eq!(
        read_only_names.len(),
        24,
        "22 Strata read-only + draw_table + ReportFindings = 24"
    );
    let write_names = [
        "str_replace_editor",
        "terminal_open",
        "terminal_send",
        "terminal_signal",
        "terminal_close",
        "write",
        "edit",
        "bash",
        "job_kill",
        "create_goal",
        "update_goal",
        "working_directory",
        "NotebookEdit",
    ];
    for spec in tool_specs() {
        let expected = read_only_names.contains(&spec.name.as_str());
        assert_eq!(
            is_read_only(&spec.name),
            expected,
            "is_read_only mismatch for {} (write_names set {:?})",
            spec.name,
            write_names.contains(&spec.name.as_str())
        );
    }
    assert_eq!(
        describe_call("read", r#"{"file_path":"src/main.rs"}"#),
        "src/main.rs"
    );
    assert_eq!(
        describe_call("bash", r#"{"description":"List files","command":"ls -la"}"#),
        "List files"
    );
    assert_eq!(
        describe_call("bash", r#"{"command":"ls -la"}"#),
        "ls -la",
        "fallback to command when description absent"
    );
    assert_eq!(describe_call("skill", r#"{"name":"rust-dev"}"#), "rust-dev");
    assert_eq!(describe_call("glob", r#"{"pattern":"**/*.rs"}"#), "**/*.rs");
    assert_eq!(
        describe_call("read_skill_ref", r#"{"skill":"demo","file":"a.md"}"#),
        "demo"
    );
}
#[test]
fn b1_job_and_bash_schemas_and_jobs_prompt_section_match_dsh() {
    let bash = spec("bash");
    let bash_sc: serde_json::Value =
        serde_json::from_str(&bash.parameters_json).expect("bash schema");
    assert_eq!(
        bash_sc["properties"]["workdir"]["description"],
        "Working directory for this command. Defaults to the session workspace; a relative path is resolved against it."
    );
    assert_eq!(
        bash_sc["properties"]["timeoutMs"]["description"],
        "Timeout in milliseconds. The executor applies its configured default and cap; on expiry the command moves to the background as a job instead of being killed."
    );
    assert_eq!(
        bash_sc["properties"]["run_in_background"]["type"],
        "boolean"
    );

    let jo: serde_json::Value =
        serde_json::from_str(&spec("job_output").parameters_json).expect("jo schema");
    assert_eq!(spec("job_output").description, "Read a background job: output since the previous read for stream jobs, or the result of a finished final-output job.");
    assert_eq!(
        jo["properties"]["job_id"]["description"],
        "Job id returned by the tool that started the background work."
    );
    assert_eq!(jo["properties"]["wait"]["description"], "Block until the job finishes or the timeout expires; a timed-out wait leaves the job running. Defaults to false.");
    assert_eq!(
        jo["properties"]["timeout_ms"]["description"],
        "Max wait in milliseconds with wait: true. Defaults to and is capped by configuration."
    );
    assert_eq!(jo["required"], serde_json::json!(["job_id"]));

    assert_eq!(
        spec("job_list").description,
        "List your background jobs (running and finished) with their ids, kinds, and statuses."
    );

    let jk: serde_json::Value =
        serde_json::from_str(&spec("job_kill").parameters_json).expect("jk schema");
    assert_eq!(
        spec("job_kill").description,
        "Request cancellation of a running background job."
    );
    assert_eq!(
        jk["properties"]["reason"]["description"],
        "Optional short reason, recorded in the log and forwarded to the job."
    );
    assert_eq!(jk["required"], serde_json::json!(["job_id"]));

    assert!(DSH_TOOL_SECTIONS.contains(&"Track every background job id you start. You are notified in-session when a job finishes \u{2014} do not busy-poll or sleep on one; keep working on independent steps and do not duplicate a running job's work. Before giving a final answer, collect every still-relevant job with job_output (set wait: true only when you are genuinely blocked on it), and job_kill jobs that stopped mattering."));
}
