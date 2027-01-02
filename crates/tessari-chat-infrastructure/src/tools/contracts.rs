//! OpenAI tool schemas and prompt sections matching Harness `@deepseek-ai/dsh-*` contracts.

use serde_json::{json, Value};
use tessari_chat_core::engines::ToolSpec;

fn json_key(key: &str) -> String {
    serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string())
}

fn prop(value: Value) -> String {
    serde_json::to_string(&value).unwrap_or_else(|_| "null".to_string())
}

fn map_json(entries: &[(&str, String)]) -> String {
    let mut out = String::from("{");
    for (i, (key, value)) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_key(key));
        out.push(':');
        out.push_str(value);
    }
    out.push('}');
    out
}

pub(crate) fn schema(props: &[(&str, String)], required: &[&str]) -> String {
    if required.is_empty() {
        return format!("{{\"type\":\"object\",\"properties\":{}}}", map_json(props));
    }
    let required_json = serde_json::to_string(required).unwrap_or_else(|_| "[]".to_string());
    format!(
        "{{\"type\":\"object\",\"properties\":{},\"required\":{}}}",
        map_json(props),
        required_json
    )
}

fn spec(name: &str, description: &str, props: &[(&str, String)], required: &[&str]) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: description.to_string(),
        parameters_json: schema(props, required),
    }
}

/// Exact dsh `systemPrompt.section` texts (read/write/edit from dsh-tool-fs,
/// glob/grep from dsh-tool-fs-search, bash from dsh-tool-bash).
pub const DSH_TOOL_SECTIONS: &[&str] = &[
    "Use the read tool — not shell commands like cat, sed, head, or tail — to inspect text files. Use offset and limit to read a line range or continue a large file.",
    "Read an existing file before overwriting it with write (the default fs-observation-policy requires it) and prefer edit for targeted changes.",
    "Read a file before editing it (the default fs-observation-policy requires it), unless you just created or edited it in this session.",
    "Use the glob tool — not shell find — to discover files by path pattern.",
    "Use the grep tool — not shell grep or rg — to search file contents. Use read on a matched file when you need surrounding context.",
    "Check the [exit code: N] marker on every bash result; investigate failures before moving on.",
    "Track every background job id you start. You are notified in-session when a job finishes \u{2014} do not busy-poll or sleep on one; keep working on independent steps and do not duplicate a running job's work. Before giving a final answer, collect every still-relevant job with job_output (set wait: true only when you are genuinely blocked on it), and job_kill jobs that stopped mattering.",
    super::goal_tools::GOAL_TOOL_PROMPT_SECTION,
    super::web_types::WEB_SEARCH_PROMPT_SECTION,
    super::web_types::WEB_FETCH_PROMPT_SECTION,
    super::terminal_types::TERMINAL_PROMPT_SECTION,
    super::delegation_types::SUBAGENT_PROMPT_SECTION,
    super::delegation_types::WORKFLOW_PROMPT_SECTION,
];

/// Core dsh tool contracts offered to chat (W001B Slice B4 set).
pub fn core_tool_specs() -> Vec<ToolSpec> {
    let skill_file_props = [
        (
            "skill",
            prop(
                json!({"type": "string", "description": "Exact skill name from the available skills list"}),
            ),
        ),
        (
            "file",
            prop(
                json!({"type": "string", "description": "File relative to the skill folder, e.g. references/foo.md or SKILL.md (default SKILL.md when omitted)"}),
            ),
        ),
        (
            "start_line",
            prop(json!({"type": "integer", "description": "1-indexed first line (optional)"})),
        ),
        (
            "end_line",
            prop(
                json!({"type": "integer", "description": "1-indexed last line, inclusive (optional)"}),
            ),
        ),
    ];
    let todo_items = format!(
        "{{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{},\"required\":[\"content\",\"status\"]}}",
        map_json(&[
            ("content", prop(json!({"type": "string", "description": "What the task is — a short imperative line."}))),
            ("status", prop(json!({"type": "string", "enum": ["pending", "in_progress", "completed"], "description": "pending (not started) | in_progress (now) | completed (done)."}))),
        ])
    );
    let mut specs = vec![
        spec(
            "read",
            "Read a UTF-8 text file and return line-numbered content.",
            &[
                ("file_path", prop(json!({"type": "string", "description": "Path to read, resolved by the filesystem backend."}))),
                ("offset", prop(json!({"type": "number", "description": "1-based first line to return. Defaults to 1."}))),
                ("limit", prop(json!({"type": "number", "description": "Maximum number of lines to return. Defaults to 2000."}))),
            ],
            &["file_path"],
        ),
        spec(
            "write",
            "Create or fully replace a UTF-8 text file.",
            &[
                ("file_path", prop(json!({"type": "string", "description": "Path to write, resolved by the filesystem backend. Provide `file_path` before `content` in the arguments."}))),
                ("content", prop(json!({"type": "string", "description": "Full UTF-8 text content to write."}))),
            ],
            &["file_path", "content"],
        ),
        spec(
            "edit",
            "Edit an existing UTF-8 text file by replacing literal text.",
            &[
                ("file_path", prop(json!({"type": "string", "description": "Path to edit, resolved by the filesystem backend. Provide `file_path` before `old_string` and `new_string` in the arguments."}))),
                ("old_string", prop(json!({"type": "string", "description": "Literal text to replace."}))),
                ("new_string", prop(json!({"type": "string", "description": "Literal replacement text. Use an empty string to delete the match."}))),
                ("replace_all", prop(json!({"type": "boolean", "description": "Replace all matches. Defaults to false; when false, old_string must appear exactly once."}))),
            ],
            &["file_path", "old_string", "new_string"],
        ),
        spec(
            "glob",
            "Find files, not directories, whose paths match a glob pattern, including hidden and ignored files. Returns up to 100 paths in modification-time order; a larger result keeps the first paths and reports where the complete list was saved.",
            &[
                ("pattern", prop(json!({"type": "string", "description": "Glob pattern to match file paths against (e.g. \"**/*.ts\", \"src/**/*.test.js\"). A pattern with no \"/\" matches the basename at any depth, so \"*\" and \"*.ts\" both search the whole tree; include a separator to anchor the depth."}))),
                ("path", prop(json!({"type": "string", "description": "Directory to search in. Defaults to the session workspace; a relative path resolves against it."}))),
            ],
            &["pattern"],
        ),
        spec(
            "grep",
            "Search file contents with a ripgrep regular expression. Returns matching lines with line numbers, grouped by file. Returns up to 250 matches; a larger result reports where the complete match list was saved.",
            &[
                ("pattern", prop(json!({"type": "string", "description": "Regular expression to search for (ripgrep syntax)."}))),
                ("path", prop(json!({"type": "string", "description": "File or directory to search. Defaults to the session workspace; a relative path resolves against it."}))),
                ("include", prop(json!({"type": "string", "description": "One glob filter for which files to search (e.g. \"*.ts\", \"*.{js,jsx}\"). Not a list; negation is not supported."}))),
            ],
            &["pattern"],
        ),
        spec(
            "bash",
            "Execute a bash command (`bash -c`) and return its stdout/stderr. Each call runs in a fresh shell; pass `workdir` instead of using `cd`. Managed `$DSH_*` variables expose current harness environment facts. Long output is truncated to its tail; the full output is saved to a file whose path is reported when available. Provide `description` before `command` in the arguments. Before any delete or move, verify that the resolved absolute target path is the intended one; never run it against a computed path you have not checked. An unset variable expands to an empty string, so guard variables in such paths with `${VAR:?}`. Commands may run under a file sandbox; a blocked file operation is reported as `[sandbox: file access denied under <mode> mode]`, a policy denial: do not retry another way.",
            &[
                ("description", prop(json!({"type": "string", "description": "Clear, concise description of what this command does in active voice, 5-10 words (shown in the UI). Examples: \"ls\" → \"List files in current directory\"; \"git status\" → \"Show working tree status\"; \"npm install\" → \"Install package dependencies\"."}))),
                ("command", prop(json!({"type": "string", "description": "The bash command to execute."}))),
                ("timeoutMs", prop(json!({"type": "number", "description": "Timeout in milliseconds. The executor applies its configured default and cap; on expiry the command moves to the background as a job instead of being killed."}))),
                ("workdir", prop(json!({"type": "string", "description": "Working directory for this command. Defaults to the session workspace; a relative path is resolved against it."}))),
                ("run_in_background", prop(json!({"type": "boolean", "description": "Run in the background and return a job id immediately (collect with job_output, stop with job_kill). No timeout applies."}))),
                ("timeoutAction", prop(json!({"type": "string", "enum": ["background", "kill"], "description": "What to do when a foreground command exceeds timeoutMs: background (default) moves it to a background job and returns its job id (do not start another copy); kill terminates and reaps the process group (SIGTERM then SIGKILL after grace) and returns timeout output."})))
            ],
            &["description", "command"],
        ),
        spec(
            "skill",
            "Load the full instructions for a skill. Call it before acting on a task that names or clearly matches a skill in the session skill catalog.",
            &[("name", prop(json!({"type": "string", "description": "The exact skill name from the available skills list."})))],
            &["name"],
        ),
        spec(
            "todo_write",
            "Record and update a task list to plan multi-step work and show progress; skip it for trivial single-step tasks. Add one todo per concrete step before you start. While work remains, keep the todos being worked on `in_progress`, several only when work runs in parallel. Mark each todo `completed` as soon as it is done.",
            &[("todos", format!("{{\"type\":\"array\",\"description\":\"The COMPLETE task list, replacing any previous list.\",\"items\":{}}}", todo_items))],
            &["todos"],
        ),
        spec(
            "read_skill_ref",
            "Reads a reference or markdown file of a skill (`references/...`, `SKILL.md`), whole or a line range, when full reference details are needed beyond `skill`.",
            &skill_file_props,
            &["skill"],
        ),
    ];
    specs.extend(super::job_ops::job_tool_specs());
    specs.extend(super::goal_tools::goal_tool_specs());
    specs.extend(super::present_wd_ops::present_tool_specs());
    specs.push(super::present_wd_ops::working_directory_tool_spec());
    specs.push(super::read_image_op::read_image_tool_spec());
    specs.push(super::web_fetch_op::web_fetch_tool_spec());
    specs.push(super::web_search_op::web_search_tool_spec());
    specs.push(super::ask_user::ask_user_question_tool_spec());
    specs.push(super::editor_op::str_replace_editor_tool_spec());
    specs.extend(super::terminal_schemas::terminal_tool_specs());
    specs.push(super::ws_deps_op::load_workspace_dependencies_tool_spec());
    specs.extend(super::delegation_schemas::delegation_tool_specs());
    specs.push(super::table_op::draw_table_tool_spec());
    specs.push(super::notebook_edit_op::notebook_edit_tool_spec());
    specs.push(super::report_findings_op::report_findings_tool_spec());
    specs.push(super::uipanel::sidebar_control_tool_spec());
    specs.push(super::uipanel::open_file_in_panel_tool_spec());
    specs.push(super::uipanel::browser_control_tool_spec());
    specs
}

pub fn is_read_only(name: &str) -> bool {
    matches!(
        name,
        "glob"
            | "grep"
            | "read"
            | "skill"
            | "todo_write"
            | "read_skill_ref"
            | "job_output"
            | "job_list"
            | "get_goal"
            | "present"
            | "read_image"
            | "ask_user_question"
            | "terminal_read"
            | "terminal_list"
            | "load_workspace_dependencies"
            | "list_agents"
            | "list_subagent_models"
            | "subagent"
            | "subagent_fork"
            | "send_message"
            | "interrupt_agent"
            | "workflow"
            | "draw_table"
            | "ReportFindings"
    )
}
