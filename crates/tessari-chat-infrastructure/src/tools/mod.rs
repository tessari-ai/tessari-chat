//! Chat tools: faithful Rust analog of `@deepseek-ai/dsh-*` tool contracts scoped
//! to the chat's working directory (plus read-only skill folders as `extra_roots`).
//! Write/edit/bash stay confined to the primary working directory.

mod bash_op;
mod bash_proc;
mod bashtimeout;
mod contracts;
mod editmiss;
mod fs_ops;
mod goal_ops;
mod goal_tools;
mod goal_types;
mod job_ops;
mod job_render;
mod job_ring;
mod jobs;
mod rg_runner;
mod sandbox;
pub(crate) mod schema_json;
mod search_ops;
mod skill_ops;
mod xml_call;

mod args_validate;
mod ask_user;
mod delegation_schemas;
mod delegation_types;
mod editor_op;
pub(crate) mod pty_driver;
mod terminal_buf;
mod terminal_ops;
mod terminal_schemas;
mod terminal_session;
mod terminal_types;
mod ws_deps_op;
pub use ask_user::{
    ask_user_question_tool_spec, format_ask_user_answers, parse_ask_user_questions, AskAnswer,
    AskOption, AskQuestion, ASK_USER_ABORTED_MESSAGE,
};
#[cfg(test)]
mod b2_goal_tests;
#[cfg(test)]
mod b2_tests;
#[cfg(test)]
mod b2_wiring_tests;
#[cfg(test)]
mod b3_web_http_tests;
#[cfg(test)]
mod b3_web_parse_tests;
#[cfg(test)]
mod b3_web_tests;
#[cfg(test)]
mod b4_ask_user_tests;
#[cfg(test)]
mod b5_editor_tests;
#[cfg(test)]
mod b5_schema_tests;
#[cfg(test)]
mod b5_terminal_render_tests;
#[cfg(test)]
mod b5_terminal_tests;
#[cfg(test)]
mod b5_ws_deps_tests;
#[cfg(test)]
mod b6_pure_tests;
#[cfg(test)]
mod dsh_action_tests;
#[cfg(test)]
mod dsh_fs_tests;
#[cfg(test)]
mod dsh_schema_tests;
#[cfg(test)]
mod h2_cancel_gate_tests;
#[cfg(test)]
mod job_kill_sync_tests;
#[cfg(test)]
mod jobs_b1_tests;
mod notebook_edit_op;
#[cfg(test)]
mod notebook_edit_tests;
mod present_wd_ops;
#[cfg(test)]
mod pty_session_close_tests;
mod read_image_op;
mod report_findings_op;
#[cfg(test)]
mod report_findings_tests;
#[cfg(test)]
mod skill_search_tests;
mod table_op;
#[cfg(test)]
mod table_op_tests;
#[cfg(test)]
mod tests;
pub mod uipanel;
mod web_bing_parse;
mod web_bridge;
mod web_fetch_op;
mod web_format;
mod web_html_scan;
mod web_markdown;
mod web_parse;
mod web_search_op;
mod web_types;

use std::path::PathBuf;

use serde_json::Value;
use tessari_chat_core::engines::ToolSpec;

pub use args_validate::validate_tool_args;
pub use delegation_types::{
    check_subagent_model_fields, check_workflow_meta_statement, delegation_no_agent_fallback,
    is_delegation_tool, list_subagent_models_text, render_list_agents, render_subagent_settlement,
    render_workflow_background, render_workflow_result, validate_delegation_args,
    validate_workflow_meta, workflow_stop_reason_error, AgentListRow, EffortInfo, SubModelInfo,
    SubProviderInfo, SUBAGENT_PROMPT_SECTION, WORKFLOW_MAX_RESULT_CHARS, WORKFLOW_PROMPT_SECTION,
};
pub use skill_ops::{discover_skill_entries, execute_skill_tool_searching, SkillEntry};
pub use xml_call::extract_tool_calls;

pub use contracts::DSH_TOOL_SECTIONS;
pub use goal_ops::{shared_goal_store, start_next_goal_round, GoalAuthority, GoalStore};
pub use read_image_op::{lookup_image_data_url, ImageRouteInfo};

/// Session-scoped context for executing a chat tool with goal/image/cwd state.
pub struct ToolSessionContext<'a> {
    pub owner: Option<&'a str>,
    pub image_route: Option<ImageRouteInfo>,
    pub goal_authority: GoalAuthority,
    pub goal_store: &'a GoalStore,
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub ui_panel_port: Option<uipanel::SharedUiPanelPort>,
    pub ui_owner_chat_id: Option<&'a str>,
}

/// Result of a session-scoped tool call plus optional side-channel effects.
#[derive(Debug)]
pub struct ToolSessionOutcome {
    pub result: Result<String, String>,
    pub new_working_dir: Option<String>,
    pub deferred_notice: Option<String>,
}

impl ToolSessionOutcome {
    fn plain(result: Result<String, String>) -> Self {
        Self {
            result,
            new_working_dir: None,
            deferred_notice: None,
        }
    }
}

/// Every dsh-compatible tool offered to the model (28 dsh tools + `read_skill_ref` after B5).
pub use contracts::is_read_only;
pub use uipanel::{sidebar_control_tool_spec, validate_sidebar_control_args, SidebarControlAction};

pub fn tool_specs() -> Vec<ToolSpec> {
    contracts::core_tool_specs()
}

/// Executes one workspace tool call inside `working_dir` (or current dir).
pub fn execute_tool(
    name: &str,
    arguments_json: &str,
    working_dir: Option<&str>,
) -> Result<String, String> {
    execute_tool_with_owner(name, arguments_json, working_dir, &[], working_dir)
}

/// Like `execute_tool`, with `extra_roots` readable for read-only file/search tools;
/// `write`, `edit` and `bash` `workdir` never write outside `working_dir`.
pub fn execute_tool_with_roots(
    name: &str,
    arguments_json: &str,
    working_dir: Option<&str>,
    extra_roots: &[PathBuf],
) -> Result<String, String> {
    execute_tool_with_owner(name, arguments_json, working_dir, extra_roots, working_dir)
}

/// Like `execute_tool_with_roots`, scoping background jobs to `owner` (chat session id).
pub fn execute_tool_with_owner(
    name: &str,
    arguments_json: &str,
    working_dir: Option<&str>,
    extra_roots: &[PathBuf],
    owner: Option<&str>,
) -> Result<String, String> {
    execute_tool_session(
        name,
        arguments_json,
        working_dir,
        extra_roots,
        &ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner,
            image_route: None,
            goal_authority: GoalAuthority::DirectHuman,
            goal_store: shared_goal_store(),
            cancel: None,
        },
    )
    .result
}

/// Executes a tool call carrying session goal authority, image route and cwd change output.
pub fn execute_tool_session(
    name: &str,
    arguments_json: &str,
    working_dir: Option<&str>,
    extra_roots: &[PathBuf],
    ctx: &ToolSessionContext<'_>,
) -> ToolSessionOutcome {
    let raw_args = if arguments_json.trim().is_empty() {
        "{}"
    } else {
        arguments_json
    };
    let args: Value = match serde_json::from_str(raw_args) {
        Ok(v) => v,
        Err(error) => return ToolSessionOutcome::plain(Err(format!("bad arguments: {error}"))),
    };
    let roots = match resolve_roots(working_dir, extra_roots) {
        Ok(r) => r,
        Err(e) => return ToolSessionOutcome::plain(Err(e)),
    };
    match name {
        "get_goal" | "create_goal" | "update_goal" => {
            let key = ctx.owner.or(working_dir).unwrap_or("");
            match goal_ops::execute_goal_tool(
                name,
                &args,
                key,
                ctx.goal_authority.clone(),
                ctx.goal_store,
            ) {
                Ok(out) => ToolSessionOutcome {
                    result: Ok(out.text),
                    new_working_dir: None,
                    deferred_notice: out.deferred_notice,
                },
                Err(e) => ToolSessionOutcome::plain(Err(e)),
            }
        }
        "working_directory" => {
            match present_wd_ops::execute_working_directory_tool(&args, &roots) {
                Ok(dir) => {
                    let has_cd = args.get("cd").is_some_and(|v| !v.is_null());
                    ToolSessionOutcome {
                        result: Ok(dir.clone()),
                        new_working_dir: if has_cd { Some(dir) } else { None },
                        deferred_notice: None,
                    }
                }
                Err(e) => ToolSessionOutcome::plain(Err(e)),
            }
        }
        "present" => ToolSessionOutcome::plain(present_wd_ops::execute_present_tool(&args, &roots)),
        "sidebar_control" | "open_file_in_panel" | "browser_control" => {
            ToolSessionOutcome::plain(uipanel::execute_ui_panel_tool(
                name,
                &args,
                &roots,
                ctx.ui_panel_port.as_ref(),
                ctx.ui_owner_chat_id.or(ctx.owner).unwrap_or(""),
            ))
        }
        "draw_table" => ToolSessionOutcome::plain(table_op::execute_draw_table_tool(&args)),
        n @ ("NotebookEdit" | "ReportFindings") => notebook_edit_op::exec_ext(n, &args, &roots),
        "web_fetch" => ToolSessionOutcome::plain(web_fetch_op::execute_web_fetch_tool(&args)),
        "web_search" => ToolSessionOutcome::plain(web_search_op::execute_web_search_tool(&args)),
        "read_image" => ToolSessionOutcome::plain(read_image_op::execute_read_image_tool(
            &args,
            &roots,
            ctx.image_route.as_ref(),
        )),
        "read" => ToolSessionOutcome::plain(
            file_path_arg(&args)
                .and_then(|raw| resolve_inside(&roots, raw))
                .and_then(|p| fs_ops::read(&p, &args)),
        ),
        "write" => ToolSessionOutcome::plain(file_path_arg(&args).and_then(|raw| {
            let p = resolve_write_inside(&roots, raw)?;
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| "content must be a string".to_string())?;
            fs_ops::write(&p, content)
        })),
        "edit" => ToolSessionOutcome::plain((|| -> Result<String, String> {
            let raw_path = file_path_arg(&args)?;
            let old_string = args
                .get("old_string")
                .and_then(Value::as_str)
                .ok_or_else(|| "old_string must be a non-empty string".to_string())?;
            if old_string.is_empty() {
                return Err("old_string must be a non-empty string".to_string());
            }
            let new_string = args
                .get("new_string")
                .and_then(Value::as_str)
                .ok_or_else(|| "new_string must be a string".to_string())?;
            if old_string == new_string {
                return Err("old_string and new_string must differ".to_string());
            }
            let replace_all = args
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let p = resolve_write_inside(&roots, raw_path)?;
            fs_ops::edit(&p, old_string, new_string, replace_all)
        })()),
        "glob" => ToolSessionOutcome::plain(search_ops::glob(&args, &roots)),
        "grep" => ToolSessionOutcome::plain(search_ops::grep(&args, &roots)),
        "bash" | "shell" => ToolSessionOutcome::plain(job_ops::execute_bash_tool(
            &args,
            &roots,
            ctx.owner,
            &job_ops::default_job_registry(),
            ctx.cancel.as_ref(),
        )),
        "job_output" | "job_list" | "job_kill" => {
            ToolSessionOutcome::plain(job_ops::execute_job_tool(
                name,
                &args,
                ctx.owner,
                &job_ops::default_job_registry(),
                ctx.cancel.as_ref(),
            ))
        }
        "todo_write" => ToolSessionOutcome::plain(skill_ops::execute_todo_write(arguments_json)),
        "subagent"
        | "subagent_fork"
        | "list_agents"
        | "send_message"
        | "interrupt_agent"
        | "list_subagent_models"
        | "workflow" => ToolSessionOutcome::plain(delegation_no_agent_fallback(name, &args)),
        "str_replace_editor" => {
            ToolSessionOutcome::plain(editor_op::execute_str_replace_editor_tool(&args, &roots))
        }
        "terminal_open" | "terminal_send" | "terminal_read" | "terminal_signal"
        | "terminal_close" | "terminal_list" => {
            ToolSessionOutcome::plain(terminal_ops::execute_terminal_with_shared_jobs(
                name,
                &args,
                working_dir,
                &roots,
                ctx.owner,
                ctx.cancel.clone(),
            ))
        }
        "load_workspace_dependencies" => {
            ToolSessionOutcome::plain(ws_deps_op::execute_load_workspace_dependencies_tool(&args))
        }
        "ask_user_question" => {
            ToolSessionOutcome::plain(ask_user::execute_ask_user_without_bridge(arguments_json))
        }
        "skill" | "read_skill_ref" => ToolSessionOutcome::plain(Err(format!(
            "{name} requires skill registry context (execute_skill_tool)"
        ))),
        other => ToolSessionOutcome::plain(Err(format!("unknown tool: {other}"))),
    }
}

fn file_path_arg(args: &Value) -> Result<&str, String> {
    let raw = args
        .get("file_path")
        .and_then(Value::as_str)
        .ok_or_else(|| "file_path must be a non-empty string".to_string())?;
    if raw.trim().is_empty() {
        return Err("file_path must be a non-empty string".to_string());
    }
    Ok(raw)
}

pub(crate) use sandbox::{resolve_inside, resolve_roots, resolve_write_inside};

/// Read-only tools never modify files or run commands (approval-free and ReadOnly-mode safe).
/// Prunes oversized tool results for model history (Strata 8192/4096/1024 budgets).
pub fn prune_tool_output(output: &str) -> String {
    prune_chars(output, 8192, 4096, 1024)
}

/// Tool-aware pruning: loaded skill instructions must reach the model whole (they
/// are the instructions themselves, pruned later only by context compaction), so
/// skill results use a 96,000-char ceiling; ordinary tool output keeps 8192.
pub fn prune_tool_output_for(name: &str, output: &str) -> String {
    if is_skill_tool(name) {
        prune_chars(output, 96_000, 64_000, 24_000)
    } else {
        prune_tool_output(output)
    }
}

fn prune_chars(output: &str, threshold: usize, head: usize, tail: usize) -> String {
    let total_chars = output.chars().count();
    if total_chars <= threshold {
        return output.to_string();
    }
    let omitted = total_chars.saturating_sub(head.saturating_add(tail));
    let head_str: String = output.chars().take(head).collect();
    let tail_str: String = output.chars().skip(head.saturating_add(omitted)).collect();
    format!(
        "{head_str}\n\n[... {omitted} chars omitted from middle of tool result ...]\n\n{tail_str}"
    )
}

/// A one-line human summary of what a call touched (target path, command description, pattern, skill name).
pub fn describe_call(name: &str, arguments_json: &str) -> String {
    let Ok(args) = serde_json::from_str::<Value>(arguments_json) else {
        return String::new();
    };
    let get_str = |key: &str| args.get(key).and_then(Value::as_str);
    match name {
        "sidebar_control" => {
            let act = get_str("action").unwrap_or("action");
            return format!("sidebar {act}").chars().take(120).collect();
        }
        "open_file_in_panel" => {
            let p = get_str("path").unwrap_or("open");
            return p.chars().take(120).collect();
        }
        "browser_control" => {
            let act = get_str("action").unwrap_or("action");
            let full = match get_str("url") {
                Some(u) => format!("browser {act} {u}"),
                None => format!("browser {act}"),
            };
            return full.chars().take(120).collect();
        }
        _ => {}
    }
    let target = match name {
        "bash" | "shell" => get_str("description").or_else(|| get_str("command")),
        "read" | "write" | "edit" | "read_image" => get_str("file_path"),
        "glob" | "grep" => get_str("pattern").or_else(|| get_str("path")),
        "working_directory" => get_str("cd"),
        "str_replace_editor" => get_str("path"),
        "subagent" | "subagent_fork" => get_str("description"),
        "send_message" | "interrupt_agent" => get_str("agent_id"),
        "list_subagent_models" => get_str("provider"),
        "terminal_open" => get_str("name").or_else(|| get_str("type")),
        "terminal_send" | "terminal_read" | "terminal_signal" | "terminal_close" => {
            get_str("sessionId")
        }
        "create_goal" => get_str("objective"),
        "web_fetch" => get_str("url"),
        "web_search" => args
            .get("queries")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_str),
        "ask_user_question" => args
            .get("questions")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|q| q.get("question"))
            .and_then(Value::as_str),
        "skill" => get_str("name"),
        "read_skill_ref" => get_str("skill"),
        "NotebookEdit" | "ReportFindings" => notebook_edit_op::ext_target(name, &args),
        "draw_table" => get_str("title").or_else(|| {
            args.get("columns")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_str)
        }),
        "job_output" | "job_kill" => get_str("job_id"),
        _ => None,
    };
    target
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(|text| {
            let flat: String = text.chars().filter(|c| *c != '\n').collect();
            flat.chars().take(64).collect()
        })
        .unwrap_or_default()
}

/// True for skill-registry tools (`skill`, `read_skill_ref`), dispatched with `SkillEntry` list.
pub fn is_skill_tool(name: &str) -> bool {
    matches!(name, "skill" | "read_skill_ref")
}

/// Executes `todo_write` returning dsh summary text (used by the agent loop branch).
pub fn execute_todo_write_or_summary(arguments_json: &str) -> Result<String, String> {
    skill_ops::execute_todo_write(arguments_json)
}

/// Executes a skill-registry tool (`skill` or `read_skill_ref`).
pub fn execute_skill_tool(
    name: &str,
    arguments_json: &str,
    skills: &[SkillEntry],
) -> Result<String, String> {
    skill_ops::execute_skill_tool(name, arguments_json, skills)
}

/// Closes and removes persistent terminal sessions belonging to one owner (child subagent cleanup).
pub fn close_terminal_sessions_for_owner(owner: Option<&str>) {
    terminal_ops::default_terminal_registry().close_owner(owner);
}

/// Shared background job registry for workflow jobs (`pty-send` and `workflow` share the registry).
pub fn shutdown_all_terminals_and_jobs() -> usize {
    terminal_ops::default_terminal_registry().close_all();
    shared_jobs_arc().kill_all_running_for_shutdown()
}

pub fn shared_jobs_arc() -> std::sync::Arc<jobs::JobRegistry> {
    jobs::shared_jobs()
}

pub use self::jobs::argv as job_argv;
pub use self::jobs::{JobRecord, JobRegistry, JobStatus};

static WORKFLOW_BG_HANDLES: std::sync::OnceLock<
    std::sync::Mutex<Vec<tokio::task::JoinHandle<()>>>,
> = std::sync::OnceLock::new();

/// Tracks background workflow task handles so spawned tasks are owned, not fire-and-forgotten.
pub fn track_bg_task(handle: tokio::task::JoinHandle<()>) {
    let slots = WORKFLOW_BG_HANDLES.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    if let Ok(mut g) = slots.lock() {
        g.retain(|h| !h.is_finished());
        g.push(handle);
    }
}
