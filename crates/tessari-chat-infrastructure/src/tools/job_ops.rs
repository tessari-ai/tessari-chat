//! dsh `bash` (`run_in_background`/promote) and `job_output`/`job_list`/`job_kill` tool execution.

use std::path::PathBuf;

use serde_json::Value;
use tessari_chat_core::engines::ToolSpec;

use super::bash_proc::LIMIT_REFUSAL;
use super::bash_proc::{run_direct, spawn_job};
use super::job_render::{format_ms_label, render_job_output, status_line, NO_BACKGROUND_JOBS};
use super::jobs::{shared_jobs, JobRegistry, DEFAULT_WAIT_MS, MAX_WAIT_MS};

pub(crate) const BASH_SCHEMA_PROPS: &[(&str, &str)] = &[
    ("description", "string"),
    ("command", "string"),
    ("timeoutMs", "number"),
    ("workdir", "string"),
    ("run_in_background", "boolean"),
    ("timeoutAction", "string"),
];
const BASH_REQUIRED: &[&str] = &["description", "command"];

const JOB_OUTPUT_PROPS: &[(&str, &str)] = &[
    ("job_id", "string"),
    ("wait", "boolean"),
    ("timeout_ms", "number"),
];
const JOB_KILL_PROPS: &[(&str, &str)] = &[("job_id", "string"), ("reason", "string")];

fn described_spec(
    name: &str,
    description: &str,
    props: &[(&str, String)],
    required: &[&str],
) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: description.to_string(),
        parameters_json: super::contracts::schema(props, required),
    }
}

fn prop_with_desc(ty: &str, description: &str) -> String {
    serde_json::to_string(&serde_json::json!({"type": ty, "description": description}))
        .unwrap_or_else(|_| "{}".to_string())
}

pub fn job_tool_specs() -> Vec<ToolSpec> {
    let jid = prop_with_desc(
        "string",
        "Job id returned by the tool that started the background work.",
    );
    let out_props = [
        ("job_id", jid.clone()),
        (
            "wait",
            prop_with_desc(
                "boolean",
                "Block until the job finishes or the timeout expires; a timed-out wait leaves the job running. Defaults to false.",
            ),
        ),
        (
            "timeout_ms",
            prop_with_desc(
                "number",
                "Max wait in milliseconds with wait: true. Defaults to and is capped by configuration.",
            ),
        ),
    ];
    let kill_props = [
        ("job_id", jid),
        (
            "reason",
            prop_with_desc(
                "string",
                "Optional short reason, recorded in the log and forwarded to the job.",
            ),
        ),
    ];
    vec![
        described_spec(
            "job_output",
            "Read a background job: output since the previous read for stream jobs, or the result of a finished final-output job.",
            &out_props,
            &["job_id"],
        ),
        described_spec(
            "job_list",
            "List your background jobs (running and finished) with their ids, kinds, and statuses.",
            &[],
            &[],
        ),
        described_spec(
            "job_kill",
            "Request cancellation of a running background job.",
            &kill_props,
            &["job_id"],
        ),
    ]
}

/// Mirrors `defineTool` `validateJsonSchemaValue` for our flat typed parameter schemas.
pub fn validate_args(
    args: &Value,
    props: &[(&str, &str)],
    required: &[&str],
) -> Result<(), String> {
    let Some(obj) = args.as_object() else {
        return Err("invalid arguments: \"arguments\" must be an object".to_string());
    };
    let mut violations: Vec<String> = Vec::new();
    for key in required {
        if !obj.contains_key(*key) {
            violations.push(format!("missing required property \"{key}\""));
        }
    }
    for (key, ty) in props {
        let Some(v) = obj.get(*key) else { continue };
        let ok = match *ty {
            "string" => v.is_string(),
            "number" => v.is_number() && v.as_f64().map(f64::is_finite).unwrap_or(false),
            "boolean" => v.is_boolean(),
            _ => true,
        };
        if !ok {
            violations.push(format!("\"{key}\" must be a {ty}"));
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(format!("invalid arguments: {}", violations.join("; ")))
    }
}

fn run_bash_domain_checks(args: &Value) -> Result<(), String> {
    let command = args.get("command").and_then(Value::as_str).unwrap_or("");
    let description = args
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    if command.trim().is_empty() {
        return Err("invalid command: expected a non-empty string".to_string());
    }
    if description.trim().is_empty() {
        return Err("invalid description: expected a non-empty string".to_string());
    }
    if let Some(tv) = args.get("timeoutMs") {
        let ms = tv.as_f64();
        if !matches!(ms, Some(v) if v.is_finite() && v > 0.0) {
            return Err(format!(
                "invalid timeoutMs: expected a positive number, got {tv}"
            ));
        }
    }
    super::bashtimeout::timeout_action_from_args(args)?;
    Ok(())
}

pub fn execute_bash_tool(
    args: &Value,
    roots: &[PathBuf],
    owner: Option<&str>,
    registry: &std::sync::Arc<JobRegistry>,
    cancel: Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<String, String> {
    validate_args(args, BASH_SCHEMA_PROPS, BASH_REQUIRED)?;
    if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst)) {
        return Err("tool call aborted before dispatch".to_string());
    }
    run_bash_domain_checks(args)?;

    let base = roots
        .first()
        .ok_or_else(|| "no working directory".to_string())?;
    let command = args.get("command").and_then(Value::as_str).unwrap_or("");
    let workdir = match args.get("workdir").and_then(Value::as_str) {
        None => base.clone(),
        Some(w) if w.trim().is_empty() => base.clone(),
        Some(w) => super::sandbox::resolve_write_inside(roots, w)?,
    };
    if !workdir.is_dir() {
        return Err(format!("workdir is not a directory: {}", workdir.display()));
    }
    let raw_ms = args
        .get("timeoutMs")
        .and_then(Value::as_f64)
        .unwrap_or(120_000.0);
    let ms = raw_ms.min(600_000.0);
    let label = format_ms_label(ms);

    let is_bg = args
        .get("run_in_background")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if is_bg {
        let id = spawn_job(command, &workdir, owner.map(str::to_string), registry)?;
        return Ok(format!("started background job {id}"));
    }

    if super::bashtimeout::timeout_action_from_args(args)?
        == super::bashtimeout::TimeoutAction::Kill
    {
        return run_direct(command, &workdir, ms, &label, cancel.map(|c| c.as_ref()));
    }

    match spawn_job(command, &workdir, owner.map(str::to_string), registry) {
        Ok(job_id) => {
            let finished = registry.wait_interruptible(
                &job_id,
                owner,
                ms,
                &label,
                cancel.map(|c| c.as_ref()),
            )?;
            if !finished {
                let _ = registry.kill(&job_id, owner, Some("cancelled by user".to_string()));
                return Err("tool call aborted before dispatch".to_string());
            }
            if !registry.is_terminal_now(&job_id) {
                let (delta, _, _) = registry.read(&job_id, owner)?;
                return Ok(super::job_render::render_promoted(&delta, &label, &job_id));
            }
            let text = registry
                .take_final_text(&job_id, owner)?
                .unwrap_or_else(|| "(no output)".to_string());
            Ok(text)
        }
        Err(e) if e == LIMIT_REFUSAL => {
            run_direct(command, &workdir, ms, &label, cancel.map(|c| c.as_ref()))
        }
        Err(e) => Err(e),
    }
}

fn job_id_arg(args: &Value) -> Result<String, String> {
    let id = args.get("job_id").and_then(Value::as_str).unwrap_or("");
    super::jobs::JobRegistry::validate_job_id(id)?;
    Ok(id.to_string())
}

pub fn execute_job_tool(
    name: &str,
    args: &Value,
    owner: Option<&str>,
    registry: &JobRegistry,
    cancel: Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<String, String> {
    match name {
        "job_output" => {
            validate_args(args, JOB_OUTPUT_PROPS, &["job_id"])?;
            let id = job_id_arg(args)?;
            let wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);
            if wait {
                let (ms, label) = match args.get("timeout_ms") {
                    None => (DEFAULT_WAIT_MS, format_ms_label(DEFAULT_WAIT_MS)),
                    Some(v) => (
                        v.as_f64().unwrap_or(f64::NAN).min(MAX_WAIT_MS),
                        v.to_string(),
                    ),
                };
                let finished = registry.wait_interruptible(
                    &id,
                    owner,
                    ms,
                    &label,
                    cancel.map(|c| c.as_ref()),
                )?;
                if !finished {
                    return Err("tool call aborted before dispatch".to_string());
                }
            }
            let (delta, status, detail) = registry.read(&id, owner)?;
            Ok(render_job_output(
                &delta,
                status.as_str(),
                detail.as_deref(),
            ))
        }
        "job_list" => {
            validate_args(args, &[], &[])?;
            let jobs = registry.list(owner);
            if jobs.is_empty() {
                return Ok(NO_BACKGROUND_JOBS.to_string());
            }
            let lines: Vec<String> = jobs
                .into_iter()
                .map(|(id, kind, st, label)| format!("{id} [{kind}] {st} \u{2014} {label}"))
                .collect();
            Ok(lines.join("\n"))
        }
        "job_kill" => {
            validate_args(args, JOB_KILL_PROPS, &["job_id"])?;
            let id = job_id_arg(args)?;
            let reason = args
                .get("reason")
                .and_then(Value::as_str)
                .map(str::to_string);
            let (already, st, detail) = registry.kill(&id, owner, reason)?;
            if already {
                Ok(format!(
                    "job {id} had already finished {}",
                    status_line(&st, detail.as_deref())
                ))
            } else {
                Ok(format!("requested cancellation of job {id}"))
            }
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

pub fn default_job_registry() -> std::sync::Arc<JobRegistry> {
    shared_jobs()
}
