//! Pure B6 delegation and workflow domain contracts matching installed dsh sources.

use serde_json::Value;

use super::args_validate::validate_tool_args;
use super::delegation_schemas::delegation_schema_and_order;

pub const SUBAGENT_PROMPT_SECTION: &str = "Start independent delegations with `subagent` or `subagent_fork` together in one assistant message and continue useful work while they run. When only waiting for their results remains, end your turn instead of sleeping or polling; the next result starts a new turn.";
pub const WORKFLOW_PROMPT_SECTION: &str = "Use the workflow tool ONLY when the user explicitly asks for a workflow or for large multi-agent orchestration: you write a JavaScript script (the tool description documents the exact format) that fans work out across many subagents with phases and structured results. For one or two delegations, prefer plain subagent calls.";
pub const WORKFLOW_MAX_RESULT_CHARS: usize = 50_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentListRow {
    pub id: String,
    pub label: String,
    pub running: bool,
    pub parent: Option<String>,
    pub depth: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortInfo {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubModelInfo {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub efforts: Vec<EffortInfo>,
    pub default_effort: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubProviderInfo {
    pub id: String,
    pub name: String,
    pub models: Vec<SubModelInfo>,
}

pub fn is_delegation_tool(name: &str) -> bool {
    matches!(
        name,
        "subagent"
            | "subagent_fork"
            | "list_agents"
            | "send_message"
            | "interrupt_agent"
            | "list_subagent_models"
            | "workflow"
    )
}

pub fn render_list_agents(scope: &str, rows: &[AgentListRow]) -> String {
    if rows.is_empty() {
        return "(no subagents)".to_string();
    }
    let lines: Vec<String> = rows
        .iter()
        .map(|entry| {
            let status = if entry.running { "running" } else { "inactive" };
            let at = if scope == "descendants" {
                let parent = entry.parent.as_deref().unwrap_or("undefined");
                let depth = entry
                    .depth
                    .map(|d| d.to_string())
                    .unwrap_or_else(|| "undefined".to_string());
                format!(" parent={parent} depth={depth}")
            } else {
                String::new()
            };
            format!("{} [{}]{} \u{2014} {}", entry.id, status, at, entry.label)
        })
        .collect();
    lines.join("\n")
}

pub fn check_subagent_model_fields(
    args: &Value,
    model_selection_enabled: bool,
) -> Result<(), String> {
    let has_request = ["provider", "model", "reasoning_effort"]
        .iter()
        .any(|k| args.get(*k).is_some());
    if !has_request {
        return Ok(());
    }
    if !model_selection_enabled {
        return Err("child model selection is disabled for this tool instance".to_string());
    }
    for field in ["provider", "model", "reasoning_effort"] {
        if args.get(field).and_then(Value::as_str) == Some("") {
            return Err(format!("child LLM `{field}` must be non-empty"));
        }
    }
    if args.get("provider").is_some() != args.get("model").is_some() {
        return Err("child LLM `provider` and `model` must be supplied together".to_string());
    }
    Ok(())
}

fn model_line(provider_id: &str, m: &SubModelInfo) -> String {
    let desc = m
        .description
        .as_deref()
        .map(|d| format!(": {d}"))
        .unwrap_or_default();
    format!("{}/{} \u{2014} {}{}", provider_id, m.id, m.name, desc)
}

pub fn list_subagent_models_text(
    args: &Value,
    providers: &[SubProviderInfo],
    allowed_routes: &[(String, String)],
) -> Result<String, String> {
    let provider = args.get("provider").and_then(Value::as_str);
    let model = args.get("model").and_then(Value::as_str);
    if model.is_some() && provider.is_none() {
        return Err("`model` requires `provider`".to_string());
    }
    let Some(pid) = provider else {
        let visible: Vec<&SubProviderInfo> = providers
            .iter()
            .filter(|p| allowed_routes.iter().any(|(rp, _)| rp == &p.id))
            .collect();
        if visible.is_empty() {
            return Ok("(no LLM providers)".to_string());
        }
        return Ok(visible
            .iter()
            .map(|p| format!("{} \u{2014} {}", p.id, p.name))
            .collect::<Vec<_>>()
            .join("\n"));
    };
    if pid.is_empty() {
        return Err("`provider` must be non-empty".to_string());
    }
    let allowed_for_p: Vec<&(String, String)> =
        allowed_routes.iter().filter(|(rp, _)| rp == pid).collect();
    if allowed_for_p.is_empty() {
        return Err(format!(
            "LLM provider \"{pid}\" is not allowed for this Session"
        ));
    }
    let Some(pinfo) = providers.iter().find(|p| p.id == pid) else {
        let available_ids: Vec<&str> = providers
            .iter()
            .filter(|p| allowed_routes.iter().any(|(rp, _)| rp == &p.id))
            .map(|p| p.id.as_str())
            .collect();
        let available = if available_ids.is_empty() {
            "(none)".to_string()
        } else {
            available_ids.join(", ")
        };
        return Err(format!(
            "LLM provider \"{pid}\" is not registered; available providers: {available}"
        ));
    };
    if let Some(mid) = model {
        if mid.is_empty() {
            return Err("`model` must be non-empty".to_string());
        }
        if !allowed_for_p.iter().any(|(_, rm)| rm == mid) {
            return Err(format!(
                "child LLM route \"{pid}/{mid}\" is not allowed for this Session"
            ));
        }
        let fallback_model = SubModelInfo {
            id: mid.to_string(),
            name: mid.to_string(),
            description: None,
            efforts: Vec::new(),
            default_effort: None,
        };
        let info = pinfo
            .models
            .iter()
            .find(|m| m.id == mid)
            .unwrap_or(&fallback_model);
        let efforts_text = if info.efforts.is_empty() {
            "(no advertised reasoning efforts)".to_string()
        } else {
            info.efforts
                .iter()
                .map(|e| {
                    let default_tag = if info.default_effort.as_deref() == Some(e.id.as_str()) {
                        " (default)"
                    } else {
                        ""
                    };
                    let desc = e
                        .description
                        .as_deref()
                        .map(|d| format!(": {d}"))
                        .unwrap_or_default();
                    format!("{}{default_tag} \u{2014} {}{desc}", e.id, e.name)
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        return Ok(format!(
            "{}\nReasoning efforts:\n{efforts_text}",
            model_line(pid, info)
        ));
    }
    let visible: Vec<&SubModelInfo> = pinfo
        .models
        .iter()
        .filter(|m| allowed_for_p.iter().any(|(_, rm)| rm == &m.id))
        .collect();
    if visible.is_empty() {
        return Ok(format!("(no advertised models for {pid})"));
    }
    Ok(visible
        .iter()
        .map(|m| model_line(pid, m))
        .collect::<Vec<_>>()
        .join("\n"))
}

pub fn validate_workflow_meta(meta: &Value) -> Result<Value, String> {
    let Some(obj) = meta.as_object() else {
        return Err("invalid meta: meta must be an object".to_string());
    };
    let mut violations: Vec<String> = Vec::new();
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "name" | "description" | "whenToUse" | "phases"
        ) {
            violations.push(format!(
                "meta.{key} is not a recognized field (name/description/whenToUse/phases)"
            ));
        }
    }
    if meta
        .get("name")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        violations.push("meta.name must be a non-empty string".to_string());
    }
    if meta
        .get("description")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        violations.push("meta.description must be a non-empty string".to_string());
    }
    if obj.get("whenToUse").is_some_and(|v| !v.is_string()) {
        violations.push("meta.whenToUse must be a string".to_string());
    }
    if let Some(phases_val) = obj.get("phases") {
        if let Some(phases) = phases_val.as_array() {
            for (i, phase) in phases.iter().enumerate() {
                let Some(pobj) = phase.as_object() else {
                    violations.push(format!("meta.phases[{i}] must be an object"));
                    continue;
                };
                for pk in pobj.keys() {
                    if !matches!(pk.as_str(), "title" | "detail" | "provider" | "model") {
                        violations.push(format!("meta.phases[{i}].{pk} is not a recognized field"));
                    }
                }
                if phase
                    .get("title")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
                {
                    violations.push(format!("meta.phases[{i}].title must be a non-empty string"));
                }
                for field in ["detail", "provider", "model"] {
                    if pobj.get(field).is_some_and(|v| !v.is_string()) {
                        violations.push(format!("meta.phases[{i}].{field} must be a string"));
                    }
                }
            }
        } else {
            violations.push("meta.phases must be an array".to_string());
        }
    }
    if !violations.is_empty() {
        return Err(format!("invalid meta: {}", violations.join("; ")));
    }
    let mut norm = serde_json::Map::new();
    norm.insert("name".to_string(), meta["name"].clone());
    norm.insert("description".to_string(), meta["description"].clone());
    if let Some(w) = obj.get("whenToUse") {
        norm.insert("whenToUse".to_string(), w.clone());
    }
    if let Some(p) = obj.get("phases") {
        norm.insert("phases".to_string(), p.clone());
    }
    Ok(Value::Object(norm))
}

pub fn check_workflow_meta_statement(script: &str) -> Result<(), String> {
    if has_meta_statement(script) {
        return Err("workflow meta rides the `meta` request field, not the script: remove the `export const meta = {...}` statement from the body".to_string());
    }
    Ok(())
}

fn has_meta_statement(script: &str) -> bool {
    let mut s = script.trim_start();
    let Some(rest) = s.strip_prefix("export") else {
        return false;
    };
    if !rest.chars().next().is_some_and(char::is_whitespace) {
        return false;
    }
    s = rest.trim_start();
    let Some(rest2) = s.strip_prefix("const") else {
        return false;
    };
    if !rest2.chars().next().is_some_and(char::is_whitespace) {
        return false;
    }
    s = rest2.trim_start();
    let Some(after_meta) = s.strip_prefix("meta") else {
        return false;
    };
    match after_meta.chars().next() {
        None => true,
        Some(c) => !(c.is_ascii_alphanumeric() || c == '_'),
    }
}

fn slice_utf16_prefix(s: &str, max_units: usize) -> String {
    let mut used = 0usize;
    let mut out = String::new();
    for ch in s.chars() {
        let u = ch.len_utf16();
        if used.saturating_add(u) > max_units {
            break;
        }
        used = used.saturating_add(u);
        out.push(ch);
    }
    out
}

pub fn render_workflow_result(
    name: &str,
    agents_started: i64,
    rendered_json: &str,
    max_chars: usize,
) -> String {
    let total_units = rendered_json.encode_utf16().count();
    let clipped = if total_units > max_chars {
        let head = slice_utf16_prefix(rendered_json, max_chars);
        let rem = total_units - max_chars;
        format!("{head}\n\u{2026} [truncated: {rem} more characters]")
    } else {
        rendered_json.to_string()
    };
    let noun = if agents_started == 1 {
        "agent"
    } else {
        "agents"
    };
    format!("workflow \"{name}\" completed ({agents_started} {noun}).\nReturn value:\n{clipped}")
}

pub fn render_workflow_background(name: &str, job_id: &str) -> String {
    format!(
        "workflow \"{name}\" started in the background as job {job_id}. Its return value arrives with the completion notice; check on it with job_output, stop it with job_kill."
    )
}

pub fn workflow_stop_reason_error(stop_reason: &str, error: Option<&str>) -> Option<String> {
    match stop_reason {
        "completed" => None,
        "cancelled" => Some(match error {
            Some(e) => format!("workflow run was cancelled ({e})"),
            None => "workflow run was cancelled".to_string(),
        }),
        "error" => Some(format!(
            "workflow run failed: {}",
            error.unwrap_or("unknown error")
        )),
        other => Some(format!("workflow run ended abnormally ({other})")),
    }
}

pub fn render_subagent_settlement(child_id: &str, stop_kind: &str, closing_text: &str) -> String {
    let subject = format!("Background subagent {child_id}");
    let summary = match stop_kind {
        "completed" => {
            format!("{subject} finished and will do no further work unless you send it more.")
        }
        "aborted" => format!("{subject} was stopped before it finished."),
        "max-tokens" => format!("{subject} ran out of room before it finished."),
        "refusal" => format!("{subject} declined the task."),
        "error" => format!("{subject} failed before it finished."),
        other => format!("{subject} ended abnormally ({other}) before it finished."),
    };
    if closing_text.is_empty() {
        format!("{summary} It left no closing message.")
    } else {
        format!("{summary} Its closing message: {closing_text}")
    }
}

pub fn validate_delegation_args(name: &str, args: &Value) -> Result<(), String> {
    let Some((params_json, order)) = delegation_schema_and_order(name) else {
        return Err(format!("unknown tool: {name}"));
    };
    let schema: Value = serde_json::from_str(params_json)
        .map_err(|e| format!("internal delegation schema error: {e}"))?;
    validate_tool_args(&schema, args, order, None)
}

pub fn delegation_no_agent_fallback(name: &str, args: &Value) -> Result<String, String> {
    validate_delegation_args(name, args)?;
    match name {
        "subagent" | "subagent_fork" => {
            Err("subagent tool requires a calling agent (exec.agent was undefined)".to_string())
        }
        "send_message" => {
            Err("send_message requires a calling agent (exec.agent was undefined)".to_string())
        }
        "interrupt_agent" => {
            Err("interrupt_agent requires a calling agent (exec.agent was undefined)".to_string())
        }
        "list_agents" => {
            Err("list_agents requires a calling agent (exec.agent was undefined)".to_string())
        }
        "workflow" => {
            Err("workflow tool requires a calling agent (exec.agent was undefined)".to_string())
        }
        "list_subagent_models" => Err(
            "cannot discover child LLM routes because the `llm` service is unavailable".to_string(),
        ),
        other => Err(format!("unknown tool: {other}")),
    }
}
