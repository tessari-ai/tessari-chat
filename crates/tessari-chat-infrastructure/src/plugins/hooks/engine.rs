//! Generic pure synchronous hook evaluator, session flags and outcome records.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;

use super::model::{
    CompiledRule, HookAction, HookEvent, HookFailurePolicy, MAX_CONTEXT_INJECT_CHARS,
    MAX_SESSION_FLAGS,
};

const MAX_TRACKED_ITEMS: usize = 1024;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookSessionState {
    pub flags: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadedContextTracker {
    pub skills: BTreeSet<String>,
    pub refs: BTreeSet<(String, String)>,
}

impl LoadedContextTracker {
    pub fn clear_window(&mut self) {
        self.skills.clear();
        self.refs.clear();
    }

    pub fn record_injected_skill(&mut self, skill_name: &str) {
        if self.skills.len() < MAX_TRACKED_ITEMS || self.skills.contains(skill_name) {
            self.skills.insert(skill_name.to_string());
        }
    }

    pub fn record_tool_outcome(
        &mut self,
        tool_name: &str,
        arguments_json: &str,
        output: &str,
        failed: bool,
    ) {
        if failed {
            return;
        }
        let args: Value = serde_json::from_str(arguments_json).unwrap_or(Value::Null);
        if tool_name == "skill" {
            let from_tag = skill_content_name(output);
            let from_arg = args.get("name").and_then(Value::as_str).unwrap_or("");
            let name = if from_tag.is_empty() {
                from_arg
            } else {
                from_tag.as_str()
            };
            if !name.is_empty() {
                self.record_injected_skill(name);
            }
        } else if tool_name == "read_skill_ref" {
            let skill = args.get("skill").and_then(Value::as_str).unwrap_or("");
            let file_raw = args.get("file").and_then(Value::as_str).unwrap_or("");
            let file = if file_raw.trim().is_empty() {
                "SKILL.md"
            } else {
                file_raw
            };
            if !skill.is_empty()
                && (self.refs.len() < MAX_TRACKED_ITEMS
                    || self.refs.contains(&(skill.to_string(), file.to_string())))
            {
                self.refs.insert((skill.to_string(), file.to_string()));
            }
        } else if tool_name.eq_ignore_ascii_case("read") || tool_name == "read_file" {
            let raw_path = args
                .get("file_path")
                .or_else(|| args.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let norm = raw_path.replace('\\', "/");
            let segs: Vec<&str> = norm.split('/').filter(|seg| !seg.is_empty()).collect();
            for idx in (0..segs.len()).rev() {
                if segs[idx] == "skills" && idx + 2 < segs.len() {
                    let skill = segs[idx + 1];
                    let rel = segs[idx + 2..].join("/");
                    if !skill.is_empty()
                        && !rel.is_empty()
                        && (self.refs.len() < MAX_TRACKED_ITEMS
                            || self.refs.contains(&(skill.to_string(), rel.clone())))
                    {
                        self.refs.insert((skill.to_string(), rel));
                    }
                    break;
                }
            }
        }
    }
}

fn skill_content_name(output: &str) -> String {
    let head: String = output.chars().take(400).collect();
    let Some(start_tag) = head.find("<skill_content") else {
        return String::new();
    };
    let after = &head[start_tag..];
    let Some(npos) = after.find("name=\"") else {
        return String::new();
    };
    let val_start = npos + 6;
    let Some(end_rel) = after[val_start..].find('"') else {
        return String::new();
    };
    after[val_start..val_start + end_rel].to_string()
}

#[derive(Debug, Clone)]
pub struct HookEvalContext<'a> {
    pub event: HookEvent,
    pub session_source: &'a str,
    pub trigger: &'a str,
    pub prompt: &'a str,
    pub tool_name: &'a str,
    pub tool_input_json: &'a str,
    pub tool_output: &'a str,
    pub context_text: &'a str,
    pub last_assistant_message: &'a str,
    pub cwd: &'a Path,
    pub plugin_root: &'a Path,
    pub mode: &'a str,
    pub context_tokens: Option<u64>,
    pub context_window_tokens: u64,
    pub loaded: &'a LoadedContextTracker,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookEmission {
    pub plugin_name: String,
    pub rule_id: String,
    pub event: String,
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookAuditItem {
    pub plugin_name: String,
    pub rule_id: String,
    pub event: String,
    pub matched: bool,
    pub downgraded: bool,
    pub action_summary: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookOutcome {
    pub context_notes: Vec<String>,
    pub deny_reason: Option<String>,
    pub notices: Vec<String>,
    pub audit: Vec<HookAuditItem>,
    pub downgraded: bool,
    pub emissions: Vec<HookEmission>,
}

fn push_capped_context(out: &mut HookOutcome, text: String) {
    if text.trim().is_empty() {
        return;
    }
    let used: usize = out.context_notes.iter().map(|s| s.chars().count()).sum();
    if used >= MAX_CONTEXT_INJECT_CHARS {
        return;
    }
    let room = MAX_CONTEXT_INJECT_CHARS - used;
    out.context_notes.push(text.chars().take(room).collect());
}

fn push_deny_reason(out: &mut HookOutcome, reason: String) {
    if reason.trim().is_empty() {
        return;
    }
    match &mut out.deny_reason {
        Some(existing) => {
            existing.push('\n');
            existing.push_str(&reason);
        }
        None => out.deny_reason = Some(reason),
    }
}

pub fn merge_hook_outcomes(outcomes: Vec<HookOutcome>) -> HookOutcome {
    let mut merged = HookOutcome::default();
    for o in outcomes {
        for n in o.context_notes {
            push_capped_context(&mut merged, n);
        }
        if let Some(d) = o.deny_reason {
            push_deny_reason(&mut merged, d);
        }
        merged.notices.extend(o.notices);
        merged.audit.extend(o.audit);
        merged.emissions.extend(o.emissions);
        merged.downgraded = merged.downgraded || o.downgraded;
    }
    merged
}

fn rule_matches_event(rule: &CompiledRule, event: HookEvent, ctx: &HookEvalContext<'_>) -> bool {
    if !rule.enabled_in_file || rule.event != event {
        return false;
    }
    let Some(re) = &rule.matcher else { return true };
    match event {
        HookEvent::PreToolUse | HookEvent::PostToolUse => {
            super::predicate::tool_matcher_matches(ctx.tool_name, re)
        }
        HookEvent::SessionStart => re.is_match(ctx.session_source),
        HookEvent::PreCompact => re.is_match(ctx.trigger),
        HookEvent::UserPromptSubmit | HookEvent::Stop => {
            if ctx.tool_name.is_empty() {
                re.is_match(ctx.session_source)
            } else {
                super::predicate::tool_matcher_matches(ctx.tool_name, re)
            }
        }
    }
}

fn emit_text(
    out: &mut HookOutcome,
    ctx: &HookEvalContext<'_>,
    plugin_name: &str,
    rule_id: &str,
    kind: &str,
    text: &str,
) {
    out.emissions.push(HookEmission {
        plugin_name: plugin_name.to_string(),
        rule_id: rule_id.to_string(),
        event: ctx.event.as_str().to_string(),
        kind: kind.to_string(),
        text: text.to_string(),
    });
}

struct ActionMeta<'a, 'b> {
    rule: &'a CompiledRule,
    plugin_name: &'a str,
    ctx: &'a HookEvalContext<'b>,
}

fn apply_action(
    action: &HookAction,
    meta: &ActionMeta<'_, '_>,
    state: &mut HookSessionState,
    out: &mut HookOutcome,
    rule_downgraded: &mut bool,
    summary: &mut Vec<&'static str>,
) {
    let ActionMeta {
        rule,
        plugin_name,
        ctx,
    } = *meta;
    match action {
        HookAction::InjectContext { text } => {
            summary.push("inject_context");
            push_capped_context(out, text.clone());
            emit_text(out, ctx, plugin_name, &rule.id, "context", text);
        }
        HookAction::Notify { text } => {
            summary.push("notify");
            if !text.is_empty() {
                out.notices.push(text.clone());
                emit_text(out, ctx, plugin_name, &rule.id, "notice", text);
            }
        }
        HookAction::Deny { reason } => {
            summary.push("deny");
            match ctx.event {
                HookEvent::PreToolUse | HookEvent::UserPromptSubmit | HookEvent::Stop => {
                    push_deny_reason(out, reason.clone());
                }
                HookEvent::SessionStart | HookEvent::PostToolUse | HookEvent::PreCompact => {
                    *rule_downgraded = true;
                    out.downgraded = true;
                    push_capped_context(out, format!("[plugin hook] {reason}"));
                }
            }
            emit_text(out, ctx, plugin_name, &rule.id, "blocked", reason);
        }
        HookAction::SetFlag { flag } => {
            summary.push("set_flag");
            if state.flags.len() >= MAX_SESSION_FLAGS {
                let target = MAX_SESSION_FLAGS.saturating_sub(1);
                let excess = state.flags.len().saturating_sub(target);
                let to_drop: Vec<String> = state.flags.iter().take(excess).cloned().collect();
                for f in to_drop {
                    state.flags.remove(&f);
                }
            }
            if state.flags.len() < MAX_SESSION_FLAGS {
                state.flags.insert(flag.clone());
            }
        }
        HookAction::ClearFlag { flag } => {
            summary.push("clear_flag");
            state.flags.remove(flag);
        }
    }
}

pub fn evaluate_declarative(
    rules: &[CompiledRule],
    event: HookEvent,
    plugin_name: &str,
    ctx: &HookEvalContext<'_>,
    state: &mut HookSessionState,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> HookOutcome {
    let mut out = HookOutcome::default();
    if rules.is_empty() {
        return out;
    }
    let tool_input: Value = serde_json::from_str(ctx.tool_input_json)
        .unwrap_or_else(|_| Value::Object(Default::default()));

    for rule in rules {
        if !rule_matches_event(rule, event, ctx) {
            continue;
        }
        match super::predicate::eval_condition(&rule.when, ctx, state, env_lookup, &tool_input) {
            Ok(false) => {}
            Ok(true) => {
                let mut rule_downgraded = false;
                let mut summary = Vec::new();
                for action in &rule.then {
                    apply_action(
                        action,
                        &ActionMeta {
                            rule,
                            plugin_name,
                            ctx,
                        },
                        state,
                        &mut out,
                        &mut rule_downgraded,
                        &mut summary,
                    );
                }
                out.audit.push(HookAuditItem {
                    plugin_name: plugin_name.to_string(),
                    rule_id: rule.id.clone(),
                    event: event.as_str().to_string(),
                    matched: true,
                    downgraded: rule_downgraded,
                    action_summary: summary.join(","),
                    error: None,
                });
            }
            Err(e) => {
                out.audit.push(HookAuditItem {
                    plugin_name: plugin_name.to_string(),
                    rule_id: rule.id.clone(),
                    event: event.as_str().to_string(),
                    matched: false,
                    downgraded: false,
                    action_summary: "error".to_string(),
                    error: Some(e.clone()),
                });
                if rule.on_failure == HookFailurePolicy::Block && event == HookEvent::PreToolUse {
                    let reason = format!(
                        "[plugin hook {}] onFailure block after internal check error",
                        rule.id
                    );
                    push_deny_reason(&mut out, reason.clone());
                    emit_text(&mut out, ctx, plugin_name, &rule.id, "blocked", &reason);
                }
            }
        }
    }
    out
}
