//! Generic condition evaluation and tool-name matching helpers.

use regex::Regex;
use serde_json::Value;

use super::engine::{HookEvalContext, HookSessionState};
use super::model::{Condition, MatchOp, TextField, MAX_INPUT_CHARS};

pub(crate) fn tool_aliases(actual: &str) -> Vec<&'static str> {
    let lower = actual.to_ascii_lowercase();
    match lower.as_str() {
        "edit" | "edit_file" | "str_replace_editor" | "multi_edit" | "multiedit" => {
            vec![
                "edit",
                "Edit",
                "edit_file",
                "str_replace_editor",
                "MultiEdit",
            ]
        }
        "write" | "write_file" => vec!["write", "Write"],
        "bash" | "shell" | "run_command" => vec!["bash", "Bash"],
        "read" | "read_file" => vec!["read", "Read"],
        _ => Vec::new(),
    }
}

pub(crate) fn tool_matcher_matches(actual: &str, regex: &Regex) -> bool {
    if regex.is_match(actual) {
        return true;
    }
    tool_aliases(actual).iter().any(|a| regex.is_match(a))
}

pub(crate) fn text_matches_tool_name(actual: &str, names: &[String]) -> bool {
    names.iter().any(|n| {
        n.eq_ignore_ascii_case(actual)
            || tool_aliases(actual)
                .iter()
                .any(|a| n.eq_ignore_ascii_case(a))
    })
}

fn take_first_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn take_last_chars(s: &str, n: usize) -> String {
    let mut rev: Vec<char> = s.chars().rev().take(n).collect();
    rev.reverse();
    rev.into_iter().collect()
}

fn wildcard_match(pat: &[char], txt: &[char]) -> bool {
    let (mut p, mut s) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut star_s = 0usize;
    while s < txt.len() {
        if p < pat.len() && (pat[p] == '?' || pat[p] == txt[s]) {
            p += 1;
            s += 1;
        } else if p < pat.len() && pat[p] == '*' {
            star = Some(p);
            star_s = s;
            p += 1;
        } else if let Some(sp) = star {
            p = sp + 1;
            star_s += 1;
            s = star_s;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == '*' {
        p += 1;
    }
    p == pat.len()
}

fn skill_matches(loaded_skill: &str, wanted: &str) -> bool {
    loaded_skill == wanted
        || loaded_skill
            .rsplit_once(':')
            .is_some_and(|(_, tail)| tail == wanted)
}

pub(crate) fn eval_condition(
    cond: &Condition,
    ctx: &HookEvalContext<'_>,
    state: &HookSessionState,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    tool_input: &Value,
) -> Result<bool, String> {
    match cond {
        Condition::TextMatches {
            field,
            op,
            pattern,
            regex,
            ignore_case,
            min_chars,
        } => {
            let (raw, tail_pref) = match field {
                TextField::Prompt => (ctx.prompt.to_string(), false),
                TextField::ToolInput => {
                    (serde_json::to_string(tool_input).unwrap_or_default(), false)
                }
                TextField::ToolOutput => (ctx.tool_output.to_string(), true),
                TextField::Context => (ctx.context_text.to_string(), true),
                TextField::Cwd => (ctx.cwd.to_string_lossy().into_owned(), false),
                TextField::FilePath => (
                    tool_input
                        .get("file_path")
                        .or_else(|| tool_input.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    false,
                ),
                TextField::Command => (
                    tool_input
                        .get("command")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    false,
                ),
                TextField::LastAssistantMessage => (ctx.last_assistant_message.to_string(), true),
            };
            if let Some(min) = min_chars {
                if raw.chars().count() < *min {
                    return Ok(false);
                }
            }
            let capped = if tail_pref {
                take_last_chars(&raw, MAX_INPUT_CHARS)
            } else {
                take_first_chars(&raw, MAX_INPUT_CHARS)
            };
            let ok = match op {
                MatchOp::Regex => regex.as_ref().is_some_and(|re| re.is_match(&capped)),
                MatchOp::Wildcard => {
                    let pat_s = if *ignore_case {
                        pattern.to_lowercase()
                    } else {
                        pattern.clone()
                    };
                    let txt_s = if *ignore_case {
                        capped.to_lowercase()
                    } else {
                        capped.clone()
                    };
                    let pc: Vec<char> = pat_s.chars().collect();
                    let tc: Vec<char> = txt_s.chars().collect();
                    wildcard_match(&pc, &tc)
                }
                _ => {
                    let (hay, needle) = if *ignore_case {
                        (capped.to_lowercase(), pattern.to_lowercase())
                    } else {
                        (capped.clone(), pattern.clone())
                    };
                    match op {
                        MatchOp::Contains => hay.contains(&needle),
                        MatchOp::Equals => hay == needle,
                        MatchOp::Prefix => hay.starts_with(&needle),
                        MatchOp::Suffix => hay.ends_with(&needle),
                        MatchOp::Regex | MatchOp::Wildcard => false,
                    }
                }
            };
            Ok(ok)
        }
        Condition::ToolIs { names } => Ok(text_matches_tool_name(ctx.tool_name, names)),
        Condition::SkillLoaded { name } => {
            Ok(ctx.loaded.skills.iter().any(|s| skill_matches(s, name)))
        }
        Condition::SkillRefLoaded { skill, ref_name } => {
            Ok(ctx.loaded.refs.iter().any(|(sk, rf)| {
                skill_matches(sk, skill)
                    && (rf == ref_name || rf.ends_with(&format!("/{ref_name}")))
            }))
        }
        Condition::FileExists { path } => {
            super::file_check::file_exists_checked(path, ctx.cwd, ctx.plugin_root)
        }
        Condition::FileContains {
            path,
            pattern,
            ignore_case,
            regex,
        } => super::file_check::file_contains_checked(
            path,
            pattern,
            *ignore_case,
            regex.as_ref(),
            ctx.cwd,
            ctx.plugin_root,
        ),
        Condition::EnvIsSet { name } => Ok(env_lookup(name).is_some()),
        Condition::EnvEquals { name, value } => {
            Ok(env_lookup(name).as_deref() == Some(value.as_str()))
        }
        Condition::ModeIs { mode } => Ok(ctx.mode.eq_ignore_ascii_case(mode)),
        Condition::ContextPctGte { percent } => {
            if ctx.context_window_tokens == 0 {
                return Ok(false);
            }
            Ok(ctx
                .context_tokens
                .map(|t| t.saturating_mul(100) / ctx.context_window_tokens >= u64::from(*percent))
                .unwrap_or(false))
        }
        Condition::FlagSet { flag } => Ok(state.flags.contains(flag)),
        Condition::All(items) => {
            for c in items {
                if !eval_condition(c, ctx, state, env_lookup, tool_input)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Condition::Any(items) => {
            let mut first_err = None;
            for c in items {
                match eval_condition(c, ctx, state, env_lookup, tool_input) {
                    Ok(true) => return Ok(true),
                    Ok(false) => {}
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(false),
            }
        }
        Condition::Not(inner) => Ok(!eval_condition(inner, ctx, state, env_lookup, tool_input)?),
    }
}
