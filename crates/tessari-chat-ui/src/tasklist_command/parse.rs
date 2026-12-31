//! Pure slash syntax parser for local non-LLM task-list commands.

use super::model::{clean_task_text, TasklistCommand, TasklistUpdate};

const USAGE_ADD: &str = "usage: /task-list-add <text> [position] (position 1-based >= 1)";
const USAGE_UPDATE: &str =
    "usage: /tasklist-update <position> [done|open|toggle|<new text>] (or bare /tasklist-update)";

/// Parses exact `/task-list-add`, `/tasklist-add`, `/tasklist-show`, `/tasklist-update` on first token.
/// Non-tasklist inputs return `None`; malformed tasklist arguments return `Some(Err(usage))`.
pub fn parse_tasklist_command(input: &str) -> Option<Result<TasklistCommand, String>> {
    let trimmed = input.trim_start();
    let word = trimmed.split_whitespace().next()?;
    let rest = trimmed[word.len()..].trim();
    match word {
        "/task-list-add" | "/tasklist-add" => Some(parse_add(rest)),
        "/tasklist-show" => Some(Ok(TasklistCommand::Show)),
        "/tasklist-update" => Some(parse_update(rest)),
        _ => None,
    }
}

fn parse_add(rest: &str) -> Result<TasklistCommand, String> {
    if rest.is_empty() {
        return Err(USAGE_ADD.to_string());
    }
    if let Some((head, tail)) = rest.rsplit_once(char::is_whitespace) {
        let head_t = head.trim();
        if !head_t.is_empty() {
            if let Ok(pos) = tail.trim().parse::<u64>() {
                if pos == 0 {
                    return Err(format!("{USAGE_ADD} — position 0 is invalid"));
                }
                let text = clean_task_text(head_t);
                if text.is_empty() {
                    return Err(USAGE_ADD.to_string());
                }
                return Ok(TasklistCommand::Add {
                    text,
                    position: Some(pos),
                });
            }
        }
    }
    let text = clean_task_text(rest);
    if text.is_empty() {
        return Err(USAGE_ADD.to_string());
    }
    Ok(TasklistCommand::Add {
        text,
        position: None,
    })
}

fn parse_update(rest: &str) -> Result<TasklistCommand, String> {
    if rest.is_empty() {
        return Ok(TasklistCommand::Update(TasklistUpdate::SyncShow));
    }
    let mut parts = rest.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("");
    let after = parts.next().unwrap_or("").trim();
    let pos = first.parse::<u64>().map_err(|_| USAGE_UPDATE.to_string())?;
    if pos == 0 {
        return Err(format!("{USAGE_UPDATE} — position 0 is invalid"));
    }
    let upd = match after {
        "done" => TasklistUpdate::SetDone(pos),
        "open" => TasklistUpdate::SetOpen(pos),
        "toggle" => TasklistUpdate::Toggle(pos),
        "" => {
            return Err(format!(
                "{USAGE_UPDATE} — missing done|open|toggle or new text"
            ))
        }
        _ => {
            let text = clean_task_text(after);
            if text.is_empty() {
                return Err(USAGE_UPDATE.to_string());
            }
            TasklistUpdate::SetText(pos, text)
        }
    };
    Ok(TasklistCommand::Update(upd))
}
