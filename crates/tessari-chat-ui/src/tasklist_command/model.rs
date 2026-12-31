//! Typed command intents and pure task-list state transitions (no I/O, pure slice in -> value out).

use crate::TaskItem;

pub const MAX_TASK_TEXT_CHARS: usize = 500;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TasklistCommand {
    Add { text: String, position: Option<u64> },
    Show,
    Update(TasklistUpdate),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TasklistUpdate {
    SetDone(u64),
    SetOpen(u64),
    Toggle(u64),
    SetText(u64, String),
    SyncShow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TasklistApply {
    Mutated {
        tasks: Vec<TaskItem>,
        message: String,
    },
    Show,
    Sync,
}

/// UTF-8 safe trim + optional single outer `{...}` strip + 500-char cap on char boundary.
pub(crate) fn clean_task_text(raw: &str) -> String {
    let mut s = raw.trim();
    if s.starts_with('{') && s.ends_with('}') && s.chars().count() >= 2 {
        s = s[1..s.len() - 1].trim();
    }
    bounded_text(s)
}

fn bounded_text(raw: &str) -> String {
    let capped: String = raw.trim().chars().take(MAX_TASK_TEXT_CHARS).collect();
    capped.trim().to_string()
}

fn checked_one_based_index(pos: u64, len: usize) -> Result<usize, String> {
    if pos == 0 {
        return Err("usage: position must be >= 1 (position 0 is invalid)".to_string());
    }
    let p =
        usize::try_from(pos).map_err(|_| format!("position {pos} is out of range (1..={len})"))?;
    if p > len {
        return Err(format!("position {pos} is out of range (1..={len})"));
    }
    p.checked_sub(1)
        .ok_or_else(|| "usage: invalid 1-based position".to_string())
}

fn new_task(text: String) -> TaskItem {
    TaskItem {
        content: text,
        done: false,
    }
}

/// Applies a parsed tasklist command to an immutable slice, returning new list or non-mutating intent/error.
pub fn apply_tasklist_command(
    tasks: &[TaskItem],
    cmd: &TasklistCommand,
) -> Result<TasklistApply, String> {
    match cmd {
        TasklistCommand::Show => Ok(TasklistApply::Show),
        TasklistCommand::Update(TasklistUpdate::SyncShow) => Ok(TasklistApply::Sync),
        TasklistCommand::Add { text, position } => {
            let text = bounded_text(text);
            if text.is_empty() {
                return Err(
                    "usage: /task-list-add <text> [position] — task text cannot be empty"
                        .to_string(),
                );
            }
            let mut next = tasks.to_vec();
            let added_pos = match position {
                None => {
                    next.push(new_task(text));
                    next.len()
                }
                Some(raw_p) => {
                    if *raw_p == 0 {
                        return Err(
                            "usage: /task-list-add <text> [position] — position 0 is invalid"
                                .to_string(),
                        );
                    }
                    let p = usize::try_from(*raw_p).unwrap_or(usize::MAX);
                    let idx = p.saturating_sub(1).min(next.len());
                    next.insert(idx, new_task(text));
                    idx.saturating_add(1)
                }
            };
            let count = next.len();
            Ok(TasklistApply::Mutated {
                tasks: next,
                message: format!("task added at position {added_pos} (total {count})"),
            })
        }
        TasklistCommand::Update(upd) => {
            if let TasklistUpdate::SetText(_, raw_t) = upd {
                if bounded_text(raw_t).is_empty() {
                    return Err(
                        "usage: /tasklist-update <position> <new text> — new text cannot be empty"
                            .to_string(),
                    );
                }
            }
            let pos = match upd {
                TasklistUpdate::SetDone(p)
                | TasklistUpdate::SetOpen(p)
                | TasklistUpdate::Toggle(p) => *p,
                TasklistUpdate::SetText(p, _) => *p,
                TasklistUpdate::SyncShow => return Ok(TasklistApply::Sync),
            };
            let index = checked_one_based_index(pos, tasks.len())?;
            let mut next = tasks.to_vec();
            let item = next
                .get_mut(index)
                .ok_or_else(|| format!("position {pos} is out of range (1..={})", tasks.len()))?;
            let verb = match upd {
                TasklistUpdate::SetDone(_) => {
                    item.done = true;
                    "marked done"
                }
                TasklistUpdate::SetOpen(_) => {
                    item.done = false;
                    "marked open"
                }
                TasklistUpdate::Toggle(_) => {
                    item.done = !item.done;
                    "toggled"
                }
                TasklistUpdate::SetText(_, t) => {
                    item.content = bounded_text(t);
                    "updated text"
                }
                TasklistUpdate::SyncShow => return Ok(TasklistApply::Sync),
            };
            Ok(TasklistApply::Mutated {
                tasks: next,
                message: format!("task {pos} {verb}"),
            })
        }
    }
}
