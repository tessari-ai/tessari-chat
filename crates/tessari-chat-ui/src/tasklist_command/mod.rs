//! Pure local parser and task-list reducer for non-LLM `/tasklist-*` slash commands (`C14`).

mod model;
mod parse;

pub use self::model::{apply_tasklist_command, TasklistApply, TasklistCommand, TasklistUpdate};
pub use self::parse::parse_tasklist_command;

#[cfg(test)]
mod tests;
