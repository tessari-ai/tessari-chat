//! Per-session draft stash with consume-on-take and edit-safe segment tracking.

use std::collections::BTreeMap;

use tessari_chat_types::ChatId;

/// Saved composer draft for one session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftEntry {
    pub text: String,
    pub cursor: usize,
}

/// Per-session draft stash and restored-prompt segment records.
#[derive(Debug, Default)]
pub struct DraftStash {
    drafts: BTreeMap<ChatId, DraftEntry>,
    restored: BTreeMap<ChatId, Vec<(String, usize)>>,
}

impl DraftStash {
    /// Takes and removes stashed draft (consume-on-take: no stale shadow copy).
    pub fn take_draft(&mut self, chat_id: ChatId) -> Option<DraftEntry> {
        self.drafts.remove(&chat_id)
    }

    /// Saves draft for `chat_id`; empty text clears any stashed entry.
    pub fn save_draft(&mut self, chat_id: ChatId, text: String, cursor: usize) {
        if text.trim().is_empty() {
            self.drafts.remove(&chat_id);
        } else {
            self.drafts.insert(chat_id, DraftEntry { text, cursor });
        }
    }

    pub fn has_draft(&self, chat_id: ChatId) -> bool {
        self.drafts.contains_key(&chat_id)
    }

    /// Appends `prompt` to mounted composer text or to stashed draft when unmounted.
    ///
    /// Joins non-empty existing text with `\n\n` and records segment offset when `redoable`.
    pub fn append_to_session_prompt(
        &mut self,
        chat_id: ChatId,
        prompt: &str,
        mounted: Option<&str>,
        redoable: bool,
    ) -> String {
        let base = match mounted {
            Some(current) => current.to_string(),
            None => self.take_draft(chat_id).map(|d| d.text).unwrap_or_default(),
        };
        let (next, at) = append_prompt_text(&base, prompt);
        if mounted.is_none() {
            self.save_draft(chat_id, next.clone(), next.len());
        }
        if redoable {
            self.restored
                .entry(chat_id)
                .or_default()
                .push((prompt.to_string(), at));
        }
        next
    }

    /// Removes recorded appended segments right-to-left, leaving user edits/later text intact.
    pub fn clear_restored_prompt(&mut self, chat_id: ChatId, current: &str) -> String {
        let mut text = current.to_string();
        if let Some(entries) = self.restored.remove(&chat_id) {
            for (removed, at) in entries.iter().rev() {
                text = remove_prompt_segment(&text, removed, *at);
            }
        }
        text
    }

    pub fn forget_restored(&mut self, chat_id: ChatId) {
        self.restored.remove(&chat_id);
    }
}

fn append_prompt_text(base: &str, following: &str) -> (String, usize) {
    if base.is_empty() {
        (following.to_string(), 0)
    } else {
        let at = base.len().saturating_add(2);
        (format!("{base}\n\n{following}"), at)
    }
}

fn remove_prompt_segment(current: &str, removed: &str, at: usize) -> String {
    if removed.is_empty() {
        return current.to_string();
    }
    let Some(end) = at.checked_add(removed.len()) else {
        return current.to_string();
    };
    if current.get(at..end) != Some(removed) {
        return current.to_string();
    }
    let sep_start = at.checked_sub(2);
    let has_sep = match sep_start {
        Some(s) => current.get(s..at) == Some("\n\n"),
        None => false,
    };
    let start = match sep_start {
        Some(s) if has_sep => s,
        _ => at,
    };
    let (Some(prefix), Some(suffix)) = (current.get(..start), current.get(end..)) else {
        return current.to_string();
    };
    let joiner = if !prefix.is_empty()
        && !suffix.is_empty()
        && !prefix.ends_with('\n')
        && !suffix.starts_with('\n')
    {
        "\n\n"
    } else {
        ""
    };
    format!("{prefix}{joiner}{suffix}")
}
