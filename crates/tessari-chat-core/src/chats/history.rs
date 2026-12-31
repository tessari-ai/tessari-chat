//! Per-session composer prompt history with draft preservation (`C29` / `CH-1`).

fn to_isize(n: usize) -> isize {
    isize::try_from(n).unwrap_or(isize::MAX)
}

/// Composer prompt history navigation state (0 = live draft, negative = recalled entry offset).
#[derive(Debug, Default, Clone)]
pub struct PromptHistory {
    entries: Vec<String>,
    index: isize,
    draft: Option<String>,
}

impl PromptHistory {
    /// Records a sent prompt, deduplicating consecutive duplicates and resetting nav position.
    pub fn record(&mut self, prompt: &str) {
        if prompt.trim().is_empty() {
            return;
        }
        if self.entries.last().map(String::as_str) == Some(prompt) {
            self.reset();
            return;
        }
        self.entries.push(prompt.to_string());
        self.reset();
    }

    /// Number of recorded history entries.
    pub fn entries_len(&self) -> usize {
        self.entries.len()
    }

    /// Current history navigation index (0 = live input).
    pub fn position(&self) -> isize {
        self.index
    }

    /// Whether a stashed live draft exists for restoration.
    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    /// Resets navigation position and stashed draft (entries kept).
    pub fn reset(&mut self) {
        self.index = 0;
        self.draft = None;
    }

    /// Moves one step older into history (`Up`).
    pub fn move_prev(&mut self, current_input: &str) -> Option<String> {
        let next = self.index.saturating_sub(1);
        let min_index = to_isize(self.entries.len()).saturating_neg();
        if next < min_index || next > 0 {
            return None;
        }
        if self.index < 0 && !current_input.is_empty() {
            let back_cur = self.index.unsigned_abs();
            if let Some(cur) = self
                .entries
                .get(self.entries.len().saturating_sub(back_cur))
            {
                if cur != current_input {
                    return None;
                }
            }
        }
        if self.index == 0 {
            self.draft = Some(current_input.to_string());
        }
        self.index = next;
        let back = next.unsigned_abs();
        self.entries
            .get(self.entries.len().saturating_sub(back))
            .cloned()
    }

    /// Moves one step newer toward live input (`Down`).
    pub fn move_next(&mut self, current_input: &str) -> Option<String> {
        let next = self.index.saturating_add(1);
        if next > 0 {
            return None;
        }
        self.index = next;
        if next == 0 {
            let restored = self.draft.take();
            return Some(restored.unwrap_or_else(|| current_input.to_string()));
        }
        let back = next.unsigned_abs();
        self.entries
            .get(self.entries.len().saturating_sub(back))
            .cloned()
    }
}

/// Whether an `Up` (is_up=true) or `Down` (is_up=false) key should recall history instead of moving cursor.
pub fn history_nav_allowed(
    cursor_offset: usize,
    text: &str,
    is_up: bool,
    palette_open: bool,
    menu_open: bool,
) -> bool {
    if palette_open || menu_open {
        return false;
    }
    let mut p = text.len().min(cursor_offset);
    while p > 0 && !text.is_char_boundary(p) {
        p -= 1;
    }
    let before = text.get(..p).unwrap_or("");
    let after = text.get(p..).unwrap_or("");
    if is_up {
        !before.contains('\n')
    } else {
        !after.contains('\n')
    }
}
