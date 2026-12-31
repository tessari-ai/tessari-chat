//! Pure paste-block model (C17): large pastes become compact numbered tokens; send restores exact text.

/// Default documented threshold: >= 2000 characters OR >= 20 lines.
pub const PASTE_CHIP_CHAR_THRESHOLD: usize = 2000;
/// Default line threshold for large paste chip collapse.
pub const PASTE_CHIP_LINE_THRESHOLD: usize = 20;

/// One collapsed large paste block with stable 1-based `id` and exact original text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PasteBlock {
    pub id: u64,
    pub text: String,
}

/// Ordered paste blocks currently referenced by tokens inside composer draft text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PasteBlockModel {
    pub blocks: Vec<PasteBlock>,
    next_id: u64,
}

impl Default for PasteBlockModel {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            next_id: 1,
        }
    }
}

impl PasteBlockModel {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stable chip label `[Вставленный текст k]` (never renumbered on removal).
    pub fn label_for(id: u64) -> String {
        format!("[Вставленный текст {id}]")
    }

    pub fn is_large_paste(text: &str) -> bool {
        text.chars().count() >= PASTE_CHIP_CHAR_THRESHOLD
            || text.lines().count() >= PASTE_CHIP_LINE_THRESHOLD
    }

    fn add_block_inserted(
        &mut self,
        draft: &str,
        start_byte: usize,
        end_byte: usize,
        pasted: &str,
    ) -> (String, Option<u64>) {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.blocks.push(PasteBlock {
            id,
            text: pasted.to_string(),
        });
        let token = Self::label_for(id);
        let mut out =
            String::with_capacity(draft.len() - (end_byte - start_byte) + token.len() + 1);
        out.push_str(&draft[..start_byte]);
        out.push_str(&token);
        out.push_str(&draft[end_byte..]);
        (out, Some(id))
    }

    pub fn apply_insert(
        &mut self,
        draft: &str,
        char_insert_pos: usize,
        pasted: &str,
    ) -> (String, Option<u64>) {
        let byte_pos = draft
            .char_indices()
            .nth(char_insert_pos)
            .map(|(b, _)| b)
            .unwrap_or(draft.len());
        if !Self::is_large_paste(pasted) {
            let mut out = String::with_capacity(draft.len() + pasted.len());
            out.push_str(&draft[..byte_pos]);
            out.push_str(pasted);
            out.push_str(&draft[byte_pos..]);
            return (out, None);
        }
        self.add_block_inserted(draft, byte_pos, byte_pos, pasted)
    }

    pub fn insert_token_for_span(
        &mut self,
        current: &str,
        start_byte: usize,
        end_byte: usize,
        pasted: &str,
    ) -> (String, Option<u64>) {
        if !Self::is_large_paste(pasted) {
            return (current.to_string(), None);
        }
        let mut s = start_byte.min(current.len());
        let mut e = end_byte.min(current.len());
        while s > 0 && !current.is_char_boundary(s) {
            s -= 1;
        }
        while e < current.len() && !current.is_char_boundary(e) {
            e += 1;
        }
        if e < s {
            e = s;
        }
        self.add_block_inserted(current, s, e, pasted)
    }

    /// Single-pass token expansion (inserted block text is never re-scanned for tokens).
    pub fn expand_draft(&self, draft: &str) -> String {
        if self.blocks.is_empty() {
            return draft.to_string();
        }
        let mut out = String::with_capacity(draft.len());
        let mut pos = 0usize;
        while pos < draft.len() {
            let rest = &draft[pos..];
            let mut best: Option<(usize, usize, &PasteBlock)> = None;
            for b in &self.blocks {
                let tok = Self::label_for(b.id);
                if let Some(rel) = rest.find(&tok) {
                    let end_rel = rel + tok.len();
                    if best.map(|(bs, _, _)| rel < bs).unwrap_or(true) {
                        best = Some((rel, end_rel, b));
                    }
                }
            }
            match best {
                Some((rel, end_rel, b)) => {
                    out.push_str(&rest[..rel]);
                    out.push_str(&b.text);
                    pos += end_rel;
                }
                None => {
                    out.push_str(rest);
                    break;
                }
            }
        }
        out
    }

    pub fn remove_block(&mut self, id: u64, draft: &str) -> String {
        if !self.blocks.iter().any(|b| b.id == id) {
            return draft.to_string();
        }
        self.blocks.retain(|b| b.id != id);
        draft.replacen(&Self::label_for(id), "", 1)
    }

    pub fn expand_block_to_text(&mut self, id: u64, draft: &str) -> String {
        let pos = self.blocks.iter().position(|b| b.id == id);
        match pos {
            Some(i) => {
                let block = self.blocks.remove(i);
                draft.replacen(&Self::label_for(id), &block.text, 1)
            }
            None => draft.to_string(),
        }
    }

    pub fn preview_text(&self, id: u64) -> Option<&str> {
        self.blocks
            .iter()
            .find(|b| b.id == id)
            .map(|b| b.text.as_str())
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        self.next_id = 1;
    }
}

/// Computes exact byte range `(start, end)` in `next` of newly inserted text vs `prev`.
pub fn inserted_span(prev: &str, next: &str) -> (usize, usize) {
    let mut prefix = 0usize;
    for (a, b) in prev.chars().zip(next.chars()) {
        if a == b {
            prefix += a.len_utf8();
        } else {
            break;
        }
    }
    let prev_rest = &prev[prefix..];
    let next_rest = &next[prefix..];
    let mut suffix = 0usize;
    for (a, b) in prev_rest.chars().rev().zip(next_rest.chars().rev()) {
        if a == b {
            suffix += a.len_utf8();
        } else {
            break;
        }
    }
    (prefix, next.len() - suffix)
}
