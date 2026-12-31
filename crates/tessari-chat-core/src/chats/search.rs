//! Pure full-text message search planner with UTF-8 safe ranked snippets.

use super::Role;
use tessari_chat_types::{ChatId, MessageId};

/// Surrounding context radius (in Unicode scalar values) around first match.
pub const SNIPPET_RADIUS_CHARS: usize = 48;

/// Input message document to search.
#[derive(Debug, Clone, Copy)]
pub struct SearchDoc<'a> {
    pub chat_id: ChatId,
    pub message_id: MessageId,
    pub role: Role,
    pub text: &'a str,
}

/// Ranked search result with delimited snippet and match count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub chat_id: ChatId,
    pub message_id: MessageId,
    pub role: Role,
    pub snippet: String,
    pub match_count: usize,
    pub score: usize,
}

/// Searches documents for `query` case-insensitively and returns ranked hits.
///
/// Lowercase mapping records the source character index for every byte of the
/// lowercased buffer, so matches never slice original UTF-8 mid-character even
/// when a character expands during lowercasing. `query` is trimmed.
pub fn search_messages(query: &str, docs: &[SearchDoc<'_>]) -> Vec<SearchHit> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let q_lower = trimmed.to_lowercase();
    let mut hits = Vec::new();

    for doc in docs {
        let char_vec: Vec<char> = doc.text.chars().collect();
        let n_chars = char_vec.len();
        let mut lower_buf = String::new();
        let mut low_to_char: Vec<usize> = Vec::new();
        for (ci, ch) in char_vec.iter().enumerate() {
            for lch in ch.to_lowercase() {
                let lb = lch.len_utf8();
                for _ in 0..lb {
                    low_to_char.push(ci);
                }
                lower_buf.push(lch);
            }
        }
        low_to_char.push(n_chars);

        let mut char_spans: Vec<(usize, usize)> = Vec::new();
        for (b0, matched) in lower_buf.match_indices(q_lower.as_str()) {
            let b1 = b0.saturating_add(matched.len());
            let cs = low_to_char.get(b0).copied().unwrap_or(n_chars);
            let ce = low_to_char.get(b1).copied().unwrap_or(n_chars);
            if ce > cs {
                char_spans.push((cs, ce));
            }
        }
        if char_spans.is_empty() {
            continue;
        }

        let match_count = char_spans.len();
        let first_char = char_spans.first().map(|(cs, _)| *cs).unwrap_or(0);
        let first_end = char_spans.first().map(|(_, ce)| *ce).unwrap_or(first_char);
        let ws = first_char.saturating_sub(SNIPPET_RADIUS_CHARS);
        let we = first_end.saturating_add(SNIPPET_RADIUS_CHARS).min(n_chars);

        let mut snippet = String::new();
        if ws > 0 {
            snippet.push('…');
        }
        let mut cursor = ws;
        for &(cs, ce) in &char_spans {
            if cs < ws || cs < cursor || ce > we {
                continue;
            }
            for &c in char_vec.get(cursor..cs).unwrap_or(&[]) {
                snippet.push(c);
            }
            snippet.push('«');
            for &c in char_vec.get(cs..ce).unwrap_or(&[]) {
                snippet.push(c);
            }
            snippet.push('»');
            cursor = ce;
        }
        for &c in char_vec.get(cursor..we).unwrap_or(&[]) {
            snippet.push(c);
        }
        if we < n_chars {
            snippet.push('…');
        }

        let score = match_count
            .saturating_mul(1_000_000)
            .saturating_sub(first_char.min(999_999));
        hits.push(SearchHit {
            chat_id: doc.chat_id,
            message_id: doc.message_id,
            role: doc.role,
            snippet,
            match_count,
            score,
        });
    }

    hits.sort_by(|a, b| b.score.cmp(&a.score).then(a.message_id.cmp(&b.message_id)));
    hits
}
