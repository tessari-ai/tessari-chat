//! Pure live-turn `TurnBlock` builder, draft metrics and token estimation helpers.

use tessari_chat_types::MessageId;

use super::{CallStatus, ToolCallItem, TurnBlock};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveSegment {
    Thinking {
        id: MessageId,
        text: String,
    },
    Text {
        id: MessageId,
        text: String,
    },
    Tools {
        anchor: MessageId,
        calls: Vec<ToolCallItem>,
    },
}

/// Live turn body font size in px (user verbatim choice: 12px when 14px before).
pub(crate) fn chat_body_font_size_px() -> f32 {
    12.0
}

/// Script-aware approximate token count (Cyrillic ~2.5 chars/token, ASCII ~4).
/// Pure function of the full string so estimates never depend on chunking.
pub(crate) fn estimate_tokens(text: &str) -> u64 {
    let mut dense: u64 = 0;
    let mut plain: u64 = 0;
    for ch in text.chars() {
        let code = u32::from(ch);
        let is_cyrillic = (0x0400..=0x052F).contains(&code);
        if is_cyrillic || (!ch.is_ascii() && ch.is_alphanumeric()) {
            dense = dense.saturating_add(1);
        } else {
            plain = plain.saturating_add(1);
        }
    }
    (dense.saturating_mul(2).saturating_add(4) / 5).saturating_add((plain.saturating_add(3)) / 4)
}

/// Draft size metrics only for body tools (write/edit) with real bytes; never `0 KB`.
pub(crate) fn draft_size_label(name: &str, bytes: u64, lines: u64) -> Option<String> {
    if !matches!(name, "write" | "write_file" | "edit" | "edit_file") || bytes == 0 {
        return None;
    }
    let size = tessari_chat_core::engines::tool_draft::format_draft_size(bytes);
    if lines > 1 {
        Some(format!("{size} \u{b7} {lines} lines"))
    } else {
        Some(size)
    }
}

/// Left-compacts long file paths so the filename always stays visible.
pub(crate) fn compact_target_label(raw: &str) -> String {
    const MAX_CHARS: usize = 64;
    let flat: String = raw.chars().filter(|c| *c != '\n' && *c != '\r').collect();
    let trimmed = flat.trim();
    if trimmed.chars().count() <= MAX_CHARS {
        return trimmed.to_string();
    }
    fn tail_chars(s: &str, max_n: usize) -> String {
        let rev: Vec<char> = s.chars().rev().take(max_n).collect();
        rev.into_iter().rev().collect()
    }
    if trimmed.contains('/') {
        let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
        if let Some(file) = segs.last() {
            let file_short = tail_chars(file, MAX_CHARS.saturating_sub(2));
            let candidate = match segs.iter().rev().nth(1) {
                Some(parent) if !parent.is_empty() => format!("\u{2026}/{parent}/{file_short}"),
                _ => format!("\u{2026}/{file_short}"),
            };
            if candidate.chars().count() <= MAX_CHARS {
                return candidate;
            }
            return format!("\u{2026}/{}", tail_chars(file, MAX_CHARS.saturating_sub(2)));
        }
    }
    format!(
        "\u{2026}{}",
        tail_chars(trimmed, MAX_CHARS.saturating_sub(1))
    )
}

/// Builds the live turn as the exact same `TurnBlock` tree as persisted history:
/// chronological Thinking/Text/ToolGroup, last group open by default, real call statuses.
pub(crate) fn build_live_turn_blocks(reply: &crate::app::StreamingReply) -> Vec<TurnBlock> {
    let mut blocks: Vec<TurnBlock> = Vec::new();
    for seg in &reply.live_segments {
        match seg {
            LiveSegment::Thinking { id, text } => {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    blocks.push(TurnBlock::Thinking {
                        message_id: *id,
                        text: text.clone(),
                    });
                }
            }
            LiveSegment::Text { id, text } => {
                let clean = super::strip_display_tool_markup(text);
                if !clean.is_empty() {
                    blocks.push(TurnBlock::Text {
                        message_id: *id,
                        text: clean,
                    });
                }
            }
            LiveSegment::Tools { anchor, calls } => {
                if !calls.is_empty() {
                    blocks.push(TurnBlock::ToolGroup(super::make_group(
                        *anchor,
                        calls.clone(),
                    )));
                }
            }
        }
    }

    if !reply.live_drafts.is_empty() {
        let items: Vec<ToolCallItem> = reply
            .live_drafts
            .iter()
            .map(|d| {
                let target = compact_target_label(&d.target);
                ToolCallItem {
                    key: format!("live-draft-{}", d.index),
                    result_message_id: None,
                    call_id: None,
                    verb: super::row_verb(&d.name),
                    name: d.name.clone(),
                    target,
                    status: CallStatus::Pending,
                    output: if matches!(d.name.as_str(), "write" | "write_file") {
                        d.tail.clone()
                    } else {
                        String::new()
                    },
                    size_label: draft_size_label(&d.name, d.bytes, d.lines),
                    arguments: String::new(),
                }
            })
            .collect();
        blocks.push(TurnBlock::ToolGroup(super::make_group(
            reply.draft_group_anchor,
            items,
        )));
    }

    let last_group = blocks
        .iter()
        .rposition(|b| matches!(b, TurnBlock::ToolGroup(_)));
    for (i, b) in blocks.iter_mut().enumerate() {
        if let TurnBlock::ToolGroup(g) = b {
            g.default_open = Some(i) == last_group;
        }
    }
    blocks
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod live_tests;
