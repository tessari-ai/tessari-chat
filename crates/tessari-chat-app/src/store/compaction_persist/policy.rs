//! Pure context-threshold and token-estimation policy helpers for compaction.

use tessari_chat_core::chats::ChatMessage;
use tessari_chat_core::engines::ToolSpec;
use tessari_chat_ui::estimate_context_tokens;

pub(crate) fn estimate_messages_tokens(messages: &[ChatMessage]) -> u64 {
    messages.iter().fold(0_u64, |acc, m| {
        acc.saturating_add(estimate_context_tokens(m.content()))
    })
}

pub(crate) fn estimate_tools_tokens(tools: &[ToolSpec]) -> u64 {
    tools.iter().fold(0_u64, |acc, t| {
        acc.saturating_add(estimate_context_tokens(&t.name))
            .saturating_add(estimate_context_tokens(&t.description))
            .saturating_add(estimate_context_tokens(&t.parameters_json))
    })
}

/// Missing or zero provider usage is never treated as "context is empty":
/// use provider count when positive, never below estimated prompt tokens
/// (estimated MUST cover only current model-visible rows, never old DB rows).
pub(crate) fn effective_prompt_tokens(reported: u64, estimated: u64) -> u64 {
    if reported > 0 {
        reported.max(estimated)
    } else {
        estimated
    }
}

/// Calibrates `estimate_context_tokens` output to real BPE counts for tool/code
/// context. Measured on 712 real spilled tool outputs (Qwen BPE reference):
/// `estimate(pruned) / real_bpe(pruned) = 0.801`, so multiply by 5/4 (~1.25).
pub(crate) fn calibrated_token_estimate(raw_estimate: u64) -> u64 {
    raw_estimate.saturating_mul(5) / 4
}

/// Model-visible history view after a compaction checkpoint: summary note first,
/// then only messages at or after `keep_from`. Single source for token estimates.
pub(crate) fn history_after_compaction(
    messages: &[tessari_chat_core::chats::ChatMessage],
    compaction: Option<&crate::store::Compaction>,
    chat_id: tessari_chat_types::ChatId,
) -> Vec<tessari_chat_core::chats::ChatMessage> {
    let mut out: Vec<tessari_chat_core::chats::ChatMessage> = match compaction {
        Some(c) => messages
            .iter()
            .filter(|m| m.created_at() >= c.keep_from)
            .cloned()
            .collect(),
        None => messages.to_vec(),
    };
    if let Some(c) = compaction {
        if let Ok(note) = tessari_chat_core::chats::ChatMessage::new(
            tessari_chat_types::MessageId::new(),
            chat_id,
            tessari_chat_core::chats::Role::System,
            format!("Summary of the earlier conversation: {}", c.summary),
            std::time::SystemTime::now(),
        ) {
            out.insert(0, note);
        }
    }
    out
}

pub(crate) fn context_used_pct(tokens: u64, window: u64) -> u8 {
    if window == 0 {
        return 0;
    }
    let pct = u128::from(tokens)
        .saturating_mul(100)
        .checked_div(u128::from(window))
        .unwrap_or(0)
        .min(100);
    u8::try_from(pct).unwrap_or(100)
}

/// Returns `(triggered, used_pct)`: triggers when remaining context drops to
/// `threshold_pct_remaining` (e.g. 20% left = trigger at 80% full).
pub(crate) fn threshold_triggered(
    used_tokens: u64,
    window: u64,
    threshold_pct_remaining: u8,
) -> (bool, u8) {
    if window == 0 {
        return (false, 0);
    }
    let used_pct = context_used_pct(used_tokens, window);
    let threshold = threshold_pct_remaining.min(90);
    (used_pct >= 100_u8.saturating_sub(threshold), used_pct)
}

/// Resolves summary request model id from active engine label (last ` / ` segment),
/// falling back to store fallback model label — never the chat title.
pub(crate) fn resolve_summary_model(active_label: &str, fallback_label: &str) -> String {
    let label = active_label.trim();
    let candidate = if label.is_empty() {
        fallback_label.trim()
    } else {
        label.rsplit(" / ").next().unwrap_or(label).trim()
    };
    if candidate.is_empty() {
        "summary-model".to_string()
    } else {
        candidate.to_string()
    }
}

/// Records provider prompt_tokens into per-turn tracker: zero/unreported frames never erase a real report.
pub(crate) fn record_reported_prompt_tokens(current: &mut u64, reported: u64) {
    if reported > 0 {
        *current = reported;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_reported_usage_uses_estimate_and_positive_uses_max() {
        assert_eq!(effective_prompt_tokens(0, 4_200), 4_200);
        assert_eq!(effective_prompt_tokens(1_000, 4_200), 4_200);
        assert_eq!(effective_prompt_tokens(9_000, 4_200), 9_000);
    }

    #[test]
    fn history_after_compaction_drops_old_rows_and_calibrated_estimate_scales() {
        use std::time::{Duration, UNIX_EPOCH};
        let base = UNIX_EPOCH + Duration::from_secs(10_000);
        let mut msgs = Vec::new();
        for i in 0..4u64 {
            let m = tessari_chat_core::chats::ChatMessage::new(
                tessari_chat_types::MessageId::new(),
                tessari_chat_types::ChatId::new(),
                tessari_chat_core::chats::Role::User,
                format!("row-{i}"),
                base + Duration::from_millis(i * 10),
            )
            .unwrap_or_else(|e| panic!("msg: {e}"));
            msgs.push(m);
        }
        let cid = msgs[0].chat_id();
        let comp = crate::store::Compaction {
            summary: "SUM".to_string(),
            keep_from: base + Duration::from_millis(20),
        };
        let view = history_after_compaction(&msgs, Some(&comp), cid);
        assert_eq!(view.len(), 3, "summary + 2 kept rows");
        assert!(view[0]
            .content()
            .contains("Summary of the earlier conversation: SUM"));
        assert_eq!(view[1].content(), "row-2");
        assert_eq!(view[2].content(), "row-3");
        assert_eq!(calibrated_token_estimate(4_000), 5_000);
    }

    #[test]
    fn threshold_20_percent_remaining_triggers_at_80_percent_full() {
        assert_eq!(threshold_triggered(1_599, 2_000, 20), (false, 79));
        assert_eq!(threshold_triggered(1_600, 2_000, 20), (true, 80));
        assert_eq!(threshold_triggered(1_000, 0, 20), (false, 0));
    }

    #[test]
    fn summary_model_never_chat_title_and_strips_provider_prefix() {
        assert_eq!(
            resolve_summary_model("Kimi (Subscription) / k3.2-flash", "fallback"),
            "k3.2-flash"
        );
        assert_eq!(resolve_summary_model("", "pg6-scripted"), "pg6-scripted");
    }
}
