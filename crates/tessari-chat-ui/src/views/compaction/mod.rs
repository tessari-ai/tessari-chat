//! Chat compaction progress indicator, typed reports and occupancy estimation helpers.

use std::time::Duration;

use gpui::{
    div, px, AnimationExt as _, AnyElement, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::v_flex;
pub(crate) mod command_echo;
#[cfg(test)]
mod lock_scenarios;
#[cfg(test)]
mod meter_tests;
pub(crate) mod queue_row;
#[cfg(test)]
mod queue_row_tests;
mod task_row;
mod tasks;
#[cfg(test)]
mod tasks_pill_tests;
#[cfg(test)]
mod todo_counter_sync_tests;
mod todo_item_state;
#[cfg(test)]
mod todo_item_state_tests;
#[cfg(test)]
mod todo_popup_dismiss_tests;
use tessari_chat_types::ChatId;

use crate::theme::Theme;

/// Typed result of a compaction attempt: `applied=false` means genuinely not
/// applicable (too few messages to summarize), never a hidden provider failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompactChatReport {
    pub applied: bool,
    pub summary_chars: usize,
    pub kept_messages: usize,
    pub before_tokens_est: u64,
    pub after_tokens_est: u64,
}

/// Lifecycle of an automatic compaction so UI can animate progress and refresh
/// the context meter without waiting for another user turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompactionProgressEvent {
    Started {
        used_pct: u8,
        tokens_est: u64,
    },
    Completed {
        before_used_pct: u8,
        after_used_pct: u8,
        after_tokens_est: u64,
    },
    Failed {
        message: String,
    },
}

/// Script-aware approximate token count (Cyrillic ~2.5 chars/token, ASCII ~4),
/// matching the live-turn token estimator. Pure and deterministic.
pub fn estimate_context_tokens(text: &str) -> u64 {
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

/// Fallback estimate from the kept tail when a store report carries no estimate.
pub(crate) fn estimate_kept_chat_tokens(
    chats: &[tessari_chat_core::chats::Chat],
    chat_id: ChatId,
    keep_recent: usize,
) -> u64 {
    let Some(chat) = chats.iter().find(|c| c.id() == chat_id) else {
        return 0;
    };
    let messages = chat.messages();
    let start = messages.len().saturating_sub(keep_recent);
    messages[start..].iter().fold(0_u64, |acc, m| {
        acc.saturating_add(estimate_context_tokens(m.content()))
    })
}

/// Banner text for CompactHistory that distinguishes before/after compaction and
/// explains what actually reaches the model (earlier rows stay in the view).
pub(crate) fn compact_history_notice_label(used_pct: u8, before_pct: Option<u8>) -> String {
    match (before_pct, used_pct) {
        (Some(was), _) if was > 0 => format!(
            "Context compacted to ~{used_pct}% full (was {was}% full). Summary + recent messages go to model; earlier messages stay visible in chat."
        ),
        (_, 0) => "History compacted into a summary (/compact)".to_string(),
        (_, pct) => format!(
            "Context compacted to ~{pct}% full. Summary + recent messages go to model; earlier messages stay visible in chat."
        ),
    }
}

/// Indeterminate progress feedback opacity in [0.35, 1.0] (cosine breathing).
pub(crate) fn compaction_pulse_opacity(phase: f32) -> f32 {
    let t = (1.0 - (2.0 * std::f32::consts::PI * phase).cos()) * 0.5;
    0.35 + 0.65 * t
}

/// Monochrome Theme-token progress bar for manual and auto compaction.
/// Non-color feedback via label text + role/aria label; static fill under reduced motion.
pub(crate) fn compaction_progress_bar_element(
    running: bool,
    reduce_motion: bool,
    theme: &Theme,
) -> Option<AnyElement> {
    if !running {
        return None;
    }
    let t = theme.colors;
    let label = if reduce_motion {
        "Compacting context: summarizing older messages (static indicator)"
    } else {
        "Compacting context: summarizing older messages"
    };
    let track = div()
        .w_full()
        .h(px(4.0))
        .rounded(px(2.0))
        .bg(t.border)
        .overflow_hidden();

    let track = if reduce_motion {
        track.child(
            div()
                .h_full()
                .w_full()
                .bg(t.accent)
                .debug_selector(|| "context-compact-progress-fill-static".to_string()),
        )
    } else {
        track.child(
            div()
                .h_full()
                .w_full()
                .bg(t.accent)
                .debug_selector(|| "context-compact-progress-fill".to_string())
                .with_animation(
                    SharedString::from("context-compact-pulse"),
                    gpui::Animation::new(Duration::from_millis(1400))
                        .repeat()
                        .with_max_fps(30.0),
                    |el, phase| el.opacity(compaction_pulse_opacity(phase)),
                ),
        )
    };

    Some(
        v_flex()
            .w_full()
            .gap(px(theme.space_2))
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(t.accent)
            .px_3()
            .py_2()
            .bg(t.surface_raised)
            .id("context-compact-progress")
            .role(Role::ProgressIndicator)
            .aria_label(label)
            .debug_selector(|| "context-compact-progress".to_string())
            .child(div().text_xs().text_color(t.text_primary).child(label))
            .child(track)
            .into_any_element(),
    )
}

pub(crate) use tasks::{tasks_popover_overlay, tasks_toggle_bar};

/// Pure banner label text for context occupancy/compaction states (never false 100% below 100%).
pub fn context_notice_label_text(
    used_pct: u8,
    action: crate::app_settings::ContextFillAction,
    before_pct: Option<u8>,
) -> String {
    match action {
        crate::app_settings::ContextFillAction::ExpandWindow
        | crate::app_settings::ContextFillAction::NotifyOnly => {
            format!("Context is {used_pct}% full")
        }
        crate::app_settings::ContextFillAction::CompactHistory => {
            compact_history_notice_label(used_pct, before_pct)
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod pure_tests {
    use super::*;

    #[test]
    fn pulse_opacity_stays_bounded_and_breathes() {
        assert!((compaction_pulse_opacity(0.0) - 0.35).abs() < 1e-5);
        assert!((compaction_pulse_opacity(0.5) - 1.0).abs() < 1e-5);
        assert!(compaction_pulse_opacity(0.25) > compaction_pulse_opacity(0.0));
    }

    #[test]
    fn notice_label_explains_kept_history_and_prior_fill() {
        let label = compact_history_notice_label(12, Some(94));
        assert!(label.contains("~12%"), "{label}");
        assert!(label.contains("was 94%"), "{label}");
        assert!(label.contains("stay visible"), "{label}");
    }

    #[test]
    fn stale_chat_tasks_load_updates_cache_not_current_chat() {
        use crate::app::{AppState, Message, TaskItem};
        use tessari_chat_types::ChatId;

        let id_a = ChatId::new();
        let id_b = ChatId::new();
        let mut st = AppState {
            current: Some(id_b),
            chat_tasks: vec![TaskItem {
                content: "current-b".into(),
                done: false,
            }],
            ..Default::default()
        };
        st.update(Message::ChatTasksLoaded {
            chat_id: id_a,
            tasks: vec![TaskItem {
                content: "other-a".into(),
                done: true,
            }],
            load_epoch: 0,
        });
        assert_eq!(
            st.chat_tasks[0].content, "current-b",
            "stale load for chat A must not overwrite visible chat B tasks"
        );
        assert_eq!(
            st.tasks_by_chat.get(&id_a).map(|v| v[0].content.as_str()),
            Some("other-a")
        );

        st.update(Message::ChatTasksLoaded {
            chat_id: id_b,
            tasks: vec![TaskItem {
                content: "fresh-b".into(),
                done: true,
            }],
            load_epoch: 0,
        });
        assert_eq!(st.chat_tasks[0].content, "fresh-b");
    }

    #[test]
    fn token_estimator_counts_cyrillic_denser_than_ascii() {
        let ru = estimate_context_tokens(&"привет ".repeat(20));
        let en = estimate_context_tokens(&"hello ".repeat(20));
        assert!(
            ru > en,
            "cyrillic {ru} should exceed ascii {en} per 6 chars"
        );
    }
}
