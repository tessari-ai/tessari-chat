//! RootView bridge for duration tracker sync and header badges (C19).

use std::time::Duration;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString, Styled,
};
use tessari_chat_types::MessageId;

use super::{monotonic_ms, thinking_track_key, tool_track_key};
use crate::theme::Theme;
use crate::views::RootView;

fn badge_element(sel: String, text: String, theme: &Theme) -> AnyElement {
    gpui::div()
        .id(SharedString::from(sel.clone()))
        .debug_selector(move || sel)
        .text_size(gpui::px(crate::views::chat_typography::tool_detail_px()))
        .text_color(theme.colors.text_secondary)
        .child(text)
        .into_any_element()
}

impl RootView {
    pub(crate) fn sync_duration_tracker(&mut self, cx: &mut Context<RootView>) {
        let now_ms = monotonic_ms();
        let mut pairs: Vec<(String, bool)> = Vec::new();
        if let Some(r) = self.state.streaming.as_ref() {
            let last_thinking_id = match r.live_segments.last() {
                Some(crate::tool_blocks::live::LiveSegment::Thinking { id, .. }) => Some(*id),
                _ => None,
            };
            for seg in &r.live_segments {
                match seg {
                    crate::tool_blocks::live::LiveSegment::Thinking { id, .. } => {
                        if last_thinking_id.as_ref() == Some(id) {
                            pairs.push((thinking_track_key(*id), true));
                        }
                    }
                    crate::tool_blocks::live::LiveSegment::Tools { calls, .. } => {
                        for c in calls {
                            if c.status == crate::tool_blocks::CallStatus::Pending {
                                pairs.push((tool_track_key(&c.key), true));
                            }
                        }
                    }
                    crate::tool_blocks::live::LiveSegment::Text { .. } => {}
                }
            }
        }
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        pairs.dedup_by(|a, b| a.0 == b.0);

        self.duration_tracker.observe_items(&pairs, now_ms);
        let any_running = self.duration_tracker.timer_active();
        self.timer_lifecycle.sync(any_running);

        if any_running && !self.duration_timer_task_active {
            self.duration_timer_task_active = true;
            self.duration_task_gen = self.duration_task_gen.saturating_add(1);
            let gen = self.duration_task_gen;
            cx.spawn(async move |this, cx| loop {
                cx.background_executor().timer(Duration::from_secs(1)).await;
                let cont = this.update(&mut *cx, |this, cx| {
                    if this.duration_task_gen != gen {
                        return false;
                    }
                    this.sync_duration_tracker(cx);
                    if !this.duration_tracker.timer_active() {
                        this.duration_timer_task_active = false;
                        cx.notify();
                        return false;
                    }
                    cx.notify();
                    true
                });
                if cont.ok() != Some(true) {
                    break;
                }
            })
            .detach();
        } else if !any_running {
            self.duration_timer_task_active = false;
        }
    }

    pub(crate) fn tool_duration_badge(&self, tool_key: &str, theme: &Theme) -> Option<AnyElement> {
        let text = self
            .duration_tracker
            .badge_text(&tool_track_key(tool_key), monotonic_ms())?;
        Some(badge_element(
            format!("duration-badge-{tool_key}"),
            text,
            theme,
        ))
    }

    pub(crate) fn thinking_duration_badge(
        &self,
        message_id: MessageId,
        theme: &Theme,
    ) -> Option<AnyElement> {
        let text = self
            .duration_tracker
            .badge_text(&thinking_track_key(message_id), monotonic_ms())?;
        Some(badge_element(
            format!("duration-badge-thinking-{message_id}"),
            text,
            theme,
        ))
    }
}
