//! Pure math and active-only predicate for the live `Thinking` color pulse.

use gpui::{
    div, px, AnimationExt as _, AnyElement, FontWeight, Hsla, InteractiveElement, IntoElement,
    ParentElement, Rgba, Styled,
};
use tessari_chat_types::MessageId;

use crate::app::StreamingReply;
use crate::theme::Theme;

fn thinking_base_label(theme: &Theme) -> gpui::Div {
    div()
        .debug_selector(|| "thinking-label-text".to_string())
        .text_size(px(crate::views::chat_typography::tool_summary_px()))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.colors.text_secondary)
        .child("Thinking")
}

/// Renders the Thinking header label; only the active block pulses when reduced motion is off.
pub(crate) fn thinking_label_element(
    active: bool,
    reduce_motion: bool,
    message_id: MessageId,
    theme: &Theme,
) -> AnyElement {
    if !active || reduce_motion {
        return thinking_base_label(theme).into_any_element();
    }
    let base = theme.colors.text_secondary;
    let peak = theme.colors.error;
    thinking_base_label(theme)
        .debug_selector(|| "thinking-live-pulse".to_string())
        .with_animation(
            gpui::SharedString::from(format!("thinking-pulse-{message_id}")),
            gpui::Animation::new(std::time::Duration::from_millis(1600))
                .repeat()
                .with_max_fps(30.0),
            move |el, phase| el.text_color(thinking_pulse_color(phase, base, peak)),
        )
        .into_any_element()
}

/// Smooth cosine breathing factor in [0,1]: 0 at phase 0 and 1, 1 at phase 0.5.
pub(crate) fn thinking_pulse_blend(phase: f32) -> f32 {
    (1.0 - (2.0 * std::f32::consts::PI * phase).cos()) * 0.5
}

/// Blends base text color toward red peak by the cosine breathing factor (RGB lerp).
pub(crate) fn thinking_pulse_color(phase: f32, base: Hsla, peak: Hsla) -> Hsla {
    let t = thinking_pulse_blend(phase).clamp(0.0, 1.0);
    let a: Rgba = base.into();
    let b: Rgba = peak.into();
    Rgba {
        r: a.r + (b.r - a.r) * t,
        g: a.g + (b.g - a.g) * t,
        b: a.b + (b.b - a.b) * t,
        a: a.a + (b.a - a.a) * t,
    }
    .into()
}

/// Only the last live Thinking segment while generation is actively producing reasoning.
pub(crate) fn is_active_thinking(
    thinking_id: MessageId,
    streaming: Option<&StreamingReply>,
) -> bool {
    let Some(reply) = streaming else {
        return false;
    };
    if reply.first_token_millis.is_none() {
        return false;
    }
    matches!(
        reply.live_segments.last(),
        Some(crate::tool_blocks::live::LiveSegment::Thinking { id, .. }) if *id == thinking_id
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{AppState, Message};
    use crate::theme::Theme;

    #[test]
    fn thinking_pulse_blend_is_smooth_breathing_between_zero_and_one() {
        assert!(thinking_pulse_blend(0.0).abs() < 1e-5);
        assert!((thinking_pulse_blend(0.5) - 1.0).abs() < 1e-5);
        assert!(thinking_pulse_blend(1.0).abs() < 1e-5);
        assert!(thinking_pulse_blend(0.125) < thinking_pulse_blend(0.25));
        assert!(thinking_pulse_blend(0.25) < thinking_pulse_blend(0.375));
    }

    #[test]
    fn thinking_pulse_color_hits_base_and_red_peak() {
        let base = Theme::dark().colors.text_secondary;
        let peak = Theme::dark().colors.error;
        let r0: Rgba = thinking_pulse_color(0.0, base, peak).into();
        let rb: Rgba = base.into();
        let rp: Rgba = peak.into();
        let r_half: Rgba = thinking_pulse_color(0.5, base, peak).into();
        assert!((r0.r - rb.r).abs() < 1e-4 && (r0.g - rb.g).abs() < 1e-4);
        assert!(
            (r_half.r - rp.r).abs() < 1e-4 && (r_half.g - rp.g).abs() < 1e-4,
            "phase 0.5 must reach red peak"
        );
        assert!(r_half.r > r0.r, "red channel rises toward peak");
    }

    fn last_thinking_id(state: &AppState) -> Option<MessageId> {
        state.streaming.as_ref().and_then(|r| {
            r.live_segments.last().and_then(|seg| match seg {
                crate::tool_blocks::live::LiveSegment::Thinking { id, .. } => Some(*id),
                _ => None,
            })
        })
    }

    #[test]
    fn active_thinking_only_while_that_thinking_segment_is_being_written() {
        let mut state = AppState::default();
        state.update(Message::ReplyStarted);
        state.update(Message::ReplyReasoning {
            delta: "first thought".into(),
        });
        let Some(id1) = last_thinking_id(&state) else {
            panic!("expected first thinking segment");
        };
        assert!(
            is_active_thinking(id1, state.streaming.as_ref()),
            "first live thinking active"
        );

        state.update(Message::ReplyToken {
            delta: "now answering".into(),
        });
        assert!(
            !is_active_thinking(id1, state.streaming.as_ref()),
            "stops when text starts"
        );
        assert!(!is_active_thinking(id1, None), "stops when stream finished");

        state.update(Message::ReplyReasoning {
            delta: "second thought".into(),
        });
        let Some(id2) = last_thinking_id(&state) else {
            panic!("expected second thinking segment");
        };
        assert_ne!(id1, id2, "new thinking segment has new id");
        assert!(
            !is_active_thinking(id1, state.streaming.as_ref()),
            "old thinking never reactivates"
        );
        assert!(
            is_active_thinking(id2, state.streaming.as_ref()),
            "second thinking active"
        );

        if let Some(r) = state.streaming.as_mut() {
            r.first_token_millis = None;
        }
        assert!(
            !is_active_thinking(id2, state.streaming.as_ref()),
            "tool-wait pause is not active thinking"
        );
    }
}
