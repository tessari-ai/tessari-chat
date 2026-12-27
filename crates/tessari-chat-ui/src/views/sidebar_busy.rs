//! Pure math and element builder for the sidebar working-chat two-color dot.

use std::time::Duration;

use gpui::{
    div, AnimationExt as _, AnyElement, Hsla, InteractiveElement, IntoElement, Rgba, SharedString,
    Styled,
};
use tessari_chat_types::ChatId;

use crate::theme::Theme;

/// Cosine breathing factor in [0, 1]: 0 at phase 0 and 1, 1 at phase 0.5.
pub(crate) fn busy_dot_blend(phase: f32) -> f32 {
    (1.0 - (2.0 * std::f32::consts::PI * phase).cos()) * 0.5
}

/// RGB blend between the two busy indicator colors at cycle phase `phase`.
pub(crate) fn busy_dot_color(phase: f32, first: Hsla, second: Hsla) -> Hsla {
    let t = busy_dot_blend(phase).clamp(0.0, 1.0);
    let a: Rgba = first.into();
    let b: Rgba = second.into();
    Rgba {
        r: a.r + (b.r - a.r) * t,
        g: a.g + (b.g - a.g) * t,
        b: a.b + (b.b - a.b) * t,
        a: a.a + (b.a - a.a) * t,
    }
    .into()
}

/// True only for the chat that owns the currently running turn.
pub(crate) fn sidebar_chat_is_busy(active_turn_chat: Option<ChatId>, chat_id: ChatId) -> bool {
    active_turn_chat == Some(chat_id)
}

/// Builds the 8px working dot for `chat_id` when `active`; `None` when idle so
/// non-working rows keep their exact layout. Static color under reduced motion.
pub(crate) fn sidebar_busy_dot_element(
    active: bool,
    reduce_motion: bool,
    chat_id: ChatId,
    theme: &Theme,
) -> Option<AnyElement> {
    if !active {
        return None;
    }
    let base_dot = div().size(gpui::px(8.0)).rounded_full().flex_none();
    if reduce_motion {
        return Some(
            base_dot
                .debug_selector(move || format!("chat-busy-static-{chat_id}"))
                .bg(theme.colors.accent)
                .into_any_element(),
        );
    }
    let first = theme.colors.accent;
    let second = theme.colors.warning;
    Some(
        base_dot
            .debug_selector(move || format!("chat-busy-{chat_id}"))
            .with_animation(
                SharedString::from(format!("sidebar-busy-dot-{chat_id}")),
                gpui::Animation::new(Duration::from_millis(1200))
                    .repeat()
                    .with_max_fps(30.0),
                move |el, phase| el.bg(busy_dot_color(phase, first, second)),
            )
            .into_any_element(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_busy_dot_blend_endpoints_and_midpoint_reach_both_colors() {
        assert!(busy_dot_blend(0.0).abs() < 1e-5);
        assert!((busy_dot_blend(0.5) - 1.0).abs() < 1e-5);
        assert!(busy_dot_blend(1.0).abs() < 1e-5);
        assert!(busy_dot_blend(0.25) < busy_dot_blend(0.4));
    }

    #[test]
    fn test_busy_dot_color_hits_first_at_ends_and_second_at_half() {
        let first = gpui::rgb(0x112233).into();
        let second = gpui::rgb(0xeeddcc).into();
        let a: Rgba = busy_dot_color(0.0, first, second).into();
        let mid: Rgba = busy_dot_color(0.5, first, second).into();
        let b: Rgba = busy_dot_color(1.0, first, second).into();
        assert!((a.r - 0x11 as f32 / 255.0).abs() < 1e-3);
        assert!((b.r - 0x11 as f32 / 255.0).abs() < 1e-3);
        assert!((mid.r - 0xee as f32 / 255.0).abs() < 1e-3);
        assert!((mid.g - 0xdd as f32 / 255.0).abs() < 1e-3);
    }

    #[test]
    fn test_sidebar_chat_is_busy_only_for_active_turn_chat() {
        let a = ChatId::new();
        let b = ChatId::new();
        assert!(!sidebar_chat_is_busy(None, a));
        assert!(sidebar_chat_is_busy(Some(a), a));
        assert!(!sidebar_chat_is_busy(Some(a), b));
    }
}
