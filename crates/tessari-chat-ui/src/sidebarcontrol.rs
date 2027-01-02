//! Pure sidebar UI effect model and foreground-only application for model tools (`C18` `T-24`).

use tessari_chat_types::ChatId;

use crate::app::Message;
use crate::app_settings::clamp_sidebar_width_bounds;

/// Typed UI panel effect produced from validated model tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiPanelAction {
    /// Show/expand left sidebar.
    Show,
    /// Hide/collapse left sidebar to rail.
    Hide,
    /// Toggle left sidebar collapsed state.
    Toggle,
    /// Set left sidebar width in logical pixels.
    SetWidth(u16),
}

/// Pure foreground guard: only the currently foreground `chat_id` may mutate visible sidebar state.
pub fn foreground_allowed(current_chat: Option<ChatId>, source_chat_id: ChatId) -> bool {
    current_chat == Some(source_chat_id)
}

/// Pure sidebar visibility/width transition for one `UiPanelAction`.
pub fn transition_sidebar_visibility_width(
    collapsed: bool,
    width_px: f32,
    action: UiPanelAction,
) -> (bool, f32) {
    match action {
        UiPanelAction::Show => (false, width_px),
        UiPanelAction::Hide => (true, width_px),
        UiPanelAction::Toggle => (!collapsed, width_px),
        UiPanelAction::SetWidth(px) => (collapsed, clamp_sidebar_width_bounds(f32::from(px))),
    }
}

impl crate::views::RootView {
    /// Applies a typed `UiPanelAction` only when `source_chat_id` is the foreground chat.
    pub fn apply_ui_panel_action_for_chat(
        &mut self,
        source_chat_id: ChatId,
        action: UiPanelAction,
        cx: &mut gpui::Context<Self>,
    ) -> Result<(), String> {
        if !foreground_allowed(self.state.current, source_chat_id) {
            return Err(
                "sidebar_control refused: source chat is not the foreground chat".to_string(),
            );
        }
        let (cur_c, cur_w) = (self.state.sidebar_collapsed, self.sidebar_width_px());
        let (next_c, next_w) = transition_sidebar_visibility_width(cur_c, cur_w, action);
        if next_c != cur_c {
            self.dispatch(Message::SetSidebarCollapsed(next_c), cx);
        }
        if (next_w - cur_w).abs() > f32::EPSILON {
            self.commit_sidebar_width_value(next_w, cx);
        }
        cx.notify();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{foreground_allowed, transition_sidebar_visibility_width, UiPanelAction};
    use tessari_chat_types::ChatId;

    #[test]
    fn sidebarcontrol_pure_transition_and_foreground_guard() {
        assert_eq!(
            transition_sidebar_visibility_width(true, 300.0, UiPanelAction::Show),
            (false, 300.0),
            "pure show transition must expand without changing width"
        );
        assert_eq!(
            transition_sidebar_visibility_width(false, 300.0, UiPanelAction::Hide),
            (true, 300.0),
            "pure hide transition must collapse without changing width"
        );
        assert_eq!(
            transition_sidebar_visibility_width(false, 300.0, UiPanelAction::Toggle),
            (true, 300.0),
            "pure toggle on expanded must collapse"
        );
        assert_eq!(
            transition_sidebar_visibility_width(true, 300.0, UiPanelAction::Toggle),
            (false, 300.0),
            "pure toggle on collapsed must expand"
        );
        assert_eq!(
            transition_sidebar_visibility_width(true, 300.0, UiPanelAction::SetWidth(350)),
            (true, 350.0),
            "pure set_width must set width without flipping visibility"
        );
        assert_eq!(
            transition_sidebar_visibility_width(false, 300.0, UiPanelAction::SetWidth(999)),
            (false, 480.0)
        );
        assert_eq!(
            transition_sidebar_visibility_width(false, 300.0, UiPanelAction::SetWidth(10)),
            (false, 220.0)
        );

        let a = ChatId::new();
        let b = ChatId::new();
        assert!(
            foreground_allowed(Some(a), a),
            "foreground guard must allow matching chat id"
        );
        assert!(
            !foreground_allowed(Some(a), b),
            "foreground guard must reject non-foreground chat id"
        );
        assert!(
            !foreground_allowed(None, a),
            "foreground guard must reject when no foreground chat exists"
        );
    }
}
