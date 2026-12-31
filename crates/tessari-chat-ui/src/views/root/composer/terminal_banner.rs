//! Terminal chat lock banner, reason text and RootView lock state bridge.

use gpui::{
    div, px, InteractiveElement, IntoElement, ParentElement, Role, StatefulInteractiveElement,
    Styled,
};
use gpui_component::h_flex;

use super::RootView;
use crate::app::Message;

/// Visible lock banner text naming terminal reason and remedy.
pub(crate) fn terminal_lock_banner_text(reason: &str) -> String {
    format!("Chat finished or overflowed — locked: {reason}. Start a new chat to continue.")
}

impl RootView {
    pub(crate) fn is_chat_terminal_locked(&self, chat_id: tessari_chat_types::ChatId) -> bool {
        self.state.terminal_overflow_by_chat.contains_key(&chat_id)
            || self.send_queue.is_terminal_locked(chat_id)
    }

    pub(crate) fn reload_terminal_lock_for_chat(
        &mut self,
        chat_id: tessari_chat_types::ChatId,
        cx: &mut gpui::Context<Self>,
    ) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            if let Ok(reason) = store.chat_terminal_lock_reason(chat_id).await {
                let _ = this.update(&mut *cx, |this, cx| {
                    this.dispatch(Message::TerminalChatLockState { chat_id, reason }, cx);
                });
            }
        })
        .detach();
    }

    pub(crate) fn render_terminal_lock_banner(
        &self,
        theme: &crate::theme::Theme,
        cx: &mut gpui::Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let reason = self.state.terminal_overflow_reason.as_ref()?;
        let text = terminal_lock_banner_text(reason);
        let t = theme.colors;
        Some(
            h_flex()
                .id("terminal-lock-banner-el")
                .debug_selector(|| "terminal-lock-banner".to_string())
                .w_full()
                .items_center()
                .justify_between()
                .gap(px(theme.space_2))
                .p_2()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.border)
                .bg(t.surface_raised)
                .child(div().text_xs().text_color(t.text_primary).child(text))
                .child(
                    div()
                        .id("terminal-lock-new-chat-el")
                        .debug_selector(|| "terminal-lock-new-chat".to_string())
                        .role(Role::Button)
                        .aria_label("Start new chat from terminal chat lock")
                        .cursor_pointer()
                        .px_2()
                        .py_1()
                        .rounded(px(theme.radius_interactive))
                        .bg(t.accent)
                        .text_color(t.text_on_accent)
                        .text_xs()
                        .child("New chat")
                        .on_click(cx.listener(|this, event, window, cx| {
                            this.new_chat(event, window, cx);
                        })),
                )
                .into_any_element(),
        )
    }
}
