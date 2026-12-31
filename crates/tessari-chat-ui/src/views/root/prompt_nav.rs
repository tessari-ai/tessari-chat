//! Prompt history recall methods on `RootView` (`C29` / `CH-1`).

use tessari_chat_core::chats::history::history_nav_allowed;

use crate::views::RootView;

impl RootView {
    /// Records a user prompt into composer history (deduplicating consecutive identical).
    pub fn record_prompt_for_history(&mut self, text: &str) {
        self.prompt_history.record(text);
    }

    /// Attempts previous-history recall (`Up`); returns true only when text was replaced.
    pub fn history_recall_prev(
        &mut self,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> bool {
        let cur = self.composer.read(cx).value().to_string();
        let pos = self.composer.read(cx).cursor();
        if !history_nav_allowed(
            pos,
            &cur,
            true,
            self.palette_open,
            self.state.composer_menu.is_some(),
        ) {
            return false;
        }
        if let Some(text) = self.prompt_history.move_prev(&cur) {
            self.composer
                .update(cx, |input, cx| input.set_value(text, window, cx));
            let now = self.composer.read(cx).value().to_string();
            self.dispatch(crate::app::Message::DraftChanged(now), cx);
            return true;
        }
        false
    }

    /// Attempts next-history recall (`Down`); returns true only when text was replaced.
    pub fn history_recall_next(
        &mut self,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> bool {
        let cur = self.composer.read(cx).value().to_string();
        let pos = self.composer.read(cx).cursor();
        if !history_nav_allowed(
            pos,
            &cur,
            false,
            self.palette_open,
            self.state.composer_menu.is_some(),
        ) {
            return false;
        }
        if let Some(text) = self.prompt_history.move_next(&cur) {
            self.composer
                .update(cx, |input, cx| input.set_value(text, window, cx));
            let now = self.composer.read(cx).value().to_string();
            self.dispatch(crate::app::Message::DraftChanged(now), cx);
            return true;
        }
        false
    }
}
