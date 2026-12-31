//! Staged chat revert and per-chat draft stash methods on `RootView` (W8d).

use gpui::prelude::*;
use tessari_chat_types::{ChatId, MessageId};

use crate::views::RootView;

impl RootView {
    /// Stages a revert to `message_id` (non-destructive) and appends its prompt into composer.
    pub fn stage_revert_to_message(
        &mut self,
        message_id: MessageId,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> Result<(), String> {
        let chat_id = self
            .state
            .current
            .ok_or_else(|| "No active chat to revert".to_string())?;
        if self.state.streaming.is_some() || self.active_turn_chat.is_some() {
            return Err("Cannot revert while a reply is running".to_string());
        }
        let messages = self
            .state
            .chats
            .iter()
            .find(|c| c.id() == chat_id)
            .map(|c| c.messages().to_vec())
            .unwrap_or_default();
        let staged = self
            .revert_tracker
            .stage(chat_id, &messages, message_id)
            .map_err(|e| e.to_string())?;

        let q_ids: Vec<u64> = self
            .send_queue
            .items(chat_id)
            .into_iter()
            .map(|it| it.id)
            .collect();
        self.staged_revert_queue_ids.insert(chat_id, q_ids);

        let cur = self.composer.read(cx).value().to_string();
        let next = self.draft_stash.append_to_session_prompt(
            chat_id,
            &staged.restored_prompt,
            Some(cur.as_str()),
            true,
        );
        self.composer
            .update(cx, |input, cx| input.set_value(next, window, cx));
        let now_val = self.composer.read(cx).value().to_string();
        self.dispatch(crate::app::Message::DraftChanged(now_val), cx);
        cx.notify();
        Ok(())
    }

    /// Lossless unrevert: restores full original transcript and removes restored prompt segment.
    pub fn unrevert_current_chat(
        &mut self,
        window: &mut gpui::Window,
        cx: &mut gpui::Context<Self>,
    ) -> Result<(), String> {
        let chat_id = self
            .state
            .current
            .ok_or_else(|| "No active chat to unrevert".to_string())?;
        self.revert_tracker.clear(chat_id);
        self.staged_revert_queue_ids.remove(&chat_id);
        let cur = self.composer.read(cx).value().to_string();
        let cleaned = self.draft_stash.clear_restored_prompt(chat_id, &cur);
        self.composer
            .update(cx, |input, cx| input.set_value(cleaned, window, cx));
        let now_val = self.composer.read(cx).value().to_string();
        self.dispatch(crate::app::Message::DraftChanged(now_val), cx);
        cx.notify();
        Ok(())
    }

    pub(crate) fn note_draft_chat_switch(
        &mut self,
        prev: Option<ChatId>,
        next: Option<ChatId>,
        cx: &mut Context<Self>,
    ) {
        if let Some(prev_id) = prev {
            let text = self.composer.read(cx).value().to_string();
            self.draft_stash.save_draft(prev_id, text, 0);
        }
        let next_text = match next {
            Some(next_id) => self
                .draft_stash
                .take_draft(next_id)
                .map(|d| d.text)
                .unwrap_or_default(),
            None => String::new(),
        };
        self.pending_composer_apply = Some(next_text);
    }

    pub(crate) fn take_staged_commit_for_chat(&mut self, chat_id: ChatId) -> Option<MessageId> {
        let target = self.revert_tracker.target_for(chat_id)?;
        self.revert_tracker.clear(chat_id);
        let q_ids = self
            .staged_revert_queue_ids
            .remove(&chat_id)
            .unwrap_or_default();
        if !q_ids.is_empty() {
            let _ = self.send_queue.remove_items_by_id(chat_id, &q_ids);
        }
        self.draft_stash.forget_restored(chat_id);
        Some(target)
    }

    pub(crate) fn revert_banner(
        &self,
        theme: &crate::theme::Theme,
        cx: &mut Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let chat_id = self.state.current?;
        self.revert_tracker.target_for(chat_id)?;
        let t = theme.colors;
        Some(
            gpui::div()
                .id("chat-revert-banner")
                .debug_selector(|| "chat-revert-banner".to_string())
                .w_full()
                .px_3()
                .py_2()
                .rounded(gpui::px(theme.radius_card))
                .bg(t.surface_raised)
                .border_1()
                .border_color(t.border)
                .text_color(t.text_secondary)
                .text_sm()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child("Revert staged — earlier messages hidden until next send")
                .child(
                    gpui::div()
                        .id("chat-revert-unrevert-btn")
                        .debug_selector(|| "chat-revert-unrevert-btn".to_string())
                        .role(gpui::Role::Button)
                        .cursor_pointer()
                        .px_2()
                        .py_1()
                        .rounded(gpui::px(theme.radius_interactive))
                        .bg(t.surface_raised)
                        .text_color(t.text_primary)
                        .child("Undo revert")
                        .on_click(cx.listener(|this, _event, window, cx| {
                            cx.stop_propagation();
                            let _ = this.unrevert_current_chat(window, cx);
                        })),
                )
                .into_any_element(),
        )
    }
}
