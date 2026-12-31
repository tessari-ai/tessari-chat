//! Immediate bypass-queue send handler and quiescence drain for `RootView` (`CB-25` / `C25`).

use gpui::{Context, Window};

use super::{RootView, TurnCancelKind};
use crate::app::Message;

impl RootView {
    /// Sends composer draft straight into chat turn, bypassing `send_queue` completely.
    pub(crate) fn immediate_send_draft(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let draft = self
            .paste_model
            .expand_draft(&self.state.draft)
            .trim()
            .to_string();
        if draft.is_empty() && self.state.draft_attachments.is_empty() {
            return;
        }
        let chat_id = self
            .state
            .current
            .or_else(|| self.state.chats.first().map(|chat| chat.id()));
        if let Some(target_id) = chat_id {
            if self.is_chat_terminal_locked(target_id) {
                cx.notify();
                return;
            }
        }
        let attachments = std::mem::take(&mut self.state.draft_attachments);
        self.composer
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.paste_model.clear();
        self.paste_preview_id = None;
        self.dispatch(Message::DraftChanged(String::new()), cx);

        let busy = self.state.streaming.is_some()
            || self.active_turn_chat.is_some()
            || self.compact_in_flight;
        if !busy {
            self.begin_reply_for(chat_id, draft, attachments, None, cx);
            return;
        }
        self.pending_immediate_sends
            .push_back((chat_id, draft, attachments));
        self.turn_cancel_kind = TurnCancelKind::SendNow;
        self.store.cancel_reply();
        cx.notify();
    }

    /// Runs next pending immediate send when UI turn slot is idle; true when one was launched.
    pub(crate) fn drain_immediate_sends_if_idle(&mut self, cx: &mut Context<Self>) -> bool {
        let busy = self.state.streaming.is_some()
            || self.active_turn_chat.is_some()
            || self.compact_in_flight;
        if busy {
            return false;
        }
        let Some((chat_id, text, attachments)) = self.pending_immediate_sends.pop_front() else {
            return false;
        };
        self.begin_reply_for(chat_id, text, attachments, None, cx);
        true
    }
}
