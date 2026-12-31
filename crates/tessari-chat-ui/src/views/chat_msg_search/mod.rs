//! Chat full-text message search state and methods on `RootView`.

mod overlay;

use gpui::{px, Context, Window};
use tessari_chat_core::chats::Role;
use tessari_chat_types::{ChatId, MessageId};

use super::RootView;

#[derive(Debug, Clone)]
pub(crate) struct ChatMsgSearchItem {
    pub chat_id: ChatId,
    pub message_id: MessageId,
    pub chat_title: String,
    pub role: Role,
    pub snippet: String,
    pub match_count: usize,
}

impl RootView {
    pub(crate) fn open_chat_msg_search(&mut self, cx: &mut Context<Self>) {
        self.chat_msg_search_open = true;
        self.chat_msg_search_target = None;
        cx.notify();
    }

    pub(crate) fn close_chat_msg_search(&mut self, cx: &mut Context<Self>) {
        self.chat_msg_search_open = false;
        cx.notify();
    }

    pub(crate) fn set_chat_msg_search_scope_all(&mut self, all: bool, cx: &mut Context<Self>) {
        self.chat_msg_search_all_chats = all;
        self.run_chat_msg_search(cx);
    }

    #[cfg(test)]
    pub(crate) fn set_chat_msg_search_query(
        &mut self,
        query: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.chat_msg_search_input.update(cx, |inp, icx| {
            inp.set_value(query.to_string(), window, icx);
        });
    }

    pub(crate) fn run_chat_msg_search(&mut self, cx: &mut Context<Self>) {
        let query = self
            .chat_msg_search_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        let mut docs = Vec::new();
        let mut titles = std::collections::BTreeMap::new();
        for chat in &self.state.chats {
            if !self.chat_msg_search_all_chats && self.state.current != Some(chat.id()) {
                continue;
            }
            titles.insert(chat.id(), chat.title().to_string());
            for m in self
                .revert_tracker
                .visible_messages(chat.id(), chat.messages())
            {
                docs.push(tessari_chat_core::chats::search::SearchDoc {
                    chat_id: chat.id(),
                    message_id: m.id(),
                    role: m.role(),
                    text: m.content(),
                });
            }
        }
        let raw = tessari_chat_core::chats::search::search_messages(&query, &docs);
        self.chat_msg_search_hits = raw
            .into_iter()
            .map(|h| {
                let chat_title = titles.get(&h.chat_id).cloned().unwrap_or_default();
                ChatMsgSearchItem {
                    chat_id: h.chat_id,
                    message_id: h.message_id,
                    chat_title,
                    role: h.role,
                    snippet: h.snippet,
                    match_count: h.match_count,
                }
            })
            .collect();
        self.chat_msg_search_target = None;
        cx.notify();
    }

    pub(crate) fn open_chat_msg_search_hit(
        &mut self,
        index: usize,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(item) = self.chat_msg_search_hits.get(index) else {
            return;
        };
        let target_chat = item.chat_id;
        let target_msg = item.message_id;
        self.dispatch(crate::app::Message::SelectChat(target_chat), cx);
        self.state.current = Some(target_chat);
        self.dispatch(crate::app::Message::Nav(crate::app::NavSection::Chats), cx);
        self.chat_msg_search_target = Some(target_msg);
        self.chat_msg_search_open = false;
        let pos = self
            .state
            .chats
            .iter()
            .find(|c| c.id() == target_chat)
            .and_then(|c| {
                self.revert_tracker
                    .visible_messages(c.id(), c.messages())
                    .iter()
                    .position(|m| m.id() == target_msg)
            })
            .unwrap_or(0);
        let approx_px = u16::try_from(pos.saturating_mul(140)).unwrap_or(u16::MAX);
        self.messages_scroll
            .set_offset(gpui::point(px(0.0), px(f32::from(approx_px))));
        cx.notify();
    }

    pub(crate) fn chat_msg_search_target(&self) -> Option<MessageId> {
        self.chat_msg_search_target
    }
}
