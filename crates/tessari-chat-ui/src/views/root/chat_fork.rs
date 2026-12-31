//! Chat fork (branch) action on `RootView` (`C30` / `CH-2`).

use tessari_chat_types::MessageId;

use crate::views::RootView;

impl RootView {
    /// Forks current chat at `message_id` into a new branch chat (Through when include_target=true).
    pub fn fork_chat_at_message(
        &mut self,
        message_id: MessageId,
        include_target: bool,
        cx: &mut gpui::Context<Self>,
    ) {
        let source_chat_id =
            self.state
                .current
                .filter(|cid| {
                    self.state.chats.iter().any(|c| {
                        c.id() == *cid && c.messages().iter().any(|m| m.id() == message_id)
                    })
                })
                .or_else(|| {
                    self.state
                        .chats
                        .iter()
                        .find(|c| c.messages().iter().any(|m| m.id() == message_id))
                        .map(|c| c.id())
                })
                .or(self.state.current);
        let Some(source_chat_id) = source_chat_id else {
            return;
        };
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            match store
                .fork_chat(source_chat_id, message_id, include_target)
                .await
            {
                Ok(new_chat) => {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.dispatch(crate::app::Message::ChatUpserted(new_chat), cx);
                    });
                }
                Err(err) => {
                    let _ = this.update(&mut *cx, |this, cx| {
                        this.dispatch(crate::app::Message::Error(err), cx);
                    });
                }
            }
        })
        .detach();
    }
}
