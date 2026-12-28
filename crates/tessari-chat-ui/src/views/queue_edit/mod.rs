//! Edit modal for a queued message or slash command.

mod modal;
pub(crate) use modal::queue_edit_modal;

use gpui::{Context, Window};
use tessari_chat_types::ChatId;

use crate::views::root::RootView;

impl RootView {
    pub(crate) fn open_queue_edit_modal(
        &mut self,
        chat_id: ChatId,
        item_id: u64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(item) = self
            .send_queue
            .items(chat_id)
            .into_iter()
            .find(|it| it.id == item_id)
        else {
            return;
        };
        let initial = item.display_text().to_string();
        self.queue_edit_input.update(cx, |input, cx| {
            input.set_value(initial, window, cx);
            input.focus(window, cx);
        });
        self.queue_edit_target = Some((chat_id, item_id));
        self.queue_edit_error = None;
        cx.notify();
    }

    pub(crate) fn close_queue_edit_modal(&mut self, cx: &mut Context<Self>) {
        self.queue_edit_target = None;
        self.queue_edit_error = None;
        cx.notify();
    }

    pub(crate) fn save_queue_edit(&mut self, cx: &mut Context<Self>) {
        let Some((chat_id, item_id)) = self.queue_edit_target else {
            return;
        };
        let value = self.queue_edit_input.read(cx).value().to_string();
        match self.send_queue.edit_item(chat_id, item_id, value) {
            Ok(()) => self.close_queue_edit_modal(cx),
            Err(error) => {
                self.queue_edit_error = Some(error);
                cx.notify();
            }
        }
    }
}

#[cfg(test)]
mod harness;
#[cfg(test)]
mod tests;
