use std::sync::Arc;

use gpui::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use crate::app::Message;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

pub(crate) fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

pub(crate) fn chat_with_msgs(title: &str, texts: &[&str]) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let mut msgs = Vec::new();
    for (idx, t) in texts.iter().enumerate() {
        let role = if idx % 2 == 0 {
            Role::User
        } else {
            Role::Assistant
        };
        msgs.push(ChatMessage::new(MessageId::new(), cid, role, *t, now).expect("msg"));
    }
    Chat::from_parts(cid, title.to_string(), now, now, msgs, None, None)
}

pub(crate) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

pub(crate) fn mount_root(
    cx: &mut TestAppContext,
    store: Arc<QueueWindowStore>,
    chat_id: Option<ChatId>,
) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let slot: std::rc::Rc<std::cell::RefCell<Option<Entity<RootView>>>> =
        std::rc::Rc::new(std::cell::RefCell::new(None));
    let slot_in = slot.clone();
    let (_r, vtc) = cx.add_window_view(move |window, cx| {
        let view = cx.new(|cx| RootView::new(store, window, cx));
        *slot_in.borrow_mut() = Some(view.clone());
        gpui_component::Root::new(view, window, cx)
    });
    let view = slot.borrow().clone().expect("view");
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = chat_id;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

pub(crate) fn set_composer(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(owned.clone(), window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
        });
    });
    vtc.run_until_parked();
}

pub(crate) fn composer_text(view: &Entity<RootView>, vtc: &VisualTestContext) -> String {
    view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string())
}
