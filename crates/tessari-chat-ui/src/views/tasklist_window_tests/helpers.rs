use std::sync::Arc;
use std::time::SystemTime;

use gpui::{px, size, TestAppContext, VisualTestContext};
use tessari_chat_types::ChatId;

use super::store::TasklistStore;
use crate::app::{Message, NavSection, TaskItem};
use crate::views::RootView;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn pump(vtc: &mut VisualTestContext, times: usize) {
    for _ in 0..times {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    draw_now(vtc);
}

pub(super) fn mount_tasklist_fixture(
    cx: &mut TestAppContext,
    initial_tasks: Vec<TaskItem>,
) -> (
    Arc<TasklistStore>,
    gpui::Entity<RootView>,
    &mut VisualTestContext,
) {
    cx.update(gpui_component::init);
    let mut chat = tessari_chat_core::chats::Chat::new(ChatId::new(), SystemTime::now());
    let cid = chat.id();
    let m = tessari_chat_core::chats::ChatMessage::new(
        tessari_chat_types::MessageId::new(),
        cid,
        tessari_chat_core::chats::Role::User,
        "seed message for tasklist window tests",
        SystemTime::now(),
    )
    .unwrap_or_else(|e| panic!("seed msg: {e}"));
    chat.append(m, SystemTime::now());

    let store = Arc::new(TasklistStore::new(chat.clone(), initial_tasks.clone()));
    let dyn_store: Arc<dyn crate::views::ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(960.0)));
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat.clone()];
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        v.state.chat_tasks = initial_tasks.clone();
        v.state.tasks_by_chat.insert(cid, initial_tasks);
        v.state.tasks_popover_open = false;
        v.state.last_error = None;
        v.state.skill_status_notice = None;
        cx.notify();
    });
    pump(vtc, 3);
    (store, view, vtc)
}

pub(super) fn send_composer_text(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    text: &str,
) {
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(&owned, window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
            v.send_draft(window, cx);
        });
    });
    pump(vtc, 6);
}

pub(super) fn current_chat_id(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
) -> ChatId {
    view.read_with(vtc, |v, _| {
        v.state
            .current
            .unwrap_or_else(|| panic!("current chat set"))
    })
}

pub(super) fn tasks_of(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
) -> Vec<TaskItem> {
    view.read_with(vtc, |v, _| v.state.chat_tasks.clone())
}

pub(super) fn saves_of(store: &TasklistStore) -> Vec<(ChatId, usize)> {
    store.saves()
}

pub(super) fn stored_tasks(store: &TasklistStore, cid: ChatId) -> Vec<TaskItem> {
    store.stored_tasks(cid)
}

pub(super) fn set_store_tasks_direct(store: &TasklistStore, cid: ChatId, tasks: Vec<TaskItem>) {
    store.set_tasks_direct(cid, tasks);
}

pub(super) fn stream_calls(store: &TasklistStore) -> usize {
    store.stream_calls()
}

pub(super) fn notice_text(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext) -> String {
    view.read_with(vtc, |v, _| {
        v.state.skill_status_notice.clone().unwrap_or_default()
    })
}

pub(super) fn assert_zero_model_and_queue(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    store: &TasklistStore,
) {
    assert_eq!(
        stream_calls(store),
        0,
        "tasklist commands must NEVER call stream_reply/LLM"
    );
    let (q_len, streaming) = view.read_with(vtc, |v, _| {
        let ql = v
            .state
            .current
            .map(|cid| v.send_queue.items(cid).len())
            .unwrap_or(0);
        (ql, v.state.streaming.is_some())
    });
    assert_eq!(
        q_len, 0,
        "tasklist commands must never enqueue turns in send_queue"
    );
    assert!(
        !streaming,
        "tasklist commands must never start a model turn"
    );
}
