//! Live Tasks indicator tests (`tasks_live_sync` filter).

use std::sync::Arc;

use gpui::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use crate::app::{AppState, Message, TaskItem};
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;
fn chat_simple(title: &str, marker: &str) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let u = ChatMessage::new(MessageId::new(), cid, Role::User, marker, now).expect("u");
    Chat::from_parts(cid, title.to_string(), now, now, vec![u], None, None)
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn mount_root(
    cx: &mut TestAppContext,
    store: Arc<QueueWindowStore>,
    start_chat: Option<ChatId>,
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
        v.state.current = start_chat;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn ti(text: &str, done: bool) -> TaskItem {
    TaskItem {
        content: text.to_string(),
        done,
    }
}

#[test]
fn tasks_live_sync_chat_upserted_never_leaves_previous_chat_tasks() {
    let ca = chat_simple("A", "a");
    let a_id = ca.id();
    let cb = chat_simple("B", "b");
    let b_id = cb.id();
    let mut st = AppState {
        current: Some(a_id),
        ..Default::default()
    };
    let tasks_a = vec![ti("A task 1", false), ti("A task 2", true)];
    st.update(Message::TodoListForChat {
        chat_id: a_id,
        tasks: tasks_a.clone(),
    });
    assert_eq!(st.chat_tasks, tasks_a, "sanity: A tasks applied");

    st.update(Message::ChatUpserted(cb));
    assert_eq!(
        st.current,
        Some(b_id),
        "ChatUpserted switched current chat to B"
    );
    assert_ne!(
        st.chat_tasks, tasks_a,
        "birth-site bug: current changed to B but pill still holds A tasks"
    );
    assert!(
        st.chat_tasks.is_empty(),
        "B has no cached tasks -> chat_tasks empty rather than A leftovers"
    );
}

#[test]
fn tasks_live_sync_stale_kv_revision_rejected_at_newer_load_epoch() {
    let a_id = ChatId::new();
    let mut st = AppState {
        current: Some(a_id),
        ..Default::default()
    };
    let v3 = vec![ti("revision three fresh", true)];
    let v2_old = vec![ti("revision two stale", false)];
    st.update(Message::ChatTasksVersionedLoaded {
        chat_id: a_id,
        tasks: v3.clone(),
        load_epoch: 5,
        revision: 3,
    });
    assert_eq!(st.chat_tasks, v3, "first versioned load applied");

    // A load started later (epoch 6 > 5) may still carry an older KV snapshot revision (revision 2 < 3).
    st.update(Message::ChatTasksVersionedLoaded {
        chat_id: a_id,
        tasks: v2_old,
        load_epoch: 6,
        revision: 2,
    });
    assert_eq!(st.chat_tasks, v3, "older KV revision never overwrites newer applied task revision even when load_epoch is newer");
}

#[gpui::test]
fn tasks_live_sync_initial_load_periodic_tick_and_tick_chat_guard(cx: &mut TestAppContext) {
    let ca = chat_simple("A", "a");
    let cb = chat_simple("B", "b");
    let a_id = ca.id();
    let b_id = cb.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let tasks_v1 = vec![ti("seeded task one", true)];
    let tasks_b = vec![ti("B private task", false)];
    store.seed_tasks_for_test(a_id, tasks_v1.clone());
    store.seed_tasks_for_test(b_id, tasks_b);

    let (view, vtc) = mount_root(cx, store.clone(), None);
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.chat_tasks.clone()),
        tasks_v1,
        "opening chat A loads persisted tasks from store"
    );

    let tasks_v2 = vec![ti("ticked one", true), ti("ticked two", false)];
    store.seed_tasks_for_test(a_id, tasks_v2.clone());
    view.update(vtc, |v, cx| v.on_periodic_tasks_tick(Some(a_id), cx));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.chat_tasks.clone()),
        tasks_v2,
        "periodic tick refreshes current chat tasks from store"
    );

    // Tick tagged with a different chat must never overwrite current chat's pill.
    view.update(vtc, |v, cx| v.on_periodic_tasks_tick(Some(b_id), cx));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.chat_tasks.clone()),
        tasks_v2,
        "tick for other chat never overwrites current chat pill"
    );
}

#[gpui::test]
fn tasks_live_sync_new_command_send_triggers_db_task_reload(cx: &mut TestAppContext) {
    let ca = chat_simple("A", "a");
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    store.seed_tasks_for_test(a_id, vec![ti("before send task", false)]);
    let (view, vtc) = mount_root(cx, store.clone(), Some(a_id));
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    for _ in 0..6 {
        vtc.run_until_parked();
    }

    let before_loads = store.task_load_count_for_test();
    view.update(vtc, |v, cx| {
        v.begin_reply_for(
            Some(a_id),
            "brand new command sent".to_string(),
            Vec::new(),
            None,
            cx,
        );
    });
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    let after_loads = store.task_load_count_for_test();
    assert!(after_loads > before_loads, "sending new message/command triggers task reload from store (before={before_loads}, after={after_loads})");
}

#[gpui::test]
fn tasks_live_sync_pill_rendered_and_immediate_event_plus_chat_upsert_cleanup(
    cx: &mut TestAppContext,
) {
    let ca = chat_simple("A", "a");
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store, Some(a_id));

    assert!(
        vtc.debug_bounds("tasks-toggle-button").is_none(),
        "no tasks -> pill hidden initially"
    );
    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::TodoListForChat {
                chat_id: a_id,
                tasks: vec![ti("live task one", true), ti("live task two", false)],
            },
            cx,
        );
    });
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .chat_tasks
            .iter()
            .filter(|t| t.done)
            .count()),
        1,
        "1 done immediately"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.chat_tasks.len()),
        2,
        "2 total immediately"
    );
    assert!(
        vtc.debug_bounds("tasks-toggle-button").is_some(),
        "Tasks pill button rendered once tasks present"
    );

    // Switch current chat via ChatUpserted (turn start event path!) -> pill must clear, not keep chat A's todos.
    let cb = chat_simple("B", "b");
    view.update(vtc, |v, cx| v.dispatch(Message::ChatUpserted(cb), cx));
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.state.chat_tasks.is_empty()),
        "pill task list cleared on switch to other chat via ChatUpserted"
    );
    assert!(
        vtc.debug_bounds("tasks-toggle-button").is_none(),
        "stale Tasks pill from previous chat not rendered for new empty chat"
    );
}
