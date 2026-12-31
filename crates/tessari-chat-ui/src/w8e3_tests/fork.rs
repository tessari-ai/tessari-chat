//! RootView chat fork action tests (`opencode_chat_fork` filter, `ui`).

use std::sync::Arc;

use gpui::TestAppContext;

use crate::views::queue_window_store::QueueWindowStore;

use super::shared::{chat_with_msgs, draw_now, mount_root, sel};

#[gpui::test]
fn opencode_chat_fork_button_rendered_and_action_creates_branch_keeps_source(
    cx: &mut TestAppContext,
) {
    let ca = chat_with_msgs(
        "A",
        &["first user", "first answer", "second user", "second answer"],
    );
    let a_id = ca.id();
    let u2_id = ca.messages().get(2).map(|m| m.id()).expect("u2");
    let store = Arc::new(QueueWindowStore::new(ca.clone()));
    let (view, vtc) = mount_root(cx, store.clone(), Some(a_id));

    assert!(
        vtc.debug_bounds(sel(&format!("fork-msg-btn-{u2_id}")))
            .is_some(),
        "Fork button rendered on user bubble action row with stable selector"
    );

    view.update(vtc, |v, cx| v.fork_chat_at_message(u2_id, true, cx));
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let forks = store.forked_chats_for_test();
    assert_eq!(forks.len(), 1, "fork action calls store fork once");
    let branch = forks[0].clone();
    assert_ne!(branch.id(), a_id, "new branch has distinct chat id");
    assert_eq!(
        branch.messages().len(),
        3,
        "Through fork includes boundary user message (3 messages)"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(branch.id()),
        "UI switches to new branch chat"
    );

    let src_msgs = view.read_with(vtc, |v, _| {
        v.state
            .chats
            .iter()
            .find(|c| c.id() == a_id)
            .map(|c| c.messages().len())
            .unwrap_or(0)
    });
    assert_eq!(
        src_msgs, 4,
        "source chat in UI still has all 4 original messages"
    );
}

#[gpui::test]
fn opencode_chat_fork_before_action_creates_smaller_branch_and_multiple_forks_coexist(
    cx: &mut TestAppContext,
) {
    let ca = chat_with_msgs("A", &["u1", "a1", "u2", "a2"]);
    let u1_id = ca.messages().first().map(|m| m.id()).expect("u1");
    let u2_id = ca.messages().get(2).map(|m| m.id()).expect("u2");
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store.clone(), Some(a_id));

    view.update(vtc, |v, cx| v.fork_chat_at_message(u2_id, false, cx));
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    view.update(vtc, |v, cx| v.fork_chat_at_message(u1_id, true, cx));
    for _ in 0..8 {
        vtc.run_until_parked();
    }

    let forks = store.forked_chats_for_test();
    assert_eq!(forks.len(), 2, "two independent fork branches created");
    assert_eq!(
        forks[0].messages().len(),
        2,
        "Before excludes target u2 -> [u1, a1]"
    );
    assert_eq!(forks[1].messages().len(), 1, "Through at u1 -> [u1]");
    assert_ne!(forks[0].id(), forks[1].id());

    let ui_count = view.read_with(vtc, |v, _| {
        v.state.chats.iter().filter(|c| c.id() != a_id).count()
    });
    assert!(
        ui_count >= 2,
        "both new branches visible in UI chat list without replacing source"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .chats
            .iter()
            .find(|c| c.id() == a_id)
            .map(|c| c.messages().len())
            .unwrap_or(0)),
        4
    );
}
