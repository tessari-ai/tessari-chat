//! `C37` UI search overlay, result list and jump-to-message window tests.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{point, px, size, Entity, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use super::root::ChatStore;
use super::test_store::FakeStore;
use super::RootView;
use crate::app::{Message, NavSection};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_sel(vtc: &mut VisualTestContext, sel: &str) {
    let s: &'static str = Box::leak(sel.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(s)
        .unwrap_or_else(|| panic!("missing debug bounds for {s}"));
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn bounds_exists(vtc: &mut VisualTestContext, sel: &str) -> bool {
    let s: &'static str = Box::leak(sel.to_string().into_boxed_str());
    vtc.debug_bounds(s).is_some()
}

fn make_chat(title: &str, items: Vec<(Role, &str)>) -> (Chat, Vec<MessageId>) {
    let now = SystemTime::now();
    let id = ChatId::new();
    let mut msgs = Vec::new();
    let mut ids = Vec::new();
    for (role, text) in items {
        let mid = MessageId::new();
        ids.push(mid);
        msgs.push(ChatMessage::new(mid, id, role, text, now).expect("valid test message"));
    }
    (
        Chat::from_parts(id, title.to_string(), now, now, msgs, None, None),
        ids,
    )
}

fn mount_two(
    cx: &mut TestAppContext,
    c1: Chat,
    c2: Chat,
    current_id: ChatId,
) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let mut fs = FakeStore::with_chat_and_skills(c1.clone(), Vec::new());
    fs.chats = vec![c1, c2];
    let store: Arc<dyn ChatStore> = Arc::new(fs);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1200.0), px(900.0)));
    view.update(vtc, |v, vcx| {
        v.dispatch(Message::Nav(NavSection::Chats), vcx);
        v.dispatch(Message::SelectChat(current_id), vcx);
        v.state.current = Some(current_id);
        vcx.notify();
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc)
}

fn run_query(view: &Entity<RootView>, vtc: &mut VisualTestContext, q: &str) {
    vtc.update(|window, cx| {
        view.update(cx, |v, vcx| {
            v.set_chat_msg_search_query(q, window, vcx);
            v.run_chat_msg_search(vcx);
        });
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

#[test]
fn opencode_chat_search_open_and_run_produces_ranked_results_and_scope_toggle() {
    let (c1, _id1) = make_chat(
        "Alpha rust notes",
        vec![
            (Role::User, "Rust borrow checker basics"),
            (Role::Assistant, "lifetimes explained here"),
        ],
    );
    let (c2, ids2) = make_chat(
        "Beta rust log",
        vec![
            (Role::User, "RUST and rust and Rust again"),
            (Role::Assistant, "plain reply without term"),
        ],
    );
    let (c1_id, c2_id) = (c1.id(), c2.id());
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_two(&mut cx, c1, c2, c1_id);

    assert!(
        !bounds_exists(vtc, "chat-msg-search-panel"),
        "panel hidden before open"
    );
    view.update(vtc, |v, vcx| v.open_chat_msg_search(vcx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.chat_msg_search_open),
        "search open state flips on open"
    );
    assert!(
        bounds_exists(vtc, "chat-msg-search-panel"),
        "search panel rendered with debug_bounds"
    );
    assert!(
        bounds_exists(vtc, "chat-msg-search-input"),
        "search input rendered with debug_bounds"
    );

    run_query(&view, vtc, "rust");
    let check = view.read_with(vtc, |v, _| {
        let h = &v.chat_msg_search_hits;
        (
            h.len(),
            h.first().map(|i| i.chat_id),
            h.first().map(|i| i.match_count),
            h.first().map(|i| i.snippet.clone()),
            h.first().map(|i| i.chat_title.clone()),
            h.first().map(|i| i.role),
            h.first().map(|i| i.message_id),
            v.chat_msg_search_all_chats,
        )
    });
    assert_eq!(check.0, 2, "two matching messages across chats found");
    assert_eq!(
        check.1,
        Some(c2_id),
        "3-match message ranks above 1-match message"
    );
    assert_eq!(check.2, Some(3));
    assert!(
        check.3.unwrap_or_default().contains('«'),
        "snippet delimits match"
    );
    assert_eq!(check.4.as_deref(), Some("Beta rust log"));
    assert_eq!(check.5, Some(Role::User));
    assert_eq!(check.6, Some(ids2[0]));
    assert!(check.7, "default scope searches across chats");
    assert!(
        bounds_exists(vtc, "chat-msg-search-hit-0"),
        "result row 0 has debug_bounds"
    );
    assert!(
        bounds_exists(vtc, "chat-msg-search-hit-1"),
        "result row 1 has debug_bounds"
    );
    assert!(
        !bounds_exists(vtc, "chat-msg-search-hit-2"),
        "no third result row"
    );

    view.update(vtc, |v, vcx| v.set_chat_msg_search_scope_all(false, vcx));
    view.update(vtc, |v, vcx| v.run_chat_msg_search(vcx));
    vtc.run_until_parked();
    draw_now(vtc);
    view.update(vtc, |v, _| {
        assert_eq!(
            v.chat_msg_search_hits.len(),
            1,
            "current-chat scope limits results"
        );
        assert_eq!(v.chat_msg_search_hits[0].chat_id, c1_id);
    });
    assert!(bounds_exists(vtc, "chat-msg-search-hit-0"));
    assert!(!bounds_exists(vtc, "chat-msg-search-hit-1"));
    view.update(vtc, |v, vcx| v.close_chat_msg_search(vcx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !bounds_exists(vtc, "chat-msg-search-panel"),
        "closed search overlay removed"
    );
}

#[test]
fn opencode_chat_search_click_result_selects_target_chat_and_targets_message() {
    let (c1, _ids1) = make_chat("Current chat", vec![(Role::User, "unrelated alpha text")]);
    let (c2, ids2) = make_chat(
        "Other chat with zebra",
        vec![
            (Role::User, "first message in other chat"),
            (Role::Assistant, "answer containing ZebraUniqueToken here"),
        ],
    );
    let (c1_id, c2_id, target_mid) = (c1.id(), c2.id(), ids2[1]);
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_two(&mut cx, c1, c2, c1_id);
    view.update(vtc, |v, vcx| v.open_chat_msg_search(vcx));
    run_query(&view, vtc, "ZebraUniqueToken");
    view.read_with(vtc, |v, _| assert_eq!(v.chat_msg_search_hits.len(), 1));
    click_sel(vtc, "chat-msg-search-hit-0");

    view.read_with(vtc, |v, _| {
        assert_eq!(v.state.current, Some(c2_id), "click selects target chat");
        assert_ne!(v.state.current, Some(c1_id));
        assert_eq!(
            v.chat_msg_search_target(),
            Some(target_mid),
            "target message id stored for scroll/highlight"
        );
        assert!(
            !v.chat_msg_search_open,
            "overlay closes after jump so bubble is visible"
        );
    });
    assert!(
        bounds_exists(vtc, "chat-msg-search-target-highlight"),
        "target highlight element visible with debug_bounds"
    );
}

#[test]
fn opencode_chat_search_staged_revert_hidden_tail_excluded_in_ui() {
    let (c1, _ids1) = make_chat("Chat without match", vec![(Role::User, "nothing special")]);
    let (c2, ids2) = make_chat(
        "Reverted chat",
        vec![
            (Role::User, "VisibleSecretNeedle in kept prompt"),
            (Role::User, "boundary prompt for staged revert"),
            (Role::Assistant, "VisibleSecretNeedle in hidden tail 1"),
            (Role::Assistant, "VisibleSecretNeedle in hidden tail 2"),
        ],
    );
    let (c1_id, c2_id) = (c1.id(), c2.id());
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_two(&mut cx, c1, c2, c1_id);
    view.update(vtc, |v, vcx| {
        let _ = vcx;
        let msgs = v
            .state
            .chats
            .iter()
            .find(|c| c.id() == c2_id)
            .map(|c| c.messages().to_vec())
            .unwrap_or_default();
        v.revert_tracker
            .stage(c2_id, &msgs, ids2[1])
            .expect("stage revert valid user prompt");
    });
    view.update(vtc, |v, vcx| v.open_chat_msg_search(vcx));
    run_query(&view, vtc, "VisibleSecretNeedle");
    view.read_with(vtc, |v, _| {
        assert_eq!(
            v.chat_msg_search_hits.len(),
            1,
            "hidden reverted tail excluded while staged"
        );
        assert_eq!(
            v.chat_msg_search_hits[0].message_id, ids2[0],
            "only pre-boundary message matched"
        );
    });
    assert!(bounds_exists(vtc, "chat-msg-search-hit-0"));
    assert!(!bounds_exists(vtc, "chat-msg-search-hit-1"));

    view.update(vtc, |v, _| {
        v.revert_tracker.clear(c2_id);
    });
    view.update(vtc, |v, vcx| v.run_chat_msg_search(vcx));
    vtc.run_until_parked();
    draw_now(vtc);
    view.read_with(vtc, |v, _| {
        assert_eq!(
            v.chat_msg_search_hits.len(),
            3,
            "unrevert restores visibility"
        )
    });
}
