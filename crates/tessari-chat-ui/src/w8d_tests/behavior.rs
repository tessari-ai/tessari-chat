//! TDD RED tests for W8d OpenCode adoptions in GPUI `RootView` (`opencode_chat_adoption`).

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use crate::app::Message;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn chat_with_msgs(title: &str, pairs: &[(&str, &str)]) -> Chat {
    let cid = ChatId::new();
    let now = SystemTime::now();
    let mut msgs = Vec::new();
    for (u, a) in pairs {
        if !u.is_empty() {
            msgs.push(ChatMessage::new(MessageId::new(), cid, Role::User, *u, now).expect("u"));
        }
        if !a.is_empty() {
            msgs.push(
                ChatMessage::new(MessageId::new(), cid, Role::Assistant, *a, now).expect("a"),
            );
        }
    }
    Chat::from_parts(cid, title.to_string(), now, now, msgs, None, None)
}

fn mount_with_chats(
    cx: &mut TestAppContext,
    chats: Vec<Chat>,
) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let first = chats.first().cloned().expect("at least one chat");
    let store = Arc::new(QueueWindowStore::new(first));
    let slot: std::rc::Rc<std::cell::RefCell<Option<Entity<RootView>>>> =
        std::rc::Rc::new(std::cell::RefCell::new(None));
    let slot_in = slot.clone();
    let in_view = store.clone();
    let (_root, vtc) = cx.add_window_view(move |window, cx| {
        let view = cx.new(|cx| RootView::new(in_view, window, cx));
        *slot_in.borrow_mut() = Some(view.clone());
        gpui_component::Root::new(view, window, cx)
    });
    let view = slot.borrow().clone().expect("view captured");
    vtc.run_until_parked();
    let first_id = chats.first().map(|c| c.id());
    view.update(vtc, |v, cx| {
        v.state.chats = chats;
        v.state.current = first_id;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn set_composer(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(owned.clone(), window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
        });
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

fn composer_text(view: &Entity<RootView>, vtc: &VisualTestContext) -> String {
    view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string())
}

#[gpui::test]
fn opencode_chat_adoption_draft_stash_chat_switch_preserves_isolates_and_consumes(
    cx: &mut TestAppContext,
) {
    let ca = chat_with_msgs("Chat A", &[("hi A", "hello A")]);
    let cb = chat_with_msgs("Chat B", &[("hi B", "hello B")]);
    let a_id = ca.id();
    let b_id = cb.id();
    let (view, vtc) = mount_with_chats(cx, vec![ca, cb]);

    set_composer(&view, vtc, "draft in A");
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(b_id), cx));
    vtc.run_until_parked();
    draw_now(vtc);
    let val_b_first = composer_text(&view, vtc);
    assert_eq!(
        val_b_first, "",
        "unsent draft from chat A must NOT leak into chat B"
    );

    set_composer(&view, vtc, "draft in B");
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        composer_text(&view, vtc),
        "draft in A",
        "chat A draft restored when switching back"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.draft_stash.has_draft(a_id)),
        "take_draft consumed A draft from stash (no stale copy shadowing new input)"
    );

    set_composer(&view, vtc, "draft in A v2");
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(b_id), cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        composer_text(&view, vtc),
        "draft in B",
        "chat B draft preserved independently"
    );
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        composer_text(&view, vtc),
        "draft in A v2",
        "newest A draft restored, never stale original"
    );
}

#[gpui::test]
fn opencode_chat_adoption_staged_revert_ui_banner_hides_target_and_unrevert_restores(
    cx: &mut TestAppContext,
) {
    let c = chat_with_msgs(
        "Revert chat",
        &[
            ("first question", "first answer"),
            ("second question", "second answer"),
        ],
    );
    let cid = c.id();
    let u1_id = c.messages().first().map(|m| m.id()).expect("u1");
    let u2_id = c.messages().get(2).map(|m| m.id()).expect("u2");
    let (view, vtc) = mount_with_chats(cx, vec![c]);
    let _ = cid;

    let res = vtc
        .update(|window, cx| view.update(cx, |v, cx| v.stage_revert_to_message(u2_id, window, cx)));
    assert!(
        res.is_ok(),
        "stage revert to second user message succeeds: {res:?}"
    );
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("chat-revert-banner").is_some(),
        "staged revert banner rendered"
    );
    assert!(
        vtc.debug_bounds("chat-revert-unrevert-btn").is_some(),
        "unrevert/redo button rendered"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("msg-bubble-{u1_id}")))
            .is_some(),
        "message before boundary stays visible"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("msg-bubble-{u2_id}")))
            .is_none(),
        "boundary target user message and tail hidden while staged (row.seq < hidden)"
    );
    let after_stage = composer_text(&view, vtc);
    assert!(
        after_stage.contains("second question"),
        "reverted prompt placed into composer: {after_stage:?}"
    );

    set_composer(&view, vtc, &format!("{after_stage} EXTRA-TYPED"));
    let un = vtc.update(|window, cx| view.update(cx, |v, cx| v.unrevert_current_chat(window, cx)));
    assert!(un.is_ok(), "unrevert succeeds: {un:?}");
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("chat-revert-banner").is_none(),
        "banner removed after unrevert"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("msg-bubble-{u2_id}")))
            .is_some(),
        "full original transcript visible again after unrevert"
    );
    let after_un = composer_text(&view, vtc);
    assert!(
        !after_un.contains("second question"),
        "reverted prompt segment removed on unrevert: {after_un:?}"
    );
    assert!(
        after_un.contains("EXTRA-TYPED"),
        "user-typed text added after restore preserved: {after_un:?}"
    );
}
