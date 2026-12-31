//! C17 GPUI chip tests and C18 More menu model/GPUI tests.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{Focusable, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use super::queue_window_store::QueueWindowStore;
use super::RootView;
use crate::app::{Message, NavSection};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_chat(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    ChatId,
    Arc<QueueWindowStore>,
) {
    cx.update(gpui_component::init);
    let now = SystemTime::now();
    let cid = ChatId::new();
    let chat: Chat = Chat::from_parts(
        cid,
        "W6 chat".to_string(),
        now,
        now,
        vec![ChatMessage::new(MessageId::new(), cid, Role::User, "seed", now).expect("m")],
        None,
        None,
    );
    let store = Arc::new(QueueWindowStore::new(chat));
    let store_in = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store_in, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, cid, store)
}

fn click_sel(vtc: &mut VisualTestContext, selector: &str) {
    let b = vtc
        .debug_bounds(sel(selector))
        .unwrap_or_else(|| panic!("selector {selector} expected rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn paste_via_clipboard(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| {
        fh.focus(window, cx);
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(text.to_string()));
        fh.dispatch_action(&gpui_component::input::Paste, window, cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn paste_block_chip_renders_preview_remove_expand_and_send(cx: &mut TestAppContext) {
    let (view, vtc, _cid, store) = mount_chat(cx);
    let big1 = format!("P1_START\n{}\nP1_END", "alpha beta gamma ".repeat(150));
    assert!(big1.chars().count() >= 2000);

    paste_via_clipboard(&view, vtc, &big1);
    let after_paste1 = view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string());
    assert!(
        after_paste1.contains("[Вставленный текст 1]") && after_paste1.chars().count() < 80,
        "large paste intercepted into compact token in composer: len={}, blocks={}, draft_len={}, head={:?}",
        after_paste1.len(),
        view.read_with(vtc, |v, _| v.paste_model.blocks.len()),
        view.read_with(vtc, |v, _| v.state.draft.len()),
        after_paste1.chars().take(40).collect::<String>()
    );
    assert!(
        vtc.debug_bounds(sel("paste-chip-1")).is_some(),
        "chip 1 component rendered in composer"
    );
    assert!(vtc.debug_bounds(sel("paste-chip-label-1")).is_some());

    click_sel(vtc, "paste-chip-label-1");
    assert!(
        vtc.debug_bounds(sel("paste-preview-panel-1")).is_some(),
        "clicking chip opens preview card with full text"
    );

    // Small paste stays inline without creating a chip (C17).
    paste_via_clipboard(&view, vtc, " SMALL ");
    assert!(
        view.read_with(vtc, |v, cx| v.composer.read(cx).value().contains(" SMALL ")),
        "small paste stays inline in composer"
    );
    assert_eq!(view.read_with(vtc, |v, _| v.paste_model.blocks.len()), 1);

    // Add second and third large pastes via real clipboard paste.
    let big2 = format!("P2\n{}", "line2 content ".repeat(160));
    paste_via_clipboard(&view, vtc, &big2);
    let big3 = format!("P3\n{}", "tail words ".repeat(200));
    paste_via_clipboard(&view, vtc, &big3);
    draw_now(vtc);

    for k in [1, 2, 3] {
        assert!(
            vtc.debug_bounds(sel(&format!("paste-chip-{k}"))).is_some(),
            "chip {k} rendered"
        );
    }

    // Remove chip 2 via × button: 1 and 3 remain, contents intact.
    click_sel(vtc, "paste-chip-remove-2");
    assert!(
        vtc.debug_bounds(sel("paste-chip-2")).is_none(),
        "chip 2 removed by ×"
    );
    assert!(vtc.debug_bounds(sel("paste-chip-1")).is_some());
    assert!(vtc.debug_bounds(sel("paste-chip-3")).is_some());
    view.read_with(vtc, |v, _| {
        let ids: Vec<u64> = v.paste_model.blocks.iter().map(|b| b.id).collect();
        assert_eq!(ids, vec![1, 3], "remaining model blocks have ids 1 and 3");
        assert_eq!(v.paste_model.blocks[0].text, big1);
        assert_eq!(v.paste_model.blocks[1].text, big3);
    });

    // Expand-back chip 3 via «Вставить как текст» button in its preview card.
    click_sel(vtc, "paste-chip-label-3");
    assert!(vtc.debug_bounds(sel("paste-preview-panel-3")).is_some());
    click_sel(vtc, "paste-preview-expand-3");
    assert!(
        vtc.debug_bounds(sel("paste-chip-3")).is_none(),
        "chip 3 expanded to inline text"
    );
    let after_expand3 = view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string());
    assert!(
        after_expand3.contains(&big3),
        "full text of chip 3 restored inline in composer"
    );

    // Send button reconstructs exact inline text + remaining chip 1 text (no leftover tokens).
    let expected_sent = view.read_with(vtc, |v, cx| {
        v.paste_model
            .expand_draft(v.composer.read(cx).value().as_str())
    });
    assert!(
        expected_sent.contains(&big1),
        "expected reconstructed text includes block 1 exact content"
    );
    click_sel(vtc, "send-conversation");
    assert_eq!(
        view.read_with(vtc, |v, _| v.paste_model.blocks.len()),
        0,
        "paste blocks cleared after send"
    );
    let sent_log = store.sent_log();
    assert_eq!(sent_log.len(), 1, "one message sent on idle click");
    assert_eq!(
        sent_log[0].1.trim().as_bytes(),
        expected_sent.trim().as_bytes(),
        "sent text reconstructs exact original bytes of inline text + remaining paste blocks"
    );
}

#[gpui::test]
fn more_menu_without_chats_model_and_sidebar_intact(cx: &mut TestAppContext) {
    let more = crate::app::sidebar_more_nav();
    assert_eq!(
        more.len(),
        4,
        "More menu has N_before - 1 = 4 items after removing Chats"
    );
    let sections: Vec<NavSection> = more.iter().map(|(s, _, _)| *s).collect();
    assert_eq!(
        sections,
        vec![
            NavSection::Engines,
            NavSection::Skills,
            NavSection::Server,
            NavSection::CloudProviders,
        ],
        "exact remaining order preserved without Chats"
    );
    let labels: Vec<&str> = more.iter().map(|(_, l, _)| *l).collect();
    assert_eq!(labels, vec!["Engines", "Skills", "Server", "Providers"]);

    // Each remaining item still dispatches its original Nav action and closes More flyout.
    for s in &sections {
        let mut st = crate::app::AppState::default();
        st.update(Message::ToggleSidebarMore);
        assert!(st.sidebar_more_open);
        st.update(Message::Nav(*s));
        assert_eq!(st.nav, *s, "menu item for {s:?} dispatches its Nav action");
        assert!(!st.sidebar_more_open, "More flyout closes on Nav(section)");
    }

    // Primary bottom bar nav untouched and main chat list present.
    assert_eq!(crate::app::sidebar_primary_nav().len(), 4);

    let (view, vtc, cid, _store) = mount_chat(cx);
    draw_now(vtc);
    assert!(
        vtc.debug_bounds(sel(&format!("chat-{cid}"))).is_some()
            || vtc.debug_bounds("sidebar-brand-name").is_some(),
        "main left sidebar chat area still rendered"
    );
    click_sel(vtc, "bottom-nav-more");
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_more_open),
        "More flyout open"
    );
    assert!(vtc.debug_bounds("sidebar-more-menu").is_some());
    assert!(
        vtc.debug_bounds("more-item-Chats").is_none(),
        "0 Chats entries in More menu"
    );
    for label in ["Engines", "Skills", "Server", "Providers"] {
        assert!(
            vtc.debug_bounds(sel(&format!("more-item-{label}")))
                .is_some(),
            "More item {label} still present"
        );
    }
    click_sel(vtc, "more-item-Server");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::Server,
        "clicking Server item navigates to Server"
    );
}
