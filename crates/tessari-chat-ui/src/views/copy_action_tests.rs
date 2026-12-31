//! W3 GPUI window tests: C03 assistant copy action and C14 markdown table rendering.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use super::test_store::FakeStore;
use super::RootView;
use crate::app::Message;
use crate::copy_actions::{copy_action_visible, is_raw_tool_row};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn chat_with_items(items: Vec<(Role, &str)>) -> (Chat, Vec<MessageId>) {
    let now = SystemTime::now();
    let id = ChatId::new();
    let mut msgs = Vec::new();
    let mut ids = Vec::new();
    for (role, text) in items {
        let mid = MessageId::new();
        ids.push(mid);
        msgs.push(ChatMessage::new(mid, id, role, text, now).expect("valid chat message"));
    }
    (
        Chat::from_parts(
            id,
            "W3 copy/table test".to_string(),
            now,
            now,
            msgs,
            None,
            None,
        ),
        ids,
    )
}

fn open_chat_view(
    cx: &mut TestAppContext,
    chat: Chat,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let id = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(crate::app::NavSection::Chats), cx);
        v.dispatch(Message::SelectChat(id), cx);
        v.state.current = Some(id);
        cx.notify();
    });
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc)
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(leaked)
        .unwrap_or_else(|| panic!("selector {selector} must be rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

#[test]
fn assistant_copy_action_visibility_rules_pure() {
    assert!(copy_action_visible(Role::Assistant, "Assistant answer"));
    assert!(copy_action_visible(Role::User, "User question"));
    assert!(
        !copy_action_visible(Role::System, "System notice: non-tool"),
        "system notes must not show message copy icon"
    );
    assert!(
        !copy_action_visible(Role::Assistant, "⚒ read_file {\"path\":\"a.rs\"}"),
        "raw tool-only rows starting with ⚒ must not show copy icon"
    );
    assert!(
        is_raw_tool_row("⚒ read_file"),
        "hammer prefix is raw tool row"
    );
    assert!(!is_raw_tool_row("Normal assistant answer"));
}

#[gpui::test]
fn assistant_copy_action_click_copies_exact_text_and_feedback(cx: &mut TestAppContext) {
    let expected = "Full assistant reply — строка 1\nLine 2 with **bold** and `code`\nLine 3 end.";
    let (chat, ids) = chat_with_items(vec![
        (Role::User, "Please answer"),
        (Role::Assistant, expected),
    ]);
    let (view, vtc) = open_chat_view(cx, chat);
    let asst_id = ids[1];
    let seq_before = view.read_with(vtc, |v, _| v.state.copy_toast_seq);
    click_selector(vtc, &format!("msg-copy-btn-{asst_id}"));

    let clipboard_text = vtc.read_from_clipboard().and_then(|item| item.text());
    assert_eq!(
        clipboard_text.as_deref(),
        Some(expected),
        "clicking copy icon must put exact full assistant text on clipboard"
    );
    view.read_with(vtc, |v, _| {
        assert_eq!(
            v.state.copy_toast_seq,
            seq_before + 1,
            "copy click must trigger copied toast feedback"
        );
        assert!(
            !v.state.collapsed_messages.contains(&asst_id),
            "copy click must not collapse the assistant bubble"
        );
    });
}

#[gpui::test]
fn assistant_copy_action_absent_on_system_and_raw_tool_rows(cx: &mut TestAppContext) {
    let (chat, ids) = chat_with_items(vec![
        (Role::Assistant, "Visible assistant text answer"),
        (Role::System, "Session notice without tool payload"),
        (Role::User, "User question bubble"),
        (Role::Assistant, "⚒ legacy raw tool row"),
    ]);
    let (_view, vtc) = open_chat_view(cx, chat);
    draw_now(vtc);

    for positive_idx in [0usize, 2usize] {
        let sel = format!("msg-copy-btn-{}", ids[positive_idx]);
        let leaked: &'static str = Box::leak(sel.clone().into_boxed_str());
        assert!(
            vtc.debug_bounds(leaked).is_some(),
            "text bubble {positive_idx} must expose copy button selector {sel}"
        );
    }
    let sys_copy = format!("msg-copy-btn-{}", ids[1]);
    let sys_leak: &'static str = Box::leak(sys_copy.clone().into_boxed_str());
    assert!(
        vtc.debug_bounds(sys_leak).is_none(),
        "0 copy icons on system-only rows"
    );
    let raw_copy = format!("msg-copy-btn-{}", ids[3]);
    let raw_leak: &'static str = Box::leak(raw_copy.clone().into_boxed_str());
    assert!(
        vtc.debug_bounds(raw_leak).is_none(),
        "0 copy icons on raw tool-only rows"
    );
}

#[gpui::test]
fn markdown_table_render_component_has_header_and_aligned_columns(cx: &mut TestAppContext) {
    let table_md = "Here is the summary:\n\n| Metric | Value |\n| :--- | ---: |\n| CPU | 42% |\n| Memory | 81% |\n\nEnd of summary.";
    let (chat, ids) = chat_with_items(vec![(Role::Assistant, table_md)]);
    let (_view, vtc) = open_chat_view(cx, chat);
    let mid = ids[0];
    draw_now(vtc);

    let tbl_key = format!("md-table-{mid}");
    let tbl_sel: &'static str = Box::leak(tbl_key.clone().into_boxed_str());
    let tbl = vtc.debug_bounds(tbl_sel).unwrap_or_else(|| {
        panic!("styled table component {tbl_key} must render in assistant bubble")
    });
    assert!(f32::from(tbl.size.width) > 100.0 && f32::from(tbl.size.height) > 20.0);

    let h0: &'static str = Box::leak(format!("md-table-header-{mid}-0").into_boxed_str());
    let h1: &'static str = Box::leak(format!("md-table-header-{mid}-1").into_boxed_str());
    let b0 = vtc.debug_bounds(h0).expect("header cell 0 bounds");
    let b1 = vtc.debug_bounds(h1).expect("header cell 1 bounds");
    assert_eq!(
        b0.origin.y, b1.origin.y,
        "header cells align on one horizontal row"
    );
    assert!(
        f32::from(b1.origin.x) > f32::from(b0.origin.x),
        "column 1 sits right of column 0"
    );

    let r00: &'static str = Box::leak(format!("md-table-row-{mid}-0-0").into_boxed_str());
    let rb0 = vtc.debug_bounds(r00).expect("first body row cell bounds");
    assert!(
        f32::from(rb0.origin.y) > f32::from(b0.origin.y),
        "body row renders below styled header row"
    );

    let bubble: &'static str = Box::leak(format!("msg-bubble-{mid}").into_boxed_str());
    assert!(
        vtc.debug_bounds(bubble).is_some(),
        "bubble still renders around table"
    );
}

#[gpui::test]
fn markdown_table_render_fence_stays_text_without_table_component(cx: &mut TestAppContext) {
    let fenced = "```text\n| a | b |\n| - | - |\n| 1 | 2 |\n```";
    let (chat, ids) = chat_with_items(vec![(Role::Assistant, fenced)]);
    let (_view, vtc) = open_chat_view(cx, chat);
    let mid = ids[0];
    draw_now(vtc);

    let bubble: &'static str = Box::leak(format!("msg-bubble-{mid}").into_boxed_str());
    assert!(
        vtc.debug_bounds(bubble).is_some(),
        "fenced code bubble renders"
    );
    let tbl_sel: &'static str = Box::leak(format!("md-table-{mid}").into_boxed_str());
    assert!(
        vtc.debug_bounds(tbl_sel).is_none(),
        "pipes inside fenced code must never render as table component"
    );
}
