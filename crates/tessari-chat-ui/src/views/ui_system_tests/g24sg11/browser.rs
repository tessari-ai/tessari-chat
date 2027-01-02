//! Window tests for `browser_control` foreground guard, URL policy commands and bridge wake (`T-26`).

use std::time::Duration;

use crate::uipanelbridge::{UiPanelBridgeHandle, UiPanelCommand};
use crate::views::preview_panel::NativePreviewCommand;
use crate::views::workspace_panel::model::WorkspaceTab;
use crate::views::RootView;

use super::{draw_now, mount_two_chats};

fn apply_cmd(
    view: &gpui::Entity<RootView>,
    vtc: &mut gpui::VisualTestContext,
    owner: &str,
    cmd: UiPanelCommand,
) -> Result<String, String> {
    let owner_owned = owner.to_string();
    view.update(vtc, |v, cx| {
        v.apply_ui_panel_command_for_chat(&owner_owned, cmd, cx)
    })
}

#[gpui::test]
fn browser_control_foreground_guard_blocks_background_chat_and_child_of_background(
    cx: &mut gpui::TestAppContext,
) {
    let (view, vtc, fg, bg) = mount_two_chats(cx);
    let fg_str = fg.to_string();
    let bg_str = bg.to_string();

    let r_bg = apply_cmd(
        &view,
        vtc,
        &bg_str,
        UiPanelCommand::BrowserNavigate("https://example.com/child-of-bg".to_string()),
    );
    assert!(
        r_bg.is_err(),
        "browser_control background chat and child of background must be refused"
    );
    if let Err(e) = &r_bg {
        assert!(
            e.contains("foreground") && e.contains("BROWSER_FOREIGN_SESSION"),
            "browser background refusal must name foreground and BROWSER_FOREIGN_SESSION, got: {e}"
        );
    }
    let snap_after_bg = view.read_with(vtc, |v, _| {
        (
            v.workspace_panel.tab,
            v.preview_open,
            v.preview_url.clone(),
            v.preview_next_action.clone(),
        )
    });
    assert!(
        !snap_after_bg.1,
        "background browser navigate must not open preview panel"
    );
    assert!(
        snap_after_bg.2.is_none(),
        "background browser navigate must not change preview_url"
    );

    // Child of foreground passes explicit root chat_id owner via ui_owner_chat_id lineage.
    let r_fg = apply_cmd(
        &view,
        vtc,
        &fg_str,
        UiPanelCommand::BrowserNavigate("https://example.com/docs".to_string()),
    );
    assert!(
        r_fg.is_ok(),
        "foreground child with root chat owner must navigate Ok: {r_fg:?}"
    );
    assert_eq!(
        RootView::preview_next_for_browser(
            &UiPanelCommand::BrowserNavigate("x".to_string()),
            "https://example.com/docs"
        ),
        Some(NativePreviewCommand::Load(
            "https://example.com/docs".to_string()
        )),
        "pure mapper BrowserNavigate must map to NativePreviewCommand::Load(normalized_url)"
    );
    for (cmd, expected) in [
        (UiPanelCommand::BrowserBack, NativePreviewCommand::Back),
        (
            UiPanelCommand::BrowserForward,
            NativePreviewCommand::Forward,
        ),
        (UiPanelCommand::BrowserReload, NativePreviewCommand::Reload),
    ] {
        assert_eq!(
            RootView::preview_next_for_browser(&cmd, ""),
            Some(expected),
            "pure mapper must map history command to matching NativePreviewCommand"
        );
    }
    assert_eq!(
        RootView::preview_next_for_browser(&UiPanelCommand::BrowserClose, ""),
        None,
        "pure mapper BrowserClose maps to None (panel close path)"
    );

    for _ in 0..3 {
        vtc.run_until_parked();
    }
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.sync_preview_address_input(window, cx);
        });
    });
    let s1 = view.read_with(vtc, |v, cx| {
        (
            v.workspace_panel.tab,
            v.preview_open,
            v.preview_url.clone(),
            v.preview_address.read(cx).value().to_string(),
        )
    });
    assert_eq!(
        s1.0,
        WorkspaceTab::Browser,
        "BrowserNavigate must select Browser tab"
    );
    assert!(s1.1, "BrowserNavigate must set preview_open");
    assert_eq!(
        s1.2,
        Some("https://example.com/docs".to_string()),
        "preview_url must be normalized URL"
    );
    assert_eq!(
        s1.3,
        "https://example.com/docs".to_string(),
        "BrowserNavigate must sync normalized URL into preview address input"
    );

    for cmd in [
        UiPanelCommand::BrowserBack,
        UiPanelCommand::BrowserForward,
        UiPanelCommand::BrowserReload,
    ] {
        let r = apply_cmd(&view, vtc, &fg_str, cmd);
        assert!(r.is_ok(), "history command must return Ok: {r:?}");
        assert_eq!(
            view.read_with(vtc, |v, _| v.preview_url.clone()),
            Some("https://example.com/docs".to_string()),
            "history navigation keeps current preview_url state"
        );
    }

    // Bare host normalization via exact normalize_preview_url in UI bridge.
    let bare = apply_cmd(
        &view,
        vtc,
        &fg_str,
        UiPanelCommand::BrowserNavigate("example.com/bare".to_string()),
    );
    assert!(
        bare.is_ok(),
        "bare host must normalize via https in UI bridge: {bare:?}"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.preview_url.clone()),
        Some("https://example.com/bare".to_string()),
        "bare host example.com/bare must normalize to https://example.com/bare"
    );

    // Unsafe scheme rejected at UI bridge normalize_preview_url too (defense in depth).
    let before_bad = view.read_with(vtc, |v, _| {
        (v.preview_next_action.clone(), v.preview_url.clone())
    });
    let bad = apply_cmd(
        &view,
        vtc,
        &fg_str,
        UiPanelCommand::BrowserNavigate("javascript:alert(1)".to_string()),
    );
    assert!(
        bad.is_err(),
        "UI bridge must refuse javascript: URL even if called directly"
    );
    let after_bad = view.read_with(vtc, |v, _| {
        (
            v.preview_next_action.clone(),
            v.preview_url.clone(),
            v.preview_error.clone(),
        )
    });
    assert_eq!(
        after_bad.0, before_bad.0,
        "refused URL must leave preview_next_action untouched"
    );
    assert_eq!(
        after_bad.1, before_bad.1,
        "refused URL must leave preview_url untouched"
    );
    assert!(
        after_bad.2.is_some(),
        "refused URL must set visible preview_error"
    );

    // Close hides preview panel without deleting or clearing URL state.
    let close_r = apply_cmd(&view, vtc, &fg_str, UiPanelCommand::BrowserClose);
    assert!(close_r.is_ok(), "BrowserClose must return Ok");
    let after_close = view.read_with(vtc, |v, _| (v.preview_open, v.preview_url.clone()));
    assert!(!after_close.0, "BrowserClose must set preview_open=false");
    assert_eq!(
        after_close.1,
        Some("https://example.com/bare".to_string()),
        "BrowserClose keeps preview_url metadata"
    );
}

#[gpui::test]
fn uipanel_bridge_window_drain_applies_on_ui_thread(cx: &mut gpui::TestAppContext) {
    // Pure swap-drain contract on a standalone handle.
    let standalone = UiPanelBridgeHandle::shared();
    let rx0 = standalone.enqueue("chat-a", UiPanelCommand::BrowserBack);
    let first = standalone.drain_items();
    assert_eq!(first.len(), 1, "first drain_items must return queued item");
    assert_eq!(
        standalone.drain_items().len(),
        0,
        "second drain_items must be empty after swap-drain"
    );
    drop(first);
    assert!(
        rx0.try_recv().is_err(),
        "dropping item drops reply sender (caller sees closed/err)"
    );

    // Real RootView wake task applies enqueued item and replies. Enqueued on GPUI test thread
    // so TestScheduler is never woken from an external OS thread (OS worker port relay tested in app crate).
    let (view, vtc, fg, _bg) = mount_two_chats(cx);
    let bridge = view.read_with(vtc, |v, _| v.ui_panel_bridge.clone());
    let fg_str = fg.to_string();

    let reply_rx = bridge.enqueue(
        fg_str,
        UiPanelCommand::BrowserNavigate("https://example.com/wake".to_string()),
    );

    let mut got_reply = None;
    for _ in 0..50 {
        vtc.run_until_parked();
        draw_now(vtc);
        if let Ok(res) = reply_rx.try_recv() {
            got_reply = Some(res);
            break;
        }
        std::thread::park_timeout(Duration::from_millis(1));
    }

    assert!(
        matches!(got_reply, Some(Ok(ref s)) if !s.is_empty()),
        "ui panel bridge wake drain must send Ok reply on UI thread, got {got_reply:?}"
    );
    let preview_url = view.read_with(vtc, |v, _| v.preview_url.clone());
    assert_eq!(
        preview_url,
        Some("https://example.com/wake".to_string()),
        "wake-drained browser command must update RootView preview_url"
    );
}

#[test]
fn ui_panel_present_item_target_and_summary_non_empty() {
    use crate::tool_blocks::{CallStatus, ToolCallItem};
    use crate::tool_presenters::present_item;

    for (name, target) in [
        ("sidebar_control", "sidebar set_width"),
        ("open_file_in_panel", "src/main.rs"),
        ("browser_control", "browser navigate https://example.com"),
    ] {
        let item = ToolCallItem {
            key: format!("k-{name}"),
            result_message_id: None,
            call_id: Some(format!("c-{name}")),
            name: name.to_string(),
            verb: "Run".to_string(),
            target: target.to_string(),
            status: CallStatus::Done,
            output: format!("ok {name}"),
            size_label: None,
            arguments: "{}".to_string(),
        };
        let row = present_item(&item, false);
        assert!(!row.summary.is_empty(), "summary non-empty for {name}");
        assert_eq!(row.summary, target, "summary target match for {name}");
    }
}
