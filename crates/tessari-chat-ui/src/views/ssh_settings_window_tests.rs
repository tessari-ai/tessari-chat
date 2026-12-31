//! `SH4` headless `RootView` window tests for Settings `SSH` page and Add host flow.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use gpui::{point, px, size, Entity, Modifiers, TestAppContext, VisualTestContext};
use gpui_component::input::InputState;
use tessari_chat_types::{SshConfigCandidate, SshHost};

use super::{ChatStore, RootView};
use crate::app::{Message, NavSection, SettingsScreen};
use crate::ssh_state::{AddHostMode, TAB_CONFIG_LABEL, TAB_MANUAL_LABEL};
use crate::views::ssh_window_store::SshWindowStore;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn bounds_for(
    vtc: &mut VisualTestContext,
    selector: &str,
) -> gpui::Bounds<gpui::Pixels> {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"))
}

pub(super) fn has_bounds(vtc: &mut VisualTestContext, selector: &str) -> bool {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .is_some()
}

pub(super) fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_for(vtc, selector);
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

pub(super) fn overlap_area(a: gpui::Bounds<gpui::Pixels>, b: gpui::Bounds<gpui::Pixels>) -> f32 {
    let ax0 = f32::from(a.origin.x);
    let ay0 = f32::from(a.origin.y);
    let ax1 = ax0 + f32::from(a.size.width);
    let ay1 = ay0 + f32::from(a.size.height);
    let bx0 = f32::from(b.origin.x);
    let by0 = f32::from(b.origin.y);
    let bx1 = bx0 + f32::from(b.size.width);
    let by1 = by0 + f32::from(b.size.height);
    let w = ax1.min(bx1) - ax0.max(bx0);
    let h = ay1.min(by1) - ay0.max(by0);
    if w > 0.0 && h > 0.0 {
        w * h
    } else {
        0.0
    }
}

pub(super) fn set_input(vtc: &mut VisualTestContext, entity: &Entity<InputState>, value: &str) {
    let owned = value.to_string();
    vtc.update(|window, cx| {
        entity.update(cx, |s, cx| s.set_value(owned, window, cx));
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

pub(super) fn read_input(vtc: &mut VisualTestContext, entity: &Entity<InputState>) -> String {
    entity.read_with(vtc, |s, _| s.value().to_string())
}

pub(super) fn fixture_host(id: &str, name: &str) -> SshHost {
    SshHost {
        id: id.to_string(),
        name: name.to_string(),
        hostname: "10.0.0.42".to_string(),
        port: 22,
        username: "ubuntu".to_string(),
        identity_file: None,
        added_from_config: false,
    }
}

pub(super) fn fixture_candidate() -> SshConfigCandidate {
    SshConfigCandidate {
        alias: "github.com".to_string(),
        hostname: "github.com".to_string(),
        port: 22,
        username: "boogvar".to_string(),
        identity_file: None,
    }
}

pub(super) fn mount_ssh(
    cx: &mut TestAppContext,
    hosts: Vec<SshHost>,
    candidates: Vec<SshConfigCandidate>,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<SshWindowStore>,
) {
    cx.update(gpui_component::init);
    let chat = crate::views::test_store::sample_chat(1);
    let store = Arc::new(SshWindowStore::new(chat, hosts, candidates));
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Context), cx);
    });
    vtc.simulate_resize(size(px(1000.0), px(800.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
}

#[gpui::test]
fn sh4_window_ssh_settings_rail_empty_state_config_tab_add_and_dedupe(cx: &mut TestAppContext) {
    let (_view, vtc, store) = mount_ssh(cx, Vec::new(), vec![fixture_candidate()]);
    click_selector(vtc, "settings-nav-SSH");

    assert_eq!(
        _view.read_with(vtc, |v, _| v.state.settings_screen),
        SettingsScreen::Ssh,
        "rail click selects SSH settings screen"
    );
    let rail_ssh = bounds_for(vtc, "settings-nav-SSH");
    let rail_mcp = bounds_for(vtc, "settings-nav-MCP");
    assert_eq!(
        overlap_area(rail_ssh, rail_mcp),
        0.0,
        "SSH rail tab never overlaps MCP tab"
    );
    assert!(f32::from(rail_ssh.size.height) > 0.0);

    let empty_card = bounds_for(vtc, "ssh-empty-card");
    assert!(f32::from(empty_card.size.width) > 0.0);
    bounds_for(vtc, "ssh-empty-title");
    bounds_for(vtc, "ssh-empty-helper");
    let add_btn = bounds_for(vtc, "ssh-add-host-btn");
    assert_eq!(
        overlap_area(empty_card, add_btn),
        0.0,
        "Add host button never overlaps empty card"
    );

    let nav = crate::app::sidebar_more_nav();
    assert_eq!(nav.len(), 4);
    assert_eq!(
        nav.iter().map(|(_, l, _)| *l).collect::<Vec<_>>(),
        vec!["Engines", "Skills", "Server", "Providers"]
    );

    click_selector(vtc, "ssh-add-host-btn");
    assert_eq!(
        _view.read_with(vtc, |v, _| v.ssh_ui.add_mode),
        AddHostMode::FromConfig,
        "Add from ~/.ssh/config is default active tab"
    );
    let t_cfg = bounds_for(vtc, "ssh-tab-config");
    let t_man = bounds_for(vtc, "ssh-tab-manual");
    assert_eq!(
        overlap_area(t_cfg, t_man),
        0.0,
        "segmented tabs do not overlap"
    );
    assert!(f32::from(t_cfg.size.width) > 0.0 && f32::from(t_man.size.width) > 0.0);
    bounds_for(vtc, "ssh-refresh-config");

    click_selector(vtc, "ssh-add-cand-github.com");
    assert_eq!(
        store.import_count(),
        1,
        "fixture config host added exactly once"
    );
    assert_eq!(store.host_count(), 1);
    let added_b = bounds_for(vtc, "ssh-added-github.com");
    assert!(f32::from(added_b.size.width) > 0.0);
    assert!(
        !has_bounds(vtc, "ssh-add-cand-github.com"),
        "Add button replaced by Added text"
    );
    click_selector(vtc, "ssh-added-github.com");
    assert_eq!(
        store.import_count(),
        1,
        "clicking Added text triggers 0 extra imports"
    );
    assert_eq!(store.host_count(), 1);

    click_selector(vtc, "ssh-back-btn");
    assert_eq!(store.host_count(), 1);
    let h = store
        .hosts
        .lock()
        .map(|h| h[0].clone())
        .unwrap_or_else(|_| panic!("lock"));
    assert_eq!(store.hosts.lock().map(|h| h.len()).unwrap_or(0), 1);
    bounds_for(vtc, &format!("ssh-host-card-{}", h.id));
    bounds_for(vtc, &format!("ssh-status-{}", h.id));
    assert_eq!(
        _view.read_with(vtc, |v, _| v.ssh_ui.status_text(&h.id)),
        "Not tested"
    );
    let _ = (TAB_CONFIG_LABEL, TAB_MANUAL_LABEL);
}

#[gpui::test]
fn sh4_window_add_manually_invalid_port_error_zero_saves_then_valid_save(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_ssh(cx, Vec::new(), Vec::new());
    click_selector(vtc, "settings-nav-SSH");
    click_selector(vtc, "ssh-add-host-btn");
    click_selector(vtc, "ssh-tab-manual");
    assert_eq!(
        view.read_with(vtc, |v, _| v.ssh_ui.add_mode),
        AddHostMode::Manual
    );

    let name_in = view.read_with(vtc, |v, _| v.ssh_inputs.name.clone());
    let host_in = view.read_with(vtc, |v, _| v.ssh_inputs.hostname.clone());
    let port_in = view.read_with(vtc, |v, _| v.ssh_inputs.port.clone());
    let user_in = view.read_with(vtc, |v, _| v.ssh_inputs.username.clone());
    set_input(vtc, &name_in, "manual-box");
    set_input(vtc, &host_in, "10.20.30.40");
    set_input(vtc, &port_in, "99999");
    set_input(vtc, &user_in, "dev");

    click_selector(vtc, "ssh-manual-save");
    assert_eq!(
        store.manual_count(),
        0,
        "invalid port must call store save 0 times"
    );
    assert_eq!(store.host_count(), 0, "invalid port saved 0 hosts");
    bounds_for(vtc, "ssh-manual-error");
    assert_eq!(
        read_input(vtc, &port_in),
        "99999",
        "user port input preserved on validation error"
    );
    let err_txt = view
        .read_with(vtc, |v, _| v.ssh_ui.manual_error.clone())
        .unwrap_or_default()
        .to_lowercase();
    assert!(
        err_txt.contains("port"),
        "inline error names port: {err_txt}"
    );

    set_input(vtc, &port_in, "2202");
    click_selector(vtc, "ssh-manual-save");
    assert_eq!(store.manual_count(), 1, "valid manual form saves once");
    assert_eq!(store.host_count(), 1);
    assert!(
        !view.read_with(vtc, |v, _| v.ssh_ui.adding_view),
        "returns to hosts page"
    );
    let h = store
        .hosts
        .lock()
        .map(|h| h[0].clone())
        .unwrap_or_else(|_| panic!("lock"));
    assert_eq!(h.port, 2202);
    bounds_for(vtc, &format!("ssh-host-card-{}", h.id));
}

#[gpui::test]
fn sh4_window_host_status_probe_non_color_and_delete_confirmation(cx: &mut TestAppContext) {
    let hid = "00000000-0000-4000-8000-000000000099".to_string();
    let (view, vtc, store) = mount_ssh(cx, vec![fixture_host(&hid, "prod1")], Vec::new());
    click_selector(vtc, "settings-nav-SSH");
    assert_eq!(
        view.read_with(vtc, |v, _| v.ssh_ui.status_text(&hid)),
        "Not tested"
    );
    bounds_for(vtc, &format!("ssh-status-{hid}"));

    click_selector(vtc, &format!("ssh-test-{hid}"));
    assert_eq!(
        view.read_with(vtc, |v, _| v.ssh_ui.status_text(&hid)),
        "Connected"
    );

    store.probe_fail.store(true, Ordering::SeqCst);
    click_selector(vtc, &format!("ssh-test-{hid}"));
    let st_err = view.read_with(vtc, |v, _| v.ssh_ui.status_text(&hid));
    assert!(
        st_err.starts_with("Error: ") && st_err.contains("Permission denied"),
        "{st_err}"
    );

    click_selector(vtc, &format!("ssh-delete-{hid}"));
    assert_eq!(store.delete_count(), 0, "Delete click only opens confirm");
    bounds_for(vtc, &format!("ssh-confirm-delete-{hid}"));
    click_selector(vtc, &format!("ssh-cancel-delete-{hid}"));
    assert_eq!(store.delete_count(), 0);
    assert_eq!(store.host_count(), 1);
    assert!(!has_bounds(vtc, &format!("ssh-confirm-delete-{hid}")));

    click_selector(vtc, &format!("ssh-delete-{hid}"));
    click_selector(vtc, &format!("ssh-confirm-delete-{hid}"));
    assert_eq!(store.delete_count(), 1, "confirmed delete calls store once");
    assert_eq!(store.host_count(), 0);
    bounds_for(vtc, "ssh-empty-card");

    let src = include_str!("settings_ssh.rs");
    let add_src = include_str!("settings_ssh_add.rs");
    assert!(
        add_src.contains("page_tab_button"),
        "Add host tabs use shared page_tab_button"
    );
    let block = concat!("block", "_on");
    for file_src in [
        src,
        add_src,
        include_str!("settings_ssh_bridge.rs"),
        include_str!("ssh_location_view.rs"),
    ] {
        assert!(!file_src.contains(".w_fit(") && !file_src.contains(".w_auto("));
        assert!(!file_src.contains(block));
    }
}
