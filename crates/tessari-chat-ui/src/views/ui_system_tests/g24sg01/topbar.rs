//! SG-01 top-bar toggle, tps badge and search shortcut tests.

use super::{click_selector, draw_now, mount_root, theme_for, TpsHarness};
use crate::theme::ThemePalette;
use crate::views::stats::{top_bar_model_font_px, TOP_BAR_TPS_BADGE_W_PX, TOP_BAR_TPS_FONT_PX};
use crate::views::test_store::{self};
use gpui::{px, size, TestAppContext};

#[test]
fn topbar_left_sidebar_toggle_matches_right_panel_toggle_and_sidebar_body_has_none() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_root(
        &mut cx,
        vec![test_store::sample_chat(2)],
        Vec::new(),
        ThemePalette::ClassicDark,
    );

    let left = vtc
        .debug_bounds("topbar-left-sidebar-toggle")
        .expect("topbar-left-sidebar-toggle rendered in top-left header");
    let right = vtc
        .debug_bounds("preview-panel-toggle-btn")
        .expect("right preview-panel-toggle-btn rendered");
    assert!(
        (f32::from(left.size.width) - f32::from(right.size.width)).abs() < 0.5,
        "left and right toggles share outer width: {:?} vs {:?}",
        left.size,
        right.size
    );
    assert!(
        (f32::from(left.size.height) - f32::from(right.size.height)).abs() < 0.5,
        "left and right toggles share outer height"
    );
    assert!(
        f32::from(left.origin.x) >= 72.0 && f32::from(left.origin.x) <= 98.0,
        "left toggle sits beside traffic lights (x in 72..=98), got x={:?}",
        left.origin.x
    );
    assert!(
        f32::from(left.origin.y) >= 8.0 && f32::from(left.origin.y + left.size.height) <= 40.0,
        "left toggle lives in traffic-light band above sidebar panel, got y={:?}",
        left.origin.y
    );
    assert!(
        vtc.debug_bounds("sidebar-collapse-button").is_none(),
        "0 old in-sidebar collapse button inside sidebar body"
    );
    assert!(
        vtc.debug_bounds("glass-rail-expand").is_none(),
        "0 old rail expand bubble inside sidebar body"
    );
    vtc.simulate_accessibility_activation();
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    assert!(
        vtc.update(|w, _| w.is_a11y_active()),
        "a11y active before reading toggle a11y tree"
    );
    let aj1 = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    assert!(
        aj1.contains("\"role\"") && aj1.contains("Toggle sidebar"),
        "a11y JSON populated with toggle label, len={}",
        aj1.len()
    );
    assert_eq!(
        aj1.matches("Toggle sidebar").count(),
        1,
        "a11y tree exposes exactly one accessible Toggle sidebar button"
    );

    click_selector(vtc, "topbar-left-sidebar-toggle");
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_collapsed),
        "clicking new top-left toggle collapses sidebar"
    );
    assert!(
        vtc.debug_bounds("glass-rail-capsule").is_some(),
        "collapsed rail capsule shown"
    );
    assert!(
        vtc.debug_bounds("topbar-left-sidebar-toggle").is_some(),
        "single toggle remains present in collapsed mode"
    );
    assert!(
        vtc.debug_bounds("sidebar-collapse-button").is_none()
            && vtc.debug_bounds("glass-rail-expand").is_none(),
        "still 0 in-sidebar/rail toggle buttons in collapsed mode"
    );

    click_selector(vtc, "topbar-left-sidebar-toggle");
    assert!(
        !view.read_with(vtc, |v, _| v.state.sidebar_collapsed),
        "second click expands sidebar back"
    );
    assert!(
        vtc.debug_bounds("sidebar-glass-panel").is_some(),
        "expanded sidebar restored"
    );
}

#[test]
fn topbar_tokens_per_sec_fixed_width_right_aligned_and_model_name_larger() {
    assert!(
        top_bar_model_font_px() >= TOP_BAR_TPS_FONT_PX,
        "model name font size >= tokens/sec font size ({} vs {TOP_BAR_TPS_FONT_PX})",
        top_bar_model_font_px()
    );
    assert_eq!(TOP_BAR_TPS_FONT_PX, 13.0, "tps font keeps 13px base");

    let mut cx = TestAppContext::single();
    cx.update(gpui_component::init);
    let theme = theme_for(ThemePalette::ClassicDark);
    let (hv, vtc) = cx.add_window_view(|_w, _cx| TpsHarness { rate: 1.2, theme });
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(800.0), px(200.0)));
    draw_now(vtc);

    let mut widths = Vec::new();
    let mut text_rights = Vec::new();
    for rate in [1.2_f64, 123.4_f64, 99999.9_f64] {
        hv.update(vtc, |h, cx| {
            h.rate = rate;
            cx.notify();
        });
        vtc.run_until_parked();
        draw_now(vtc);
        let b = vtc
            .debug_bounds("top-bar-tps")
            .expect("top-bar-tps badge bounds");
        let t = vtc
            .debug_bounds("top-bar-tps-value")
            .expect("top-bar-tps-value inner text bounds");
        let bw = f32::from(b.size.width);
        let badge_right = f32::from(b.origin.x) + bw;
        let text_right = f32::from(t.origin.x) + f32::from(t.size.width);
        assert!(
            (bw - TOP_BAR_TPS_BADGE_W_PX).abs() < 0.5,
            "badge width fixed at {TOP_BAR_TPS_BADGE_W_PX} for rate {rate}, got {bw}"
        );
        assert!(
            f32::from(t.size.width) < bw,
            "text {rate} tok/s fits inside fixed badge width {bw}, got text width {}",
            t.size.width
        );
        assert!((badge_right - text_right).abs() <= 1.5, "text right edge aligned to badge right padding for {rate}: badge_right={badge_right}, text_right={text_right}");
        widths.push(bw);
        text_rights.push(text_right);
    }
    assert!(
        widths.windows(2).all(|w| (w[0] - w[1]).abs() < 0.01),
        "badge width never changes across values {widths:?}"
    );
    assert!(
        text_rights.windows(2).all(|r| (r[0] - r[1]).abs() < 0.01),
        "text right edge never shifts across values {text_rights:?}"
    );
}

#[test]
fn topbar_has_no_search_messages_button_and_palette_still_opens_search() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_root(
        &mut cx,
        vec![test_store::sample_chat(2)],
        Vec::new(),
        ThemePalette::ClassicDark,
    );

    assert!(
        vtc.debug_bounds("chat-msg-search-open-button").is_none(),
        "top-bar Search messages button selector absent"
    );
    assert!(
        vtc.debug_bounds("global-top-bar").is_some()
            && vtc.debug_bounds("status-bar-model-link").is_some()
            && vtc.debug_bounds("top-bar-tps").is_some(),
        "rest of top bar cluster still rendered"
    );
    vtc.simulate_accessibility_activation();
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    assert!(
        vtc.update(|w, _| w.is_a11y_active()),
        "a11y active before checking removed search button label"
    );
    let aj = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    assert!(
        aj.contains("Toggle sidebar"),
        "positive control label present in a11y JSON (non-vacuous check), len={}",
        aj.len()
    );
    assert!(
        !aj.contains("Search messages in chats"),
        "a11y tree has no top-bar Search messages button label"
    );

    let fh = view.read_with(vtc, |v, cx| gpui::Focusable::focus_handle(&v.composer, cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    vtc.run_until_parked();
    let wh = vtc.update(|w, _| w.window_handle());
    vtc.cx.simulate_keystrokes(wh, "secondary-k");
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("chat-msg-search-panel").is_some(),
        "Cmd+K keyboard shortcut still opens message search overlay after removing topbar button"
    );

    vtc.cx.simulate_keystrokes(wh, "escape");
    vtc.run_until_parked();
    draw_now(vtc);
    view.update(vtc, |v, cx| v.open_chat_msg_search(cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("chat-msg-search-panel").is_some(),
        "open_chat_msg_search action path opens search overlay"
    );
}
