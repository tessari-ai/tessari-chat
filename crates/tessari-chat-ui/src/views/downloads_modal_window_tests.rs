//! Window and pure geometry tests for the redesigned Downloads modal (C22).

use std::sync::Arc;

use gpui::{px, Entity, TestAppContext, VisualTestContext};

use super::root::render_1::{
    download_track_width, downloads_panel_width, progress_fill_width, DOWNLOADS_CLOSE_GLYPH,
};
use crate::app::ActiveDownload;
use crate::views::test_store::FakeStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(leaked)
        .unwrap_or_else(|| panic!("selector '{selector}' bounds missing"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn bounds_of(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    vtc.debug_bounds(leaked)
        .unwrap_or_else(|| panic!("selector '{selector}' bounds missing"))
}

fn active_download(key: &str, ratio_downloaded: u64) -> ActiveDownload {
    ActiveDownload {
        key: key.to_string(),
        file_name: "qwen4-35b-a3b-compact.gguf".to_string(),
        engine: "Strata".to_string(),
        downloaded: ratio_downloaded,
        total: Some(28_000_000_000),
        started_millis: 0,
        done: false,
    }
}

fn mount_downloads(
    cx: &mut TestAppContext,
    width: f32,
    height: f32,
) -> (Entity<RootView>, &mut VisualTestContext) {
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(px(width), px(height)));
    view.update(vtc, |v, cx| {
        v.state
            .downloads
            .push(active_download("dl-active", 6_160_000_000));
        v.state.downloads.push(ActiveDownload {
            key: "dl-done".to_string(),
            file_name: "small-model.gguf".to_string(),
            engine: "llama.cpp".to_string(),
            downloaded: 1_000_000_000,
            total: Some(1_000_000_000),
            started_millis: 0,
            done: true,
        });
        v.state.show_downloads = true;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[test]
fn downloads_modal_pure_geometry_helpers_contract() {
    assert_eq!(DOWNLOADS_CLOSE_GLYPH, "\u{2715}");
    let w_wide = downloads_panel_width(2200.0);
    assert_eq!(w_wide, 760.0, "wide viewport uses bounded max modal width");
    assert_eq!(downloads_panel_width(1360.0), 760.0);
    let w_narrow = downloads_panel_width(600.0);
    assert!(
        (400.0..=600.0 * 0.94).contains(&w_narrow),
        "narrow viewport width bounded: {w_narrow}"
    );
    let track = download_track_width(w_wide);
    assert!(track >= 500.0, "track spans modal body width, got {track}");
    assert!(
        (track - (w_wide - 32.0)).abs() < 0.01,
        "track equals panel inner width: {track}"
    );
    assert!((progress_fill_width(600.0, 0.22) - 132.0).abs() < 0.01);
    assert!(
        (progress_fill_width(600.0, 1.5) - 600.0).abs() < 0.01,
        "ratio > 1 clamped to track width"
    );
    assert_eq!(
        progress_fill_width(600.0, -0.2),
        0.0,
        "negative ratio clamped to zero"
    );
}

#[gpui::test]
fn downloads_modal_x_close_wide_progress_and_resize_stay_bounded(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let (view, vtc) = mount_downloads(cx, 1360.0, 860.0);

    assert_eq!(DOWNLOADS_CLOSE_GLYPH, "\u{2715}");
    let close_btn = bounds_of(vtc, "close-downloads");
    assert!(
        close_btn.size.width <= px(32.0) && close_btn.size.height <= px(32.0),
        "compact square X close control, not wide text button: {close_btn:?}"
    );
    let panel = bounds_of(vtc, "downloads-modal-panel");
    assert!(
        panel.origin.x >= px(0.0) && panel.size.width <= px(800.0),
        "panel bounded: {panel:?}"
    );
    assert!(
        panel.size.width >= px(600.0),
        "modal has table-like width: {:?}",
        panel.size.width
    );

    let track = bounds_of(vtc, "download-progress-track-0");
    let fill = bounds_of(vtc, "download-progress-fill-0");
    assert!(
        track.size.width >= px(500.0),
        "progress track wide and visible: {:?}",
        track.size.width
    );
    assert!(
        track.size.height >= px(8.0),
        "progress track height clearly visible"
    );
    let ratio = 6_160_000_000.0 / 28_000_000_000.0;
    let expected_fill = (f32::from(track.size.width) as f64 * ratio) as f32;
    assert!(
        (f32::from(fill.size.width) - expected_fill).abs() <= 1.0,
        "fill width proportional to ratio: fill={} expected={expected_fill}",
        fill.size.width
    );
    assert!(
        track.origin.x >= panel.origin.x
            && (track.origin.x + track.size.width) <= (panel.origin.x + panel.size.width)
    );
    assert!(
        (f32::from(fill.origin.x) - f32::from(track.origin.x)).abs() <= 1.0,
        "fill starts at track left"
    );

    let cancel = bounds_of(vtc, "cancel-dl-active");
    assert!(
        cancel.origin.y + cancel.size.height <= track.origin.y + px(1.0),
        "Cancel sits on row header above full-width track, never overlapping it"
    );
    assert!(cancel.origin.x + cancel.size.width <= panel.origin.x + panel.size.width);
    assert!(
        vtc.debug_bounds("cancel-dl-done").is_none(),
        "completed download has no Cancel button"
    );

    // Resize wider than modal max: panel width must stay bounded and centered, never shift off screen.
    vtc.simulate_resize(gpui::size(px(2200.0), px(1200.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    let panel2 = bounds_of(vtc, "downloads-modal-panel");
    let track2 = bounds_of(vtc, "download-progress-track-0");
    assert!(
        panel2.size.width <= px(800.0),
        "panel width capped after wide resize: {:?}",
        panel2.size.width
    );
    assert!(panel2.origin.x >= px(0.0) && panel2.origin.x + panel2.size.width <= px(2200.0));
    assert!(
        ((f32::from(panel2.origin.x) + f32::from(panel2.size.width) / 2.0) - 1100.0).abs() < 2.0,
        "panel stays centered: {panel2:?}"
    );
    assert!(track2.size.width >= px(500.0));

    // Resize narrow: panel stays inside viewport without clipping off-screen.
    vtc.simulate_resize(gpui::size(px(700.0), px(700.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    let panel3 = bounds_of(vtc, "downloads-modal-panel");
    assert!(
        panel3.origin.x >= px(0.0) && panel3.origin.x + panel3.size.width <= px(700.0),
        "narrow resize keeps panel on screen: {panel3:?}"
    );

    click_selector(vtc, "close-downloads");
    assert!(
        !view.read_with(vtc, |v, _| v.state.show_downloads),
        "X close button closes downloads modal"
    );
    assert!(vtc.debug_bounds("downloads-modal-panel").is_none());
}

#[gpui::test]
fn downloads_modal_cancel_button_removes_only_clicked_download(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let (view, vtc) = mount_downloads(cx, 1280.0, 860.0);

    click_selector(vtc, "cancel-dl-active");
    let remaining = view.read_with(vtc, |v, _| {
        v.state
            .downloads
            .iter()
            .map(|d| d.key.clone())
            .collect::<Vec<_>>()
    });
    assert_eq!(remaining, vec!["dl-done".to_string()]);
    assert!(
        view.read_with(vtc, |v, _| v.state.show_downloads),
        "modal stays open after cancelling one download"
    );
}
