//! Shared GPUI window test helpers for pack downloads and Settings Downloads tests.

use std::sync::Arc;

use gpui::{px, size, Entity, TestAppContext, VisualTestContext};

use super::pack_test_store::PackScriptStore;
use crate::app::{Message, NavSection};
use crate::download_history::DownloadHistoryEntry;
use crate::model_packs::EnginePackSpec;
use crate::views::root::DownloadEvent;
use crate::views::RootView;

pub(crate) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(crate) fn has_sel(vtc: &mut VisualTestContext, selector: &str) -> bool {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    vtc.debug_bounds(leaked).is_some()
}

pub(crate) fn bounds_of(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    vtc.debug_bounds(leaked)
        .unwrap_or_else(|| panic!("expected bounds for {selector}"))
}

pub(crate) fn click(vtc: &mut VisualTestContext, selector: &str) {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(leaked)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

pub(crate) fn mount_pack_view(
    cx: &mut TestAppContext,
    store: Arc<PackScriptStore>,
    nav: NavSection,
) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    vtc.simulate_resize(size(px(1700.0), px(3800.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(nav), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

pub(crate) fn mount_settings_view(
    cx: &mut TestAppContext,
    store: Arc<PackScriptStore>,
) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(860.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
    });
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc)
}

pub(crate) fn ok_pack_script(spec: &EnginePackSpec) -> Vec<Result<DownloadEvent, String>> {
    let total = spec.total_bytes();
    vec![
        Ok(DownloadEvent::Total { total }),
        Ok(DownloadEvent::Progress {
            downloaded: total / 2,
        }),
        Ok(DownloadEvent::Progress { downloaded: total }),
        Ok(DownloadEvent::Finished),
    ]
}

pub(crate) fn sample_entry(
    id: &str,
    title: &str,
    status: crate::download_history::DownloadHistoryStatus,
    finished_ms: i64,
) -> DownloadHistoryEntry {
    DownloadHistoryEntry {
        id: id.to_string(),
        key: format!("k-{id}"),
        title: title.to_string(),
        engine: "qwen4_fast".to_string(),
        source: "chenwainuo/Qwen4-35B-A3B-qwen4_fast".to_string(),
        dest_path: "/tmp/models/qwen4-fast/Qwen4-35B-A3B-iq3_xxs".to_string(),
        status,
        downloaded_bytes: 2_500_000_000,
        total_bytes: 27_006_385_534,
        started_at_ms: finished_ms - 60_000,
        finished_at_ms: finished_ms,
    }
}
