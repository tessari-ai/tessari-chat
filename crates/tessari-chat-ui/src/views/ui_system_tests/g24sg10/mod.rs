//! GPUI window tests for GOAL-024 SG-10 (C18 sidebar resize and sidebar_control).

use crate::app::NavSection;
use crate::theme::ThemePalette;
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};
use gpui::{px, size, Modifiers, Point, TestAppContext, VisualTestContext};
use std::sync::Arc;

mod controls;
mod drag;
mod tool;

const SENTINEL_MODELS_DIR: &str = "SG10_SENTINEL_UNTOUCHED_MODELS_DIR";

pub(super) fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn mount_root(
    cx: &mut TestAppContext,
) -> (
    Arc<FakeStore>,
    gpui::Entity<RootView>,
    &mut VisualTestContext,
) {
    let ch = test_store::sample_chat(2);
    let cid = ch.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(ch.clone(), Vec::new()));
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1440.0), px(960.0)));
    view.update(vtc, |v, cx| {
        v.state.chats = vec![ch];
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        v.state.app_settings.appearance.theme_palette = ThemePalette::ClassicDark;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (store, view, vtc)
}

/// Plants a marker in the store's saved settings row; any `save_app_settings` call overwrites it.
pub(super) fn plant_sentinel(store: &FakeStore) {
    let _ = store.app_settings.lock().map(|mut g| {
        g.models_dir = SENTINEL_MODELS_DIR.to_string();
    });
}

pub(super) fn sentinel_intact(store: &FakeStore) -> bool {
    store
        .app_settings
        .lock()
        .map(|g| g.models_dir == SENTINEL_MODELS_DIR)
        .unwrap_or(false)
}

pub(super) fn try_click(vtc: &mut VisualTestContext, sel: &str, msg: &str) -> Point<gpui::Pixels> {
    draw_now(vtc);
    let Some(b) = vtc.debug_bounds(leak(sel)) else {
        panic!("{msg}");
    };
    let c = b.center();
    vtc.simulate_click(c, Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    c
}

pub(super) fn bounds_of(
    vtc: &mut VisualTestContext,
    sel: &str,
    msg: &str,
) -> gpui::Bounds<gpui::Pixels> {
    draw_now(vtc);
    let Some(b) = vtc.debug_bounds(leak(sel)) else {
        panic!("{msg}");
    };
    b
}

pub(super) fn shell_width(vtc: &mut VisualTestContext) -> f32 {
    let b = bounds_of(
        vtc,
        "left-sidebar-shell",
        "left-sidebar-shell must be rendered",
    );
    f32::from(b.size.width)
}

pub(super) fn saved_width(store: &FakeStore) -> f32 {
    store
        .app_settings
        .lock()
        .map(|g| g.appearance.sidebar_width_px)
        .unwrap_or(-1.0)
}

pub(super) fn find_node_by_label<'a>(
    v: &'a serde_json::Value,
    label: &str,
) -> Option<&'a serde_json::Value> {
    if v.get("label").and_then(|x| x.as_str()) == Some(label) {
        return Some(v);
    }
    match v {
        serde_json::Value::Object(map) => map.values().find_map(|x| find_node_by_label(x, label)),
        serde_json::Value::Array(items) => items.iter().find_map(|x| find_node_by_label(x, label)),
        _ => None,
    }
}
