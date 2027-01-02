//! TDD tests for GOAL-024 SG-02 (C11 wider floating glass queue overlay with zero message shift, C12 glass panels).

use crate::app::{Message, NavSection};
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};
use gpui::{px, size, Modifiers, TestAppContext, VisualTestContext};
use std::sync::Arc;

mod panelsurface;
mod queueoverlay;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

pub(super) fn theme_for(palette: ThemePalette) -> Theme {
    Theme::from_appearance(
        palette,
        AccentPreset::LiquidBlue,
        78,
        FontFamilyPreset::SystemDefault,
        100,
        CodeFontPreset::Menlo,
    )
}

pub(super) fn mount_root(
    cx: &mut TestAppContext,
    palette: ThemePalette,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    let ch = test_store::sample_chat(24);
    let cid = ch.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(ch.clone(), Vec::new()));
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(900.0)));
    view.update(vtc, |v, cx| {
        v.state.chats = vec![ch];
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        v.state.sidebar_collapsed = false;
        v.state.app_settings.appearance.theme_palette = palette;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc)
}

pub(super) fn apply_palette(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    palette: ThemePalette,
) {
    view.update(vtc, |v, cx| {
        let mut updated = v.state.app_settings.clone();
        updated.appearance.theme_palette = palette;
        v.dispatch(Message::AppSettingsChanged(updated), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

pub(super) fn click_selector(vtc: &mut VisualTestContext, sel: &str) {
    draw_now(vtc);
    let b = vtc
        .debug_bounds(leak(sel))
        .unwrap_or_else(|| panic!("selector {sel} must be rendered before click"));
    vtc.simulate_click(b.center(), Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}
