//! GPUI and unit tests for GOAL-024 UI corrective wave (`SG-12` and amended `SG-10`).

use crate::app::NavSection;
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};
use gpui::{px, size, Modifiers, TestAppContext, VisualTestContext};
use std::path::PathBuf;
use std::sync::Arc;

mod layout;
mod logo;
mod terminals;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

pub(super) fn theme_for(palette: ThemePalette) -> Theme {
    Theme::from_appearance(
        palette,
        AccentPreset::LiquidBlue,
        100,
        FontFamilyPreset::SystemDefault,
        100,
        CodeFontPreset::Menlo,
    )
}

pub(super) fn mount_with_wd<'a>(
    cx: &'a mut TestAppContext,
    working_dir: Option<&str>,
    palette: ThemePalette,
) -> (
    Arc<FakeStore>,
    gpui::Entity<RootView>,
    &'a mut VisualTestContext,
) {
    let mut ch = test_store::sample_chat(2);
    if let Some(wd) = working_dir {
        ch.set_working_dir(wd);
    }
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
        v.state.app_settings.appearance.theme_palette = palette;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (store, view, vtc)
}

pub(super) fn try_click(vtc: &mut VisualTestContext, sel: &str) -> bool {
    draw_now(vtc);
    let Some(b) = vtc.debug_bounds(leak(sel)) else {
        return false;
    };
    vtc.simulate_click(b.center(), Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    true
}

pub(super) struct TempFixture {
    pub path: PathBuf,
}

impl TempFixture {
    pub fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "tessari-g24sg12-{tag}-{nanos}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).expect("create g24sg12 temp fixture");
        Self { path: p }
    }

    pub fn canon(&self) -> PathBuf {
        self.path
            .canonicalize()
            .expect("canonicalize g24sg12 temp fixture")
    }
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
