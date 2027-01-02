//! TDD window and pure tests for GOAL-024 SG-01 (C01, C02, C08, C09, C10, C13).

use crate::app::NavSection;
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::stats::top_bar_stats_for_rate;
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};
use gpui::{
    px, size, Context, IntoElement, Modifiers, ParentElement, Render, Styled, TestAppContext,
    VisualTestContext, Window,
};
use gpui_component::h_flex;
use std::sync::Arc;
use tessari_chat_core::chats::{Chat, ChatMessage, ChatProject, Role};
use tessari_chat_types::{ChatId, MessageId, ProjectId};

mod logo;
mod membership;
mod topbar;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mk_chat(title: &str, project_id: Option<ProjectId>) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let u = ChatMessage::new(
        MessageId::new(),
        cid,
        Role::User,
        format!("hello {title}"),
        now,
    )
    .expect("msg");
    Chat::from_parts(cid, title.to_string(), now, now, vec![u], project_id, None)
}

fn mount_root(
    cx: &mut TestAppContext,
    chats: Vec<Chat>,
    projects: Vec<ChatProject>,
    palette: ThemePalette,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    let first = chats
        .first()
        .cloned()
        .unwrap_or_else(|| test_store::sample_chat(2));
    let store = Arc::new(FakeStore::with_chat_and_skills(first, Vec::new()));
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(900.0)));
    let first_id = chats.first().map(Chat::id);
    view.update(vtc, |v, cx| {
        v.state.chats = chats;
        v.state.projects = projects;
        v.state.current = first_id;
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

fn click_selector(vtc: &mut VisualTestContext, sel: &str) {
    draw_now(vtc);
    let b = vtc
        .debug_bounds(leak(sel))
        .unwrap_or_else(|| panic!("selector {sel} must be rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

fn theme_for(palette: ThemePalette) -> Theme {
    Theme::from_appearance(
        palette,
        AccentPreset::LiquidBlue,
        100,
        FontFamilyPreset::SystemDefault,
        100,
        CodeFontPreset::Menlo,
    )
}

struct TpsHarness {
    rate: f64,
    theme: Theme,
}

impl Render for TpsHarness {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        h_flex()
            .w(px(460.0))
            .items_center()
            .justify_end()
            .child(top_bar_stats_for_rate(self.rate, &self.theme))
    }
}
