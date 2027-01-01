//! Strong sidebar anatomy tests (`ui_p1_system`): S2 brand block, aligned icons, drill-in-only project chats.

use std::sync::Arc;

use gpui::{size, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, ChatProject, Role};
use tessari_chat_types::{ChatId, MessageId, ProjectId};

use crate::app::NavSection;
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn chat_in(title: &str, project: Option<ProjectId>) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let m = ChatMessage::new(MessageId::new(), cid, Role::User, "hi", now).expect("m");
    Chat::from_parts(cid, title.to_string(), now, now, vec![m], project, None)
}

#[test]
fn ui_p1_system_sidebar_two_line_brand_and_aligned_night_icon_column() {
    let mut cx = TestAppContext::single();
    let chat = test_store::sample_chat(3);
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (_view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(gpui::px(1280.0), gpui::px(900.0)));
    vtc.run_until_parked();
    draw_now(vtc);

    let brand = vtc
        .debug_bounds("sidebar-brand-name")
        .expect("brand bounds");
    let logo = vtc.debug_bounds("sidebar-brand-logo").expect("logo bounds");
    assert!(
        f32::from(brand.size.height) >= 26.0,
        "brand block must be two-line (title + muted workspace subtitle like S2), got height {:?}",
        brand.size.height
    );
    let logo_cy = f32::from(logo.origin.y) + f32::from(logo.size.height) / 2.0;
    let brand_cy = f32::from(brand.origin.y) + f32::from(brand.size.height) / 2.0;
    assert!(
        (logo_cy - brand_cy).abs() < 4.0,
        "two-line brand block stays vertically centered with logo badge"
    );

    draw_now(vtc);
    let night_ic = vtc
        .debug_bounds("night-mode-icon")
        .expect("night-mode-icon slot selector rendered");
    let nav_ic = vtc
        .debug_bounds("bottom-icon-Library")
        .expect("bottom-icon-Library slot rendered");
    assert!(
        (f32::from(night_ic.origin.x) - f32::from(nav_ic.origin.x)).abs() <= 1.0,
        "Night mode icon slot must align in exact bottom nav icon column (night x={}, nav x={})",
        f32::from(night_ic.origin.x),
        f32::from(nav_ic.origin.x)
    );

    let sidebar_src = include_str!("../sidebar.rs");
    assert!(
        sidebar_src.contains("ui_icon("),
        "bottom navigation rows must render monochrome SVG ui_icon icons"
    );
}

#[test]
fn ui_p1_system_projects_support_overview_tree_and_drill_in_navigation() {
    let mut cx = TestAppContext::single();
    let pid = ProjectId::new();
    let c_proj = chat_in("Project chat A", Some(pid));
    let c_proj_id = c_proj.id();
    let c_free = chat_in("Free chat B", None);
    let c_free_id = c_free.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(c_free.clone(), Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(gpui::px(1280.0), gpui::px(900.0)));
    let proj = ChatProject::new(
        pid,
        "Alpha Project".to_string(),
        std::time::SystemTime::now(),
    );
    view.update(vtc, |v, cx| {
        v.state.chats = vec![c_proj.clone(), c_free.clone()];
        v.state.projects = vec![proj];
        v.state.current = Some(c_free_id);
        v.state.nav = NavSection::Chats;
        v.state.sidebar_drill_in = None;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        vtc.debug_bounds(leak(&format!("project-{pid}"))).is_some(),
        "project row visible on overview"
    );
    assert!(
        vtc.debug_bounds(leak(&format!("chat-{c_proj_id}")))
            .is_some()
            && vtc
                .debug_bounds(leak(&format!("chat-{c_free_id}")))
                .is_some(),
        "S2 overview tree shows project chats (collapsible via ToggleProject) and ungrouped chats"
    );

    // Main project click (left region, away from right side-action cluster) opens drill-in block.
    let pb = vtc
        .debug_bounds(leak(&format!("project-{pid}")))
        .expect("project row bounds");
    vtc.simulate_click(
        gpui::point(pb.origin.x + gpui::px(20.0), pb.center().y),
        Modifiers::default(),
    );
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    let panel = vtc
        .debug_bounds("project-drill-panel")
        .expect("clicking project opens project-drill-panel drill-in block");
    assert!(
        vtc.debug_bounds(leak(&format!("chat-{c_proj_id}")))
            .is_some(),
        "project chat is rendered inside its project drill-in block"
    );
    assert!(
        vtc.debug_bounds(leak(&format!("chat-{c_free_id}")))
            .is_none(),
        "other non-project chat is NOT rendered inside drill-in mode"
    );
    let in_b = vtc
        .debug_bounds(leak(&format!("chat-{c_proj_id}")))
        .expect("drill-in chat bounds");
    assert!(
        in_b.origin.x >= panel.origin.x
            && in_b.origin.y >= panel.origin.y
            && in_b.origin.x + in_b.size.width <= panel.origin.x + panel.size.width + gpui::px(1.0),
        "project chat row is laid out inside project-drill-panel bounds"
    );

    // Real Back button click returns to overview tree.
    let back_b = vtc
        .debug_bounds("project-drill-back")
        .expect("project-drill-back button in drill-in panel");
    vtc.simulate_click(back_b.center(), Modifiers::default());
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("project-drill-panel").is_none(),
        "Back closes drill-in block"
    );
    assert!(
        vtc.debug_bounds(leak(&format!("project-{pid}"))).is_some()
            && vtc
                .debug_bounds(leak(&format!("chat-{c_proj_id}")))
                .is_some(),
        "Back restores S2 overview tree with project row and its chats"
    );
}
