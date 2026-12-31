use std::sync::Arc;
use std::time::SystemTime;

use gpui::{point, px, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, ChatProject, Role};
use tessari_chat_types::{ChatId, MessageId, ProjectId};

use crate::app::NavSection;
use crate::views::test_store::FakeStore;
use crate::views::RootView;

pub(super) struct Fixture {
    pub(super) p1: ProjectId,
    pub(super) p2: ProjectId,
    pub(super) c1a: ChatId,
    pub(super) c1b: ChatId,
    pub(super) c2: ChatId,
}

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn pump(vtc: &mut VisualTestContext, times: usize) {
    for _ in 0..times {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

pub(super) fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mk_chat(title: &str, pid: ProjectId) -> Chat {
    let now = SystemTime::now();
    let id = ChatId::new();
    Chat::from_parts(
        id,
        title.to_string(),
        now,
        now,
        vec![ChatMessage::new(MessageId::new(), id, Role::User, "hello", now).expect("msg")],
        Some(pid),
        None,
    )
}

pub(super) fn mount_with_projects(
    cx: &mut TestAppContext,
) -> (gpui::Entity<RootView>, &mut VisualTestContext, Fixture) {
    let now = SystemTime::now();
    let p1 = ProjectId::new();
    let p2 = ProjectId::new();
    let ch_a = mk_chat("Alpha first chat", p1);
    let ch_b = mk_chat("Alpha second chat", p1);
    let ch_c = mk_chat("Beta chat", p2);
    let fx = Fixture {
        p1,
        p2,
        c1a: ch_a.id(),
        c1b: ch_b.id(),
        c2: ch_c.id(),
    };

    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::with_chat_and_skills(ch_a.clone(), Vec::new()));
    let dyn_store: Arc<dyn crate::views::ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(px(1280.0), px(960.0)));
    view.update(vtc, |v, cx| {
        v.state.projects = vec![
            ChatProject::new(p1, "Alpha Project".to_string(), now),
            ChatProject::new(p2, "Beta Project".to_string(), now),
        ];
        v.state.chats = vec![ch_a, ch_b, ch_c];
        v.state.current = Some(fx.c1a);
        v.state.nav = NavSection::Chats;
        v.state.sidebar_drill_in = None;
        v.state.confirm_delete = None;
        v.state.renaming = None;
        v.project_settings_open = None;
        cx.notify();
    });
    pump(vtc, 3);
    (view, vtc, fx)
}

pub(super) fn click_at_center(vtc: &mut VisualTestContext, selector: &str) {
    draw_now(vtc);
    let b = vtc
        .debug_bounds(sel(selector))
        .unwrap_or_else(|| panic!("selector {selector} expected rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    pump(vtc, 3);
}

pub(super) fn click_project_header(vtc: &mut VisualTestContext, pid: ProjectId) {
    let hsel = format!("project-{pid}");
    draw_now(vtc);
    let hb = vtc
        .debug_bounds(sel(&hsel))
        .unwrap_or_else(|| panic!("project row {hsel} expected rendered"));
    vtc.simulate_click(
        point(hb.origin.x + px(20.0), hb.center().y),
        Modifiers::default(),
    );
    pump(vtc, 3);
}

pub(super) fn reset_overlays(view: &gpui::Entity<RootView>, vtc: &mut VisualTestContext) {
    view.update(vtc, |v, cx| {
        v.state.confirm_delete = None;
        v.state.renaming = None;
        v.project_settings_open = None;
        v.state.sidebar_drill_in = None;
        cx.notify();
    });
    pump(vtc, 1);
}
