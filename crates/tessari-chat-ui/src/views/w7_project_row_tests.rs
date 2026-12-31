//! C20 side-button propagation guards (strengthened) + C11 reconciled primary drill-in contract.

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{point, px, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, ChatProject, Role};
use tessari_chat_types::{ChatId, MessageId, ProjectId};

use super::test_store::FakeStore;
use super::RootView;
use crate::app::NavSection;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_view(
    cx: &mut TestAppContext,
    chat: Chat,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let cid = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat.clone(), Vec::new()));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn reset_project_state(
    view: &gpui::Entity<RootView>,
    vtc: &mut VisualTestContext,
    pid: ProjectId,
    collapsed: bool,
) {
    view.update(vtc, |v, cx| {
        v.state.collapsed_projects.clear();
        if collapsed {
            v.state.collapsed_projects.insert(pid);
        }
        v.state.confirm_delete = None;
        v.state.renaming = None;
        v.project_settings_open = None;
        v.state.sidebar_drill_in = None;
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn project_row_side_buttons_never_toggle_expansion_and_header_toggles_once(
    cx: &mut TestAppContext,
) {
    let now = SystemTime::now();
    let chat_id = ChatId::new();
    let chat = Chat::from_parts(
        chat_id,
        "P chat".to_string(),
        now,
        now,
        vec![ChatMessage::new(MessageId::new(), chat_id, Role::User, "hi", now).expect("m")],
        None,
        None,
    );
    let (view, vtc) = mount_view(cx, chat);
    let pid = ProjectId::new();
    let project = ChatProject::new(pid, "W7 Project".to_string(), now);
    view.update(vtc, |v, cx| {
        v.state.projects = vec![project];
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    for initial_collapsed in [true, false] {
        for prefix in [
            "project-add-",
            "project-rename-",
            "project-settings-",
            "project-del-",
        ] {
            reset_project_state(&view, vtc, pid, initial_collapsed);
            let bsel = format!("{prefix}{pid}");
            let b = vtc
                .debug_bounds(sel(&bsel))
                .unwrap_or_else(|| panic!("side button {bsel} rendered"));
            vtc.simulate_click(b.center(), Modifiers::default());
            vtc.run_until_parked();
            draw_now(vtc);
            assert_eq!(
                view.read_with(vtc, |v, _| v.state.collapsed_projects.contains(&pid)),
                initial_collapsed,
                "click on {bsel} must not change expansion (initial_collapsed={initial_collapsed})"
            );
            assert!(
                view.read_with(vtc, |v, _| v.state.sidebar_drill_in.is_none()),
                "click on {bsel} must NEVER enter project drill-in (strengthened C20/C11 propagation guard)"
            );
            // Side action itself fired (not swallowed) for modal/state actions:
            if prefix == "project-del-" {
                assert!(
                    view.read_with(vtc, |v, _| v.state.confirm_delete.is_some()),
                    "delete action fired on click"
                );
            } else if prefix == "project-rename-" {
                assert!(
                    view.read_with(vtc, |v, _| v.state.renaming.is_some()),
                    "rename action fired on click"
                );
            } else if prefix == "project-settings-" {
                assert!(
                    view.read_with(vtc, |v, _| v.project_settings_open.is_some()),
                    "settings action fired on click"
                );
            }
        }
    }

    // Explicitly reconciled per user directive recorded in GOAL-023 C11 (2026-12-31):
    // primary project click enters dedicated drill-in block instead of legacy C20 inline expand toggle,
    // while C20 side-button propagation guards above are kept verbatim AND strengthened (`sidebar_drill_in` stays None).
    reset_project_state(&view, vtc, pid, true);
    let hsel = format!("project-{pid}");
    let hb = vtc.debug_bounds(sel(&hsel)).expect("project header bounds");
    let click_point = point(hb.origin.x + px(20.0), hb.center().y);
    vtc.simulate_click(click_point, Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.sidebar_drill_in),
        Some(pid),
        "C11 reconciled header click enters drill-in for clicked project"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.collapsed_projects.contains(&pid)),
        "drill-in navigation does not mutate inline collapsed_projects toggle state"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.confirm_delete.is_none()
            && v.state.renaming.is_none()
            && v.project_settings_open.is_none()),
        "header click fires 0 side actions"
    );

    // Back button returns to main project list without toggling inline expansion or side actions.
    let back = vtc
        .debug_bounds("project-drill-back")
        .expect("project drill-in Back button has debug_bounds");
    vtc.simulate_click(back.center(), Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_drill_in.is_none()),
        "Back returns from drill-in to main sidebar overview"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.collapsed_projects.contains(&pid)),
        "Back preserves prior collapsed_projects membership"
    );
}
