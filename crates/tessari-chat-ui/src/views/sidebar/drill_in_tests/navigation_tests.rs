use gpui::TestAppContext;

use super::helpers::{
    click_at_center, click_project_header, draw_now, mount_with_projects, pump, sel,
};
use crate::app::NavSection;

#[test]
fn glass_project_drill_in_primary_project_click_enters_block_and_hides_competing_rows() {
    let mut cx = TestAppContext::single();
    let (view, vtc, fx) = mount_with_projects(&mut cx);
    assert!(vtc.debug_bounds("project-drill-panel").is_none());
    assert!(
        vtc.debug_bounds(sel(&format!("project-{}", fx.p2)))
            .is_some(),
        "both projects visible before drill-in"
    );

    click_project_header(vtc, fx.p1);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.sidebar_drill_in),
        Some(fx.p1),
        "primary click on project row enters project drill-in"
    );
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("project-drill-panel").is_some(),
        "project-drill-panel rendered"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("project-{}", fx.p2)))
            .is_none(),
        "competing project row for other project hidden inside drill-in"
    );

    let panel = vtc
        .debug_bounds("project-drill-panel")
        .expect("panel bounds");
    let back = vtc
        .debug_bounds("project-drill-back")
        .expect("Back button has debug_bounds");
    assert!(
        f32::from(back.origin.x) <= f32::from(panel.origin.x) + 60.0
            && f32::from(back.origin.y)
                < f32::from(panel.origin.y) + f32::from(panel.size.height) / 2.0,
        "circular Back button sits at top-left of drill-in panel"
    );
}

#[test]
fn glass_project_drill_in_back_restores_prior_view_and_preserves_selected_chat() {
    let mut cx = TestAppContext::single();
    let (view, vtc, fx) = mount_with_projects(&mut cx);
    let prior_chat = fx.c2;
    view.update(vtc, |v, cx| {
        v.state.nav = NavSection::Library;
        v.state.current = Some(prior_chat);
        cx.notify();
    });
    pump(vtc, 1);

    click_project_header(vtc, fx.p1);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.sidebar_drill_in),
        Some(fx.p1)
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(prior_chat),
        "entering drill-in preserves selected chat"
    );

    click_at_center(vtc, "project-drill-back");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.sidebar_drill_in),
        None,
        "Back clears drill-in state"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::Library,
        "Back restores prior main view section"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(prior_chat),
        "Back preserves selected chat id"
    );
    assert!(
        vtc.debug_bounds("project-drill-panel").is_none(),
        "drill panel gone after Back"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("project-{}", fx.p1)))
            .is_some(),
        "main project row 1 visible again after Back"
    );
    assert!(
        vtc.debug_bounds(sel(&format!("project-{}", fx.p2)))
            .is_some(),
        "main project row 2 visible again after Back"
    );
}

#[test]
fn glass_project_drill_in_lists_only_project_chats_and_back_restores_main() {
    let mut cx = TestAppContext::single();
    let (view, vtc, fx) = mount_with_projects(&mut cx);
    click_project_header(vtc, fx.p1);
    assert!(vtc.debug_bounds("project-drill-panel").is_some());

    let s1 = format!("chat-{}", fx.c1a);
    let s2 = format!("chat-{}", fx.c1b);
    let s_other = format!("chat-{}", fx.c2);
    assert!(
        vtc.debug_bounds(sel(&s1)).is_some(),
        "first chat of project rendered inside drill-in"
    );
    assert!(
        vtc.debug_bounds(sel(&s2)).is_some(),
        "second chat of project rendered inside drill-in"
    );
    assert!(
        vtc.debug_bounds(sel(&s_other)).is_none(),
        "other project chat NOT rendered inside drill-in chat list"
    );

    let panel = vtc
        .debug_bounds("project-drill-panel")
        .expect("panel bounds");
    let c1b = vtc.debug_bounds(sel(&s2)).expect("project chat bounds");
    assert!(
        f32::from(c1b.origin.y) >= f32::from(panel.origin.y)
            && f32::from(c1b.origin.y) + f32::from(c1b.size.height)
                <= f32::from(panel.origin.y) + f32::from(panel.size.height) + 1.0,
        "project chat rows sit inside project-drill-panel bounds"
    );

    click_at_center(vtc, "project-drill-back");
    assert_eq!(view.read_with(vtc, |v, _| v.state.sidebar_drill_in), None);
    assert!(
        vtc.debug_bounds(sel(&format!("project-{}", fx.p2)))
            .is_some(),
        "Back restores full main project overview"
    );
}
