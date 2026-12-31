//! Headless GPUI window tests for S4 loaded Skills card toggles and status/errors.

use std::sync::Arc;

use gpui::{Entity, Modifiers, TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::{Message, NavSection};
use crate::views::test_store::{sample_chat, FakeStore};
use crate::SkillItem;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn skill(id: &str, name: &str, enabled: bool, err: Option<&str>) -> SkillItem {
    SkillItem {
        id: id.to_string(),
        name: name.to_string(),
        description: format!("desc {name}"),
        source: "installed".to_string(),
        path: format!("/tmp/skills/{name}"),
        enabled,
        load_error: err.map(str::to_string),
    }
}

fn mount_skills(
    cx: &mut TestAppContext,
    skills: Vec<SkillItem>,
) -> (Entity<RootView>, &mut VisualTestContext, Arc<FakeStore>) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, skills));
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Skills), cx);
        v.dispatch(Message::SkillsLoaded(store.skills.clone()), cx);
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc, store)
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let sel: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let bounds = vtc
        .debug_bounds(sel)
        .unwrap_or_else(|| panic!("missing bounds for {selector}"));
    let pos = gpui::point(
        bounds.origin.x + bounds.size.width / 2.0,
        bounds.origin.y + bounds.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn skill_card_window_toggle_click_calls_store_and_flips_card_state(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount_skills(
        cx,
        vec![
            skill("installed:/skills/alpha", "alpha", true, None),
            skill("installed:/skills/beta", "beta", false, None),
        ],
    );
    assert_eq!(
        crate::app::sidebar_more_nav().len(),
        4,
        "More has 4 items (without Chats per C18)"
    );
    let sel_a = format!(
        "skill-toggle-{}",
        crate::skill_toggle::skill_selector_id("installed:/skills/alpha")
    );
    let sel_b = format!(
        "skill-toggle-{}",
        crate::skill_toggle::skill_selector_id("installed:/skills/beta")
    );
    let sel_a_static: &'static str = Box::leak(sel_a.clone().into_boxed_str());
    let sel_b_static: &'static str = Box::leak(sel_b.clone().into_boxed_str());

    let b_a = vtc.debug_bounds(sel_a_static);
    let b_b = vtc.debug_bounds(sel_b_static);
    assert!(b_a.is_some(), "alpha card has accessible toggle button");
    assert!(b_b.is_some(), "beta card has accessible toggle button");
    if let (Some(ra), Some(rb)) = (b_a, b_b) {
        assert!(
            ra.origin.y != rb.origin.y || ra.origin.x != rb.origin.x,
            "distinct toggle targets"
        );
        assert!(
            ra.size.height >= gpui::px(20.0),
            "toggle target height reasonable"
        );
    }

    // Disable alpha via real click on its card toggle.
    click_selector(vtc, &sel_a);
    assert_eq!(
        store
            .skill_toggles
            .lock()
            .map(|l| l.clone())
            .unwrap_or_default(),
        vec![("installed:/skills/alpha".to_string(), false)],
        "click called store set_skill_enabled once with new value false"
    );
    let alpha_enabled = view.read_with(vtc, |v, _| {
        v.state
            .skills
            .iter()
            .find(|s| s.name == "alpha")
            .map(|s| s.enabled)
            .unwrap_or(true)
    });
    assert!(
        !alpha_enabled,
        "card state reflects store response enabled=false"
    );

    // Enable alpha back and re-enable beta.
    click_selector(vtc, &sel_a);
    click_selector(vtc, &sel_b);
    assert_eq!(
        store.skill_toggles.lock().map(|l| l.len()).unwrap_or(0),
        3,
        "three store calls for three clicks"
    );
    let flags: Vec<bool> = view.read_with(vtc, |v, _| {
        v.state.skills.iter().map(|s| s.enabled).collect()
    });
    assert_eq!(
        flags,
        vec![true, true],
        "both cards now enabled in RootView state"
    );
}

#[gpui::test]
fn skill_card_window_shows_load_error_text_and_store_refusal_notice(cx: &mut TestAppContext) {
    let err_msg = "SKILL.md is missing or unreadable in the skill folder";
    let (view, vtc, _store) = mount_skills(
        cx,
        vec![skill(
            "installed:/skills/broken",
            "broken",
            true,
            Some(err_msg),
        )],
    );
    let err_sel = format!(
        "skill-error-{}",
        crate::skill_toggle::skill_selector_id("installed:/skills/broken")
    );
    let err_static: &'static str = Box::leak(err_sel.into_boxed_str());
    assert!(
        vtc.debug_bounds(err_static).is_some(),
        "load/validation error text row visible on card"
    );
    assert_eq!(
        crate::skill_toggle::skill_toggle_status_label(true),
        "[*] Enabled",
        "non-color status label on toggle"
    );

    // Store refusal path via RootView::toggle_skill with an unknown id.
    view.update(vtc, |v, cx| {
        v.toggle_skill("installed:/skills/unknown".to_string(), false, cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    let notice = view
        .read_with(vtc, |v, _| v.state.skill_status_notice.clone())
        .unwrap_or_default();
    assert!(
        notice.contains("Skill toggle failed"),
        "store refusal surfaced as local notice: {notice}"
    );
    let still_enabled = view.read_with(vtc, |v, _| {
        v.state.skills.first().map(|s| s.enabled).unwrap_or(false)
    });
    assert!(
        still_enabled,
        "failed store toggle leaves card state unchanged"
    );
}
