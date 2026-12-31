//! Headless GPUI window tests for S3 disabled skill chat exclusion.

use std::sync::Arc;

use gpui::{Entity, Focusable, TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::{Message, NavSection};
use crate::views::test_store::{sample_chat, FakeStore};
use crate::SkillItem;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn window_handle(vtc: &mut VisualTestContext) -> gpui::AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

fn skill(id: &str, name: &str, enabled: bool) -> SkillItem {
    SkillItem {
        id: id.to_string(),
        name: name.to_string(),
        description: format!("desc {name}"),
        source: "installed".to_string(),
        path: format!("/tmp/skills/{name}"),
        enabled,
        load_error: None,
    }
}

fn mount(
    cx: &mut TestAppContext,
    skills: Vec<SkillItem>,
) -> (Entity<RootView>, &mut VisualTestContext, Arc<FakeStore>) {
    cx.update(gpui_component::init);
    let chat = sample_chat(2);
    let chat_id = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, skills));
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(chat_id);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc, store)
}

fn set_draft_and_press_enter(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| {
        fh.focus(window, cx);
    });
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(&owned, window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
        });
    });
    draw_now(vtc);
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "secondary-enter");
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn skill_toggle_window_palette_excludes_disabled_skill_rows(cx: &mut TestAppContext) {
    let (view, vtc, _store) = mount(
        cx,
        vec![
            skill("i:off", "off-alpha", false),
            skill("i:on", "on-alpha", true),
        ],
    );
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| {
        fh.focus(window, cx);
    });
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ a l p h a");
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(view.read_with(vtc, |v, _| v.palette_open));
    let cmds: Vec<String> = view
        .read_with(vtc, |v, cx| v.palette_rows(cx))
        .into_iter()
        .map(|r| r.0)
        .collect();
    assert!(
        cmds.contains(&"/on-alpha".to_string()),
        "enabled skill offered: {cmds:?}"
    );
    assert!(
        !cmds.contains(&"/off-alpha".to_string()),
        "disabled skill must NOT appear in slash palette: {cmds:?}"
    );
}

#[gpui::test]
fn skill_toggle_window_disabled_slash_args_gives_local_notice_zero_llm(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount(
        cx,
        vec![
            skill("i:off", "off-alpha", false),
            skill("i:on", "on-alpha", true),
        ],
    );
    let msgs_before = view.read_with(vtc, |v, _| {
        v.state
            .chats
            .first()
            .map(|c| c.messages().len())
            .unwrap_or(0)
    });
    set_draft_and_press_enter(&view, vtc, "/off-alpha explain this crate");

    assert_eq!(
        view.read_with(vtc, |v, _| v.state.skill_status_notice.clone()),
        Some("Skill 'off-alpha' is disabled in Settings".to_string())
    );
    assert_eq!(
        store.skill_md_calls.lock().map(|c| c.len()).unwrap_or(99),
        0,
        "0 skill_markdown loads"
    );
    assert_eq!(
        store.injected_skills.lock().map(|c| c.len()).unwrap_or(99),
        0,
        "0 skill injections"
    );
    assert_eq!(
        store
            .append_user_calls
            .lock()
            .map(|c| c.len())
            .unwrap_or(99),
        0,
        "0 LLM user messages"
    );
    assert_eq!(
        store.stream_reply_count.lock().map(|n| *n).unwrap_or(99),
        0,
        "0 stream_reply calls"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .chats
            .first()
            .map(|c| c.messages().len())
            .unwrap_or(0)),
        msgs_before,
        "stored chat messages unchanged"
    );
    assert!(
        vtc.debug_bounds("skill-status-notice").is_some(),
        "local skill notice bar rendered"
    );
}

#[gpui::test]
fn skill_toggle_window_disabled_load_only_refused_and_enabled_still_works(cx: &mut TestAppContext) {
    let (view, vtc, store) = mount(
        cx,
        vec![
            skill("i:off", "off-load", false),
            skill("i:on", "on-load", true),
        ],
    );
    assert_eq!(
        crate::app::sidebar_more_nav().len(),
        4,
        "More has 4 items (without Chats per C18)"
    );

    set_draft_and_press_enter(&view, vtc, "/off-load");
    assert_eq!(
        store.skill_md_calls.lock().map(|c| c.len()).unwrap_or(99),
        0
    );
    assert_eq!(
        store.injected_skills.lock().map(|c| c.len()).unwrap_or(99),
        0
    );
    assert_eq!(store.stream_reply_count.lock().map(|n| *n).unwrap_or(99), 0);
    assert_eq!(
        store
            .append_user_calls
            .lock()
            .map(|c| c.len())
            .unwrap_or(99),
        0
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.skill_status_notice.clone()),
        Some("Skill 'off-load' is disabled in Settings".to_string())
    );

    // Enabled skill still executes normally after the refusal.
    set_draft_and_press_enter(&view, vtc, "/on-load");
    assert_eq!(
        store.skill_md_calls.lock().map(|c| c.len()).unwrap_or(99),
        1,
        "enabled skill load still works"
    );
    assert_eq!(
        store.injected_skills.lock().map(|c| c.len()).unwrap_or(99),
        1,
        "enabled skill injected once"
    );
}
