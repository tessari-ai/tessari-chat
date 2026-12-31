use gpui::TestAppContext;

use super::helpers::{
    assert_zero_model_and_queue, mount_tasklist_fixture, notice_text, pump, saves_of,
    send_composer_text, set_store_tasks_direct, stored_tasks, tasks_of,
};
use crate::app::TaskItem;

fn t(text: &str, done: bool) -> TaskItem {
    TaskItem {
        content: text.to_string(),
        done,
    }
}

#[test]
fn tasklist_commands_show_idempotent_and_empty_feedback_visible() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) = mount_tasklist_fixture(&mut cx, Vec::new());

    send_composer_text(&view, vtc, "/tasklist-show");
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "show opens closed popover"
    );
    assert!(
        vtc.debug_bounds("tasks-popover-panel").is_some(),
        "empty popover still renders panel"
    );
    assert!(
        vtc.debug_bounds("tasks-popover-empty").is_some(),
        "0 tasks renders visible tasks-popover-empty feedback"
    );

    send_composer_text(&view, vtc, "/tasklist-show");
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "second show when already open NEVER toggles it closed"
    );
    assert!(
        vtc.debug_bounds("tasks-popover-panel").is_some(),
        "panel still open after second show"
    );

    view.update(vtc, |v, cx| {
        v.state.chat_tasks = vec![t("one", false), t("two", true)];
        cx.notify();
    });
    pump(vtc, 3);
    send_composer_text(&view, vtc, "/tasklist-show");
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "show stays open with non-empty tasks too"
    );
    assert!(
        vtc.debug_bounds("tasks-popover-row-0").is_some(),
        "task rows render inside open show popover"
    );
    assert_zero_model_and_queue(&view, vtc, &store);
}

#[test]
fn tasklist_commands_update_states_text_persist_and_bare_sync() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) = mount_tasklist_fixture(&mut cx, vec![t("t1", false), t("t2", true)]);

    send_composer_text(&view, vtc, "/tasklist-update 1 done");
    assert!(tasks_of(&view, vtc)[0].done, "update 1 done marks done");
    send_composer_text(&view, vtc, "/tasklist-update 1 toggle");
    assert!(!tasks_of(&view, vtc)[0].done, "toggle flips back to open");
    send_composer_text(&view, vtc, "/tasklist-update 2 open");
    assert!(!tasks_of(&view, vtc)[1].done, "open sets done=false");
    send_composer_text(&view, vtc, "/tasklist-update 2 renamed second task");
    let now_list = tasks_of(&view, vtc);
    assert_eq!(
        now_list[1].content, "renamed second task",
        "text replace updates content"
    );
    assert!(!now_list[1].done);

    let cid = view.read_with(vtc, |v, _| {
        v.state.current.unwrap_or_else(|| panic!("current"))
    });
    assert_eq!(
        stored_tasks(&store, cid),
        now_list,
        "each update persisted to store KV"
    );
    assert!(view.read_with(vtc, |v, _| v.state.last_error.is_none()));

    // Bare /tasklist-update reloads non-destructively from store and opens popover.
    view.update(vtc, |v, cx| {
        v.state.tasks_popover_open = false;
        cx.notify();
    });
    let store_external = vec![t("from store external todo_write", true)];
    set_store_tasks_direct(&store, cid, store_external.clone());
    let saves_before_bare = saves_of(&store).len();
    send_composer_text(&view, vtc, "/tasklist-update");
    assert_eq!(
        tasks_of(&view, vtc),
        store_external,
        "bare update reloads tasks from store"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "bare update opens popover"
    );
    assert_eq!(
        saves_of(&store).len(),
        saves_before_bare,
        "bare update reload does not write store"
    );
    assert_zero_model_and_queue(&view, vtc, &store);
}

#[test]
fn tasklist_commands_update_invalid_refusal_and_unknown_slash_unchanged() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) =
        mount_tasklist_fixture(&mut cx, vec![t("keep a", false), t("keep b", true)]);
    let before = tasks_of(&view, vtc);
    let before_saves = saves_of(&store).len();

    for bad in [
        "/tasklist-update 0 done",
        "/tasklist-update 99 done",
        "/tasklist-update abc done",
        "/tasklist-update 1 {}",
        "/tasklist-update 2",
    ] {
        send_composer_text(&view, vtc, bad);
        assert_eq!(
            tasks_of(&view, vtc),
            before,
            "invalid update must not mutate list: {bad}"
        );
        assert_eq!(
            saves_of(&store).len(),
            before_saves,
            "invalid update must not save: {bad}"
        );
        assert!(
            !notice_text(&view, vtc).is_empty(),
            "invalid update emits brief refusal notice: {bad}"
        );
        assert!(
            view.read_with(vtc, |v, _| v.state.last_error.is_none()),
            "tasklist refusal must not raise last_error banner"
        );
    }

    // Unknown slash command keeps exact pre-existing error path and does not touch tasks.
    send_composer_text(&view, vtc, "/definitely-unknown-cmd");
    let err = view.read_with(vtc, |v, _| v.state.last_error.clone());
    let err_text = err.expect("unknown slash command still sets last_error via Message::Error");
    assert!(
        err_text.contains("unknown command /definitely-unknown-cmd"),
        "existing unknown-command error text preserved, got: {err_text}"
    );
    assert_eq!(
        tasks_of(&view, vtc),
        before,
        "unknown slash must not touch task list"
    );
    assert_eq!(saves_of(&store).len(), before_saves);
    assert_zero_model_and_queue(&view, vtc, &store);
}
