use gpui::TestAppContext;

use super::helpers::{
    assert_zero_model_and_queue, current_chat_id, mount_tasklist_fixture, notice_text, pump,
    saves_of, send_composer_text, stored_tasks, stream_calls, tasks_of,
};
use crate::app::TaskItem;
use crate::commands::BUILTIN_COMMANDS;

fn t(text: &str, done: bool) -> TaskItem {
    TaskItem {
        content: text.to_string(),
        done,
    }
}

#[test]
fn tasklist_commands_add_appends_persists_kv_and_updates_state_live() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) =
        mount_tasklist_fixture(&mut cx, vec![t("first", false), t("second", true)]);

    send_composer_text(&view, vtc, "/task-list-add append item");
    let after = tasks_of(&view, vtc);
    assert_eq!(after.len(), 3, "append must add one task to chat_tasks");
    assert_eq!(after[2].content, "append item");
    assert!(!after[2].done);
    let cid = current_chat_id(&view, vtc);
    let by_chat_len = view.read_with(vtc, |v, _| {
        v.state
            .tasks_by_chat
            .get(&cid)
            .map(|v| v.len())
            .unwrap_or(0)
    });
    assert_eq!(by_chat_len, 3, "tasks_by_chat must also update live");

    let saves = saves_of(&store);
    assert!(
        !saves.is_empty(),
        "command must persist via store save_chat_tasks_with_rev"
    );
    assert_eq!(saves.last().copied(), Some((cid, 3)));
    assert_eq!(
        stored_tasks(&store, cid),
        after,
        "persisted FakeStore KV must equal live chat_tasks"
    );

    assert!(
        vtc.debug_bounds("tasks-toggle-button").is_some(),
        "counter/island toggle remains visible"
    );
    assert!(
        !notice_text(&view, vtc).is_empty(),
        "non-destructive notice emitted on add"
    );
    assert!(
        view.read_with(vtc, |v, _| v.state.last_error.is_none()),
        "add must not raise destructive error"
    );
    assert_zero_model_and_queue(&view, vtc, &store);
}

#[test]
fn tasklist_commands_add_position_insert_clamp_and_alias() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) = mount_tasklist_fixture(&mut cx, vec![t("a", false), t("b", true)]);

    send_composer_text(&view, vtc, "/task-list-add inserted-top 1");
    let after1 = tasks_of(&view, vtc);
    assert_eq!(
        after1
            .iter()
            .map(|x| x.content.as_str())
            .collect::<Vec<_>>(),
        vec!["inserted-top", "a", "b"]
    );

    send_composer_text(&view, vtc, "/tasklist-add alias-tail 999");
    let after2 = tasks_of(&view, vtc);
    assert_eq!(after2.len(), 4);
    assert_eq!(
        after2.last().map(|x| x.content.as_str()),
        Some("alias-tail")
    );

    let cid = current_chat_id(&view, vtc);
    assert_eq!(
        stored_tasks(&store, cid),
        after2,
        "final list persisted in store KV"
    );
    assert!(view.read_with(vtc, |v, _| v.state.last_error.is_none()));
    assert_zero_model_and_queue(&view, vtc, &store);
}

#[test]
fn tasklist_commands_add_invalid_usage_non_mutating_zero_saves() {
    let mut cx = TestAppContext::single();
    let (store, view, vtc) =
        mount_tasklist_fixture(&mut cx, vec![t("keep 1", false), t("keep 2", true)]);
    let before_tasks = tasks_of(&view, vtc);
    let before_saves = saves_of(&store).len();

    for bad in [
        "/task-list-add",
        "/task-list-add    ",
        "/task-list-add hello 0",
        "/task-list-add {}",
        "/task-list-add {   }",
    ] {
        send_composer_text(&view, vtc, bad);
        assert_eq!(
            tasks_of(&view, vtc),
            before_tasks,
            "invalid input must not mutate list: {bad}"
        );
        assert_eq!(
            saves_of(&store).len(),
            before_saves,
            "invalid input must not write store: {bad}"
        );
        let n = notice_text(&view, vtc).to_lowercase();
        assert!(
            n.contains("usage"),
            "usage hint must appear in non-destructive notice for {bad}: {n}"
        );
        assert!(
            view.read_with(vtc, |v, _| v.state.last_error.is_none()),
            "usage notice must not use destructive error banner"
        );
        assert_eq!(stream_calls(&store), 0);
    }
    assert_zero_model_and_queue(&view, vtc, &store);
}

#[test]
fn tasklist_commands_palette_registration_and_run_command_path_local() {
    for req in ["/task-list-add", "/tasklist-show", "/tasklist-update"] {
        assert!(
            BUILTIN_COMMANDS.iter().any(|(n, _)| *n == req),
            "BUILTIN_COMMANDS must contain {req}"
        );
    }

    let mut cx = TestAppContext::single();
    let (store, view, vtc) = mount_tasklist_fixture(&mut cx, Vec::new());

    vtc.update(|_window, cx| {
        view.update(cx, |v, cx| {
            v.palette_open = true;
            cx.notify();
        });
    });
    pump(vtc, 3);
    let idx = view.read_with(vtc, |v, cx| {
        let rows = v.palette_rows(cx);
        rows.iter().position(|r| r.0 == "/tasklist-show")
    });
    let idx = idx.expect("/tasklist-show must be present in palette rows");
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.palette_index = idx;
            v.handle_palette_enter(window, cx);
        });
    });
    pump(vtc, 6);

    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "palette /tasklist-show opens popover"
    );
    assert!(
        vtc.debug_bounds("tasks-popover-panel").is_some(),
        "popover panel rendered via palette"
    );
    assert_eq!(
        stream_calls(&store),
        0,
        "palette tasklist command must not call model"
    );
    assert!(view.read_with(vtc, |v, _| v.state.last_error.is_none()));
    assert_zero_model_and_queue(&view, vtc, &store);
}
