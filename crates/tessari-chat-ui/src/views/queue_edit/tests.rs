//! Window tests for queue raw command display, text priority and Edit modal.

use super::harness::*;
use crate::send_queue::{queue_item_preview_text, DrainMode, QueueActionKind};
use gpui::{point, Modifiers, TestAppContext};

#[gpui::test]
fn queue_window_shows_raw_commands_drains_plain_text_first_and_expands_on_dispatch(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store, cid) = mount(cx);

    submit_text(&view, vtc, "running turn");
    assert_eq!(store.sent_log(), vec![(cid, "running turn".to_string())]);

    submit_text(&view, vtc, "/plugin:ship release v2 --fast");
    submit_text(&view, vtc, "/rust-dev refactor this file");
    submit_text(&view, vtc, "plain urgent note");

    // Queue rows show raw commands and plain text, never expanded skill/plugin bodies.
    view.update(vtc, |v, cx| {
        let items = v.send_queue.items(cid);
        assert_eq!(items.len(), 3, "3 items queued behind active turn");
        let shown: Vec<&str> = items.iter().map(|i| i.display_text()).collect();
        assert_eq!(
            shown,
            vec![
                "/plugin:ship release v2 --fast",
                "/rust-dev refactor this file",
                "plain urgent note"
            ]
        );
        assert!(items[0].is_slash_command() && items[1].is_slash_command());
        assert!(!items[2].is_slash_command());
        assert!(
            !queue_item_preview_text(&items[0], 44).contains("EXPANDED"),
            "popover preview must not contain expanded body"
        );
        cx.notify();
    });
    draw_now(vtc);
    let ids: Vec<u64> = view.read_with(vtc, |v, _| {
        v.send_queue.items(cid).iter().map(|i| i.id).collect()
    });
    for id in &ids {
        assert!(
            has_selector(vtc, &format!("queue-act-edit-{id}")),
            "Edit button for {id}"
        );
        assert!(
            has_selector(vtc, &format!("queue-act-del-{id}")),
            "Del button for {id}"
        );
    }
    assert_eq!(store.sent_log().len(), 1, "nothing sent while busy");
    assert!(
        view.read_with(vtc, |_v, _| store
            .inner
            .skill_md_calls
            .lock()
            .map(|l| l.is_empty())
            .unwrap_or(false)),
        "skill body not loaded up front"
    );

    // Turn 0 finishes -> plain text runs FIRST ahead of all queued slash commands.
    store.close_turn(0, "r0");
    pump(vtc);
    assert_eq!(
        store.sent_log(),
        vec![
            (cid, "running turn".to_string()),
            (cid, "plain urgent note".to_string()),
        ],
        "plain text must overtake queued slash commands"
    );

    // After plain turn closes, plugin command runs with raw command as content and expanded body as skill.
    store.close_turn(1, "r1");
    pump(vtc);
    assert_eq!(
        store.sent_log().last(),
        Some(&(cid, "/plugin:ship release v2 --fast".to_string())),
        "plugin command stream content must be raw /command args, not expanded body"
    );
    assert_eq!(
        store.plugin_render_log(),
        vec![("plugin:ship".to_string(), "release v2 --fast".to_string())],
        "plugin body expanded at dispatch time with typed args"
    );
    let skills_after_plugin = store.skill_args_snapshot();
    let plugin_skill = skills_after_plugin.last().cloned().flatten();
    assert_eq!(
        plugin_skill,
        Some((
            "command /plugin:ship".to_string(),
            "PLUGIN EXPANDED BODY [release v2 --fast]".to_string()
        )),
        "expanded plugin body rides model instruction channel"
    );
    assert!(
        store
            .sent_log()
            .iter()
            .all(|(_, t)| !t.contains("EXPANDED BODY")),
        "expanded body never becomes the user message content"
    );

    // Next command is the skill command, also keeping raw command as content.
    store.close_turn(2, "r2");
    pump(vtc);
    assert_eq!(
        store.sent_log().last(),
        Some(&(cid, "/rust-dev refactor this file".to_string()))
    );
    let last_skill = store.skill_args_snapshot().last().cloned().flatten();
    assert!(
        last_skill
            .as_ref()
            .is_some_and(|(_, body)| body.contains("# Skill instructions")),
        "skill instructions delivered to model: {last_skill:?}"
    );
    store.close_turn(3, "r3");
    pump(vtc);
}

#[gpui::test]
fn queue_edit_modal_prefill_save_invalid_cancel_close_backdrop_and_delete(cx: &mut TestAppContext) {
    let (view, vtc, store, cid) = mount(cx);

    submit_text(&view, vtc, "running turn");
    submit_text(&view, vtc, "original text");
    submit_text(&view, vtc, "/plugin:ship orig args");

    let items = view.read_with(vtc, |v, _| v.send_queue.items(cid));
    assert_eq!(items.len(), 2, "two items queued");
    let text_id = items[0].id;
    let cmd_id = items[1].id;

    // Edit command -> modal opens with exact raw command prefilled.
    assert!(!has_selector(vtc, "queue-edit-modal-panel"));
    click_selector(vtc, &format!("queue-act-edit-{cmd_id}"));
    assert!(
        has_selector(vtc, "queue-edit-modal-panel"),
        "Edit modal opened"
    );
    assert_eq!(
        edit_input_value(&view, vtc),
        "/plugin:ship orig args",
        "command modal prefilled with raw typed command, not expanded body"
    );

    // Invalid command edit (missing leading slash) -> inline error, modal stays open, draft preserved.
    set_edit_input(&view, vtc, "missing-slash");
    click_selector(vtc, "queue-edit-save");
    assert!(
        has_selector(vtc, "queue-edit-modal-panel"),
        "stays open on invalid"
    );
    assert!(has_selector(vtc, "queue-edit-error"), "inline error shown");
    assert_eq!(
        edit_input_value(&view, vtc),
        "missing-slash",
        "user input preserved"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(cid))
            .into_iter()
            .find(|i| i.id == cmd_id)
            .map(|i| i.display_text().to_string()),
        Some("/plugin:ship orig args".to_string())
    );

    // Valid edit saves, updates item and closes modal, keeps loss accounting.
    set_edit_input(&view, vtc, "/plugin:ship updated args");
    click_selector(vtc, "queue-edit-save");
    assert!(
        !has_selector(vtc, "queue-edit-modal-panel"),
        "closed after save"
    );
    assert!(!has_selector(vtc, "queue-edit-error"));
    let after = view.read_with(vtc, |v, _| v.send_queue.items(cid));
    assert_eq!(
        after
            .iter()
            .find(|i| i.id == cmd_id)
            .map(|i| i.display_text()),
        Some("/plugin:ship updated args")
    );
    assert!(view.read_with(vtc, |v, _| v.send_queue.loss_accounting_holds()));

    // Edit plain text -> label/prefill is plain text; Cancel discards edits.
    click_selector(vtc, &format!("queue-act-edit-{text_id}"));
    assert_eq!(edit_input_value(&view, vtc), "original text");
    set_edit_input(&view, vtc, "cancelled change");
    click_selector(vtc, "queue-edit-cancel");
    assert!(!has_selector(vtc, "queue-edit-modal-panel"));
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(cid))[0].text,
        "original text"
    );

    // X button closes without saving.
    click_selector(vtc, &format!("queue-act-edit-{text_id}"));
    set_edit_input(&view, vtc, "x close change");
    click_selector(vtc, "queue-edit-close");
    assert!(!has_selector(vtc, "queue-edit-modal-panel"));
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(cid))[0].text,
        "original text"
    );

    // Backdrop click closes without saving.
    click_selector(vtc, &format!("queue-act-edit-{text_id}"));
    assert!(has_selector(vtc, "queue-edit-modal-panel"));
    vtc.simulate_click(point(gpui::px(2.0), gpui::px(2.0)), Modifiers::default());
    pump(vtc);
    assert!(
        !has_selector(vtc, "queue-edit-modal-panel"),
        "backdrop click closes modal"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(cid))[0].text,
        "original text"
    );

    // Escape closes without saving.
    click_selector(vtc, &format!("queue-act-edit-{text_id}"));
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "escape");
    pump(vtc);
    assert!(
        !has_selector(vtc, "queue-edit-modal-panel"),
        "Escape closes modal"
    );

    // Delete button removes only clicked item with zero LLM sends.
    click_selector(vtc, &format!("queue-act-del-{cmd_id}"));
    let remaining = view.read_with(vtc, |v, _| v.send_queue.items(cid));
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, text_id);
    assert_eq!(store.sent_log().len(), 1, "delete sent nothing to model");

    store.close_turn(0, "fin");
    pump(vtc);
}

#[gpui::test]
fn queue_command_resolution_error_clears_turn_slot_and_pauses_queue(cx: &mut TestAppContext) {
    let (view, vtc, store, cid) = mount(cx);
    submit_text(&view, vtc, "running");
    submit_text(&view, vtc, "/plugin:ship will-fail");
    submit_text(&view, vtc, "/plugin:ship second-cmd");

    if let Ok(mut err) = store.plugin_render_error.lock() {
        *err = Some("plugin command render failed".to_string());
    }
    store.close_turn(0, "done");
    pump(vtc);

    assert_eq!(
        store.sent_log().len(),
        1,
        "failed expansion sent nothing to model"
    );
    assert!(
        view.read_with(vtc, |v, _| v.active_turn_chat).is_none(),
        "active_turn_chat cleared on command resolution failure"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.mode(cid)),
        DrainMode::Paused,
        "remaining queue paused on command resolution failure"
    );
    assert_eq!(view.read_with(vtc, |v, _| v.send_queue.len(cid)), 1);

    if let Ok(mut err) = store.plugin_render_error.lock() {
        *err = None;
    }
    view.update(vtc, |v, cx| {
        v.queue_action_for_chat(QueueActionKind::SendAll, 0, cid, cx);
    });
    pump(vtc);
    assert_eq!(
        store.sent_log().last(),
        Some(&(cid, "/plugin:ship second-cmd".to_string())),
        "explicit Send all after error dispatches remaining command as raw text"
    );
    store.close_turn(1, "ok");
    pump(vtc);
}
