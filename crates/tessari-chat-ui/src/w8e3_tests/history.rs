//! RootView prompt history tests (`opencode_prompt_history` filter, `ui`).

use std::sync::Arc;

use gpui::TestAppContext;

use crate::views::queue_window_store::QueueWindowStore;

use super::shared::{chat_with_msgs, composer_text, mount_root, set_composer};

#[gpui::test]
fn opencode_prompt_history_prev_next_recalls_and_restores_live_draft(cx: &mut TestAppContext) {
    let ca = chat_with_msgs("A", &["hi"]);
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store, Some(a_id));

    view.update(vtc, |v, _| {
        v.record_prompt_for_history("first sent prompt");
        v.record_prompt_for_history("second sent prompt");
    });
    set_composer(&view, vtc, "my unsent draft");

    let h1 = vtc.update(|window, cx| view.update(cx, |v, cx| v.history_recall_prev(window, cx)));
    assert!(h1, "history_recall_prev handled Up from live draft");
    assert_eq!(
        composer_text(&view, vtc),
        "second sent prompt",
        "Up recalls newest sent prompt"
    );

    let h2 = vtc.update(|window, cx| view.update(cx, |v, cx| v.history_recall_prev(window, cx)));
    assert!(h2);
    assert_eq!(
        composer_text(&view, vtc),
        "first sent prompt",
        "second Up recalls older prompt"
    );

    assert!(vtc.update(|window, cx| view.update(cx, |v, cx| v.history_recall_next(window, cx))));
    assert_eq!(composer_text(&view, vtc), "second sent prompt");
    assert!(vtc.update(|window, cx| view.update(cx, |v, cx| v.history_recall_next(window, cx))));
    assert_eq!(
        composer_text(&view, vtc),
        "my unsent draft",
        "returning to bottom restores exact unsent draft"
    );
}

#[gpui::test]
fn opencode_prompt_history_palette_open_blocks_hijack_and_closed_allows(cx: &mut TestAppContext) {
    let ca = chat_with_msgs("A", &["hi"]);
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store, Some(a_id));
    view.update(vtc, |v, _| v.record_prompt_for_history("remembered prompt"));
    set_composer(&view, vtc, "abc");

    view.update(vtc, |v, _| v.palette_open = true);
    let blocked =
        vtc.update(|window, cx| view.update(cx, |v, cx| v.history_recall_prev(window, cx)));
    assert!(!blocked, "Up not consumed for history while palette open");
    assert_eq!(
        composer_text(&view, vtc),
        "abc",
        "composer text untouched while palette open"
    );

    view.update(vtc, |v, _| v.palette_open = false);
    let allowed =
        vtc.update(|window, cx| view.update(cx, |v, cx| v.history_recall_prev(window, cx)));
    assert!(allowed, "Up recalls history once palette closed");
    assert_eq!(composer_text(&view, vtc), "remembered prompt");
}

#[gpui::test]
fn opencode_prompt_history_begin_reply_records_sent_prompts_once_deduped(cx: &mut TestAppContext) {
    let ca = chat_with_msgs("A", &["hi"]);
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store, Some(a_id));

    view.update(vtc, |v, cx| {
        v.begin_reply_for(
            Some(a_id),
            "turn prompt alpha".to_string(),
            Vec::new(),
            None,
            cx,
        );
    });
    view.update(vtc, |v, cx| {
        v.begin_reply_for(
            Some(a_id),
            "turn prompt alpha".to_string(),
            Vec::new(),
            None,
            cx,
        );
    });
    view.update(vtc, |v, cx| {
        v.begin_reply_for(
            Some(a_id),
            "turn prompt beta".to_string(),
            Vec::new(),
            None,
            cx,
        );
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    let len = view.read_with(vtc, |v, _| v.prompt_history.entries_len());
    assert_eq!(
        len, 2,
        "begin_reply_for records sent prompts into history with consecutive dedup"
    );
}
