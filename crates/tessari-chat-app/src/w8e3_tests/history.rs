//! Pure prompt history domain tests (`opencode_prompt_history` filter, `app`).

use tessari_chat_core::chats::history::{history_nav_allowed, PromptHistory};

#[test]
fn opencode_prompt_history_records_dedups_and_restores_draft() {
    let mut h = PromptHistory::default();
    h.record("one");
    h.record("one");
    h.record("two");
    assert_eq!(
        h.entries_len(),
        2,
        "consecutive duplicate prompt deduplicated on record"
    );

    assert_eq!(
        h.move_prev("draft in progress"),
        Some("two".to_string()),
        "first Up recalls newest prompt"
    );
    assert!(h.has_draft(), "live draft stashed on first history step");
    assert_eq!(
        h.move_prev("two"),
        Some("one".to_string()),
        "second Up recalls older prompt"
    );
    assert_eq!(
        h.move_prev("one"),
        None,
        "cannot step older than oldest entry"
    );

    assert_eq!(
        h.move_next("one"),
        Some("two".to_string()),
        "Down steps toward newer entry"
    );
    assert_eq!(
        h.move_next("two"),
        Some("draft in progress".to_string()),
        "returning to live position restores exact stashed draft"
    );
    assert_eq!(
        h.move_next("draft in progress"),
        None,
        "Down at live bottom position stays put"
    );
}

#[test]
fn opencode_prompt_history_edit_guard_reset_and_bounds() {
    let mut h = PromptHistory::default();
    h.record("p1");
    h.record("p2");
    assert_eq!(h.move_prev("current"), Some("p2".to_string()));

    // User edited recalled text so it no longer matches history entry at current index -> do not jump away.
    assert_eq!(
        h.move_prev("p2 EDITED BY USER"),
        None,
        "edited recalled text stops history navigation until reset/new input"
    );

    h.reset();
    assert_eq!(h.entries_len(), 2, "reset keeps recorded entries");
    assert_eq!(h.position(), 0);
    assert!(!h.has_draft());

    h.record("p3");
    h.record("p3");
    h.record("   ");
    assert_eq!(
        h.entries_len(),
        3,
        "only non-empty and non-consecutive-duplicate prompts recorded"
    );
}

#[test]
fn opencode_prompt_history_cursor_palette_guards_pure() {
    let text = "line one\nline two\nline three";
    assert!(
        history_nav_allowed(0, text, true, false, false),
        "Up at start of first line recalls history"
    );
    assert!(
        history_nav_allowed(text.len(), text, false, false, false),
        "Down at end of last line returns toward history/draft"
    );
    assert!(
        history_nav_allowed(4, "single line text", true, false, false),
        "Up on single-line input recalls history"
    );
    assert!(
        history_nav_allowed(4, "single line text", false, false, false),
        "Down on single-line input recalls history"
    );

    let mid = text.find("line two").unwrap_or(10);
    assert!(
        !history_nav_allowed(mid, text, true, false, false),
        "Up in middle multiline row moves cursor within text, not history"
    );
    assert!(
        !history_nav_allowed(mid, text, false, false, false),
        "Down in middle multiline row moves cursor within text, not history"
    );

    assert!(
        !history_nav_allowed(0, text, true, true, false),
        "Up never hijacked while command palette open"
    );
    assert!(
        !history_nav_allowed(0, text, true, false, true),
        "Up never hijacked while composer popup menu open"
    );
    assert!(
        !history_nav_allowed(text.len(), text, false, true, false),
        "Down never hijacked while palette open"
    );
}
