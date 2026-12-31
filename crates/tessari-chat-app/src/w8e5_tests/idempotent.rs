//! Tests for SA-2 idempotent settlement notifications (`opencode_subagent_idem` filter).

use std::collections::BTreeSet;

use crate::subagents::{
    filter_new_notification_ids, settlement_notification_id, MAX_SEEN_NOTIFICATION_IDS,
};

#[test]
fn opencode_subagent_idem_notification_id_deterministic_and_filter_dedups_replay() {
    let id_a1 = settlement_notification_id("sa-7");
    let id_a2 = settlement_notification_id("sa-7");
    let id_b = settlement_notification_id("sa-8");
    assert!(!id_a1.is_empty(), "notification id must be non-empty");
    assert_eq!(
        id_a1, id_a2,
        "notification id deterministic for same child generation"
    );
    assert_ne!(
        id_a1, id_b,
        "different child generations get distinct notification ids"
    );

    let mut seen = BTreeSet::new();
    let batch = vec![id_a1.clone(), id_a1.clone(), id_b.clone()];
    let first = filter_new_notification_ids(&batch, &mut seen);
    assert_eq!(
        first,
        vec![id_a1.clone(), id_b.clone()],
        "batch deduplicates repeated ids preserving first order"
    );

    let replay = filter_new_notification_ids(&[id_b.clone(), id_a1.clone()], &mut seen);
    assert!(
        replay.is_empty(),
        "replayed notification ids suppressed by seen set"
    );
    assert_eq!(seen.len(), 2);
}

#[test]
fn opencode_subagent_idem_seen_set_bounded_cap() {
    let mut seen = BTreeSet::new();
    let mut next_n: u64 = 0;
    for _ in 0..(MAX_SEEN_NOTIFICATION_IDS + 32) {
        let id = format!("subagent-test-id-{next_n}");
        next_n = next_n.saturating_add(1);
        let out = filter_new_notification_ids(&[id], &mut seen);
        assert_eq!(out.len(), 1, "each brand-new id emitted once");
    }
    assert!(!seen.is_empty(), "seen set populated");
    assert!(
        seen.len() <= MAX_SEEN_NOTIFICATION_IDS,
        "seen set bounded by cap ({}, cap {MAX_SEEN_NOTIFICATION_IDS})",
        seen.len()
    );
}

#[test]
fn opencode_subagent_idem_settlement_text_clean_spacing_and_explicit_state() {
    let completed = tessari_chat_infrastructure::tools::render_subagent_settlement(
        "sa-9",
        "completed",
        "closing body",
    );
    assert_eq!(
        completed,
        "Background subagent sa-9 finished and will do no further work unless you send it more. Its closing message: closing body",
        "completed settlement has clean space separators without glued sentences"
    );
    let aborted =
        tessari_chat_infrastructure::tools::render_subagent_settlement("sa-10", "aborted", "");
    assert_eq!(
        aborted,
        "Background subagent sa-10 was stopped before it finished. It left no closing message.",
        "empty closing message formatted cleanly with space"
    );
    assert!(
        !completed.contains(".Its") && !completed.contains(".Its") && !aborted.contains(".It "),
        "no glued period-word tokens"
    );
}
