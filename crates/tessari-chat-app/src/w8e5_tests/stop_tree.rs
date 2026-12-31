//! Tests for SA-1 subagent stop-tree (`opencode_stop_tree` filter).

use crate::subagents::SubagentSupervisor;

#[test]
fn opencode_stop_tree_collects_descendants_by_owner_prefix_boundary() {
    let sup = SubagentSupervisor::new();
    sup.insert_test_handle("sa-1", "root-A", true, "completed", "");
    sup.insert_test_handle("sa-2", "root-A::sa-1", true, "completed", "");
    sup.insert_test_handle("sa-3", "root-A::sa-1::sa-2", false, "completed", "");
    sup.insert_test_handle("sa-other", "root-A-extra", true, "completed", "");

    let ids = sup.collect_descendant_handles_for_owner("root-A");
    assert_eq!(
        ids,
        vec!["sa-1".to_string(), "sa-2".to_string(), "sa-3".to_string()],
        "owner tree includes direct and nested descendants with exact '::' boundary, excluding 'root-A-extra'"
    );
}

#[test]
fn opencode_stop_tree_quiet_stop_cancels_all_descendants_and_suppresses_notices() {
    let sup = SubagentSupervisor::new();
    sup.insert_test_handle("sa-a", "own-Q", true, "completed", "");
    sup.insert_test_handle("sa-b", "own-Q::sa-a", true, "completed", "");
    sup.insert_test_handle("sa-c", "own-Q::sa-a::sa-b", true, "completed", "");
    sup.set_handle_settled_for_test("sa-b", "completed", "late child answer");

    sup.stop_owner_tree_quietly("own-Q");
    assert!(
        sup.is_owner_stopping_for_test("own-Q"),
        "owner marked stopping before child cancels"
    );
    assert!(
        sup.take_settled_notices("own-Q").is_empty(),
        "quiet stopping owner gets no late child settlement notices"
    );
}

#[test]
fn opencode_stop_tree_replay_after_clear_does_not_resurrect_old_notices_but_new_work_reports() {
    let sup = SubagentSupervisor::new();
    sup.insert_test_handle("sa-old", "owner-R", true, "completed", "");
    sup.set_handle_settled_for_test("sa-old", "completed", "OLD_ANSWER");

    sup.stop_owner_tree_quietly("owner-R");
    assert!(
        sup.take_settled_notices("owner-R").is_empty(),
        "quiet stop suppresses settlement while stopping"
    );

    sup.clear_stopping_for_new_prompt("owner-R");
    assert!(
        sup.take_settled_notices("owner-R").is_empty(),
        "old stopped child's notice never resurrected after new prompt clears stopping flag"
    );

    sup.insert_test_handle("sa-new", "owner-R", false, "completed", "NEW_ANSWER");
    let new_notices = sup.take_settled_notices("owner-R");
    assert_eq!(
        new_notices.len(),
        1,
        "new work spawned after new prompt delivers its notice once"
    );
    assert!(
        new_notices[0].contains("NEW_ANSWER"),
        "new notice contains new answer text: {new_notices:?}"
    );
}

#[test]
fn opencode_stop_tree_recursive_cancel_flags_reach_grandchildren() {
    let sup = SubagentSupervisor::new();
    sup.insert_test_handle("sa-x1", "own-T", true, "completed", "");
    sup.insert_test_handle("sa-x2", "own-T::sa-x1", true, "completed", "");
    sup.insert_test_handle("sa-x3", "own-T::sa-x1::sa-x2", true, "completed", "");
    sup.insert_test_handle("sa-unrelated", "own-T-sibling", true, "completed", "");

    sup.cancel_all_for_owner("own-T");
    assert!(sup.turn_cancel_for_test("sa-x1"), "direct child cancelled");
    assert!(sup.turn_cancel_for_test("sa-x2"), "nested child cancelled");
    assert!(
        sup.turn_cancel_for_test("sa-x3"),
        "grandchild cancelled by recursive cancel_all_for_owner"
    );
    assert!(
        !sup.turn_cancel_for_test("sa-unrelated"),
        "different owner with similar string prefix never cancelled"
    );
}
