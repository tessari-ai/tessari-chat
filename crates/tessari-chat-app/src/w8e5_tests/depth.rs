//! Tests for SA-3 subagent nesting depth limit (`opencode_subagent_depth` filter).

use serde_json::json;

use crate::b6_support::{child_ctx, run_rt, FakeEngine, FakeMode};
use crate::subagents::{
    depth_allowed, owner_nesting_depth, SubagentSupervisor, MAX_SUBAGENT_DEPTH,
};
use tessari_chat_ui::ComposerMode;

#[test]
fn opencode_subagent_depth_counts_sa_handle_segments_only_pure() {
    assert_eq!(owner_nesting_depth("chat-root"), 0);
    assert_eq!(
        owner_nesting_depth("chat-root::sa-1"),
        1,
        "one nested handle segment -> depth 1"
    );
    assert_eq!(
        owner_nesting_depth("chat-root::sa-1::sa-2"),
        2,
        "two handle segments -> depth 2"
    );
    assert_eq!(
        owner_nesting_depth("chat-root::sa-x"),
        0,
        "non-numeric sa segment is not a child handle segment"
    );
    assert_eq!(
        owner_nesting_depth("chat-root::sa-10::sa-2"),
        2,
        "multi-digit handle numbers counted once each"
    );
}

#[test]
fn opencode_subagent_depth_boundary_allowed_vs_rejected_pure() {
    let cap = MAX_SUBAGENT_DEPTH;
    assert!(
        cap >= 2,
        "default depth cap allows parent-child-grandchild chains (got {cap})"
    );
    let below = format!("chat-root{}", "::sa-1".repeat(cap - 1));
    let at_max = format!("chat-root{}", "::sa-1".repeat(cap));
    assert!(owner_nesting_depth(&at_max) == cap);
    assert!(
        depth_allowed(&below, cap),
        "child at exactly max_depth allowed"
    );
    assert!(
        !depth_allowed(&at_max, cap),
        "child exceeding max_depth rejected"
    );
}

#[test]
fn opencode_subagent_depth_spawn_rejects_over_limit_via_public_spawn() {
    run_rt(async {
        let deep_owner = "chat-deep::sa-1::sa-2::sa-3::sa-4::sa-5::sa-6";
        let ctx = child_ctx(
            FakeEngine::new(FakeMode::Hang, vec![]),
            deep_owner,
            ComposerMode::Auto,
        );
        let sup = SubagentSupervisor::new();
        let res = sup.spawn(
            "subagent",
            &json!({"description":"deep spawn","prompt":"task"}),
            &ctx,
        );
        assert!(
            res.is_err(),
            "spawn above depth limit must return Err before launching worker: {res:?}"
        );
        let msg = res.err().unwrap_or_default();
        assert!(
            msg.to_lowercase().contains("depth"),
            "error message mentions depth limit: {msg}"
        );
    });
}
