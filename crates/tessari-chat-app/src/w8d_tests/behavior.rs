//! TDD RED tests for W8d OpenCode adoptions (`opencode_chat_adoption` filter, `app` crate).

use std::time::SystemTime;

use futures::StreamExt as _;
use tessari_chat_core::chats::draft::DraftStash;
use tessari_chat_core::chats::revert::RevertTracker;
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};
use tessari_chat_ui::views::ChatStore as _;

use crate::cloud_engine_test_support::{make_store, ok_or_panic, sse_reply_raw, KEY};
use crate::mcp_manager_http_fixture::LoopbackHttp;

fn mk_msg(cid: ChatId, role: Role, text: &str) -> ChatMessage {
    ChatMessage::new(MessageId::new(), cid, role, text, SystemTime::now()).expect("message")
}

#[test]
fn opencode_chat_adoption_revert_stage_unrevert_lossless_and_steps_back() {
    let cid = ChatId::new();
    let u1 = mk_msg(cid, Role::User, "first question");
    let a1 = mk_msg(cid, Role::Assistant, "first answer");
    let u2 = mk_msg(cid, Role::User, "second question");
    let a2 = mk_msg(cid, Role::Assistant, "second answer");
    let u1_id = u1.id();
    let a1_id = a1.id();
    let u2_id = u2.id();
    let msgs = vec![u1, a1, u2, a2];

    let fresh = RevertTracker::default();
    assert_eq!(
        fresh.next_undo_target(cid, &msgs).map(|(id, _)| id),
        Some(u2_id),
        "fresh /undo picks last user prompt"
    );

    let mut tracker = RevertTracker::default();
    let staged = tracker.stage(cid, &msgs, u2_id);
    assert!(staged.is_ok(), "stage on user message succeeds: {staged:?}");
    let st = staged.unwrap_or_else(|e| panic!("staged: {e}"));
    assert_eq!(st.restored_prompt, "second question");
    assert_eq!(
        st.hidden_count, 2,
        "target user message and following answer hidden"
    );
    let vis_ids: Vec<_> = tracker
        .visible_messages(cid, &msgs)
        .iter()
        .map(|m| m.id())
        .collect();
    assert_eq!(
        vis_ids,
        vec![u1_id, a1_id],
        "visible slice strictly before target (row.seq < hidden)"
    );
    assert_eq!(
        tracker.next_undo_target(cid, &msgs).map(|(id, _)| id),
        Some(u1_id),
        "second /undo steps back to earlier user prompt before boundary"
    );

    let re_staged = tracker.stage(cid, &msgs, u1_id);
    assert!(re_staged.is_ok(), "re-stage moves boundary");
    assert_eq!(tracker.visible_messages(cid, &msgs).len(), 0);

    let cleared = tracker.clear(cid);
    assert!(cleared.is_some(), "unrevert clears staged revert");
    assert_eq!(tracker.target_for(cid), None);
    assert_eq!(
        tracker.visible_messages(cid, &msgs).len(),
        4,
        "unrevert restores full original history losslessly"
    );
    assert_eq!(
        msgs.len(),
        4,
        "stage/unrevert never mutates underlying messages"
    );

    assert!(
        tracker.stage(cid, &msgs, a1_id).is_err(),
        "assistant target rejected"
    );
    assert_eq!(
        tracker.target_for(cid),
        None,
        "failed stage leaves tracker clean"
    );
}

async fn revert_store_with_loopback() -> (
    crate::store::StorageStore,
    tessari_chat_storage::Storage,
    crate::cloud_engine_test_support::TempDirGuard,
    LoopbackHttp,
) {
    let sse = concat!(
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    ).to_string();
    let srv = LoopbackHttp::start(move |_| sse_reply_raw(sse.clone()));
    let (store, storage, tmp) = make_store().await;
    let mut f =
        tessari_chat_ui::cloud_state::CloudProviderFormDraft::for_preset("kimi-subscription");
    f.base_url = srv.url("/v1");
    f.api_key = KEY.to_string();
    let rows = ok_or_panic(store.cloud_save(f).await).await;
    ok_or_panic(
        store
            .cloud_connect(rows[0].id.clone(), "k3.2-flash".to_string())
            .await,
    )
    .await;
    (store, storage, tmp, srv)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opencode_chat_adoption_revert_commit_truncates_storage_and_keeps_new_turn_clean() {
    let (store, storage, _tmp, srv) = revert_store_with_loopback().await;
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let cid = chat.id();
    let svc = storage.chats();
    let _u1 = svc
        .append_message(cid, Role::User, "first question keep", Vec::new())
        .await
        .expect("u1");
    let _a1 = svc
        .append_message(cid, Role::Assistant, "answer keep", Vec::new())
        .await
        .expect("a1");
    let u2 = svc
        .append_message(cid, Role::User, "second prompt reverted", Vec::new())
        .await
        .expect("u2");
    let _a2 = svc
        .append_message(cid, Role::Assistant, "answer reverted", Vec::new())
        .await
        .expect("a2");
    assert_eq!(svc.messages(cid).await.expect("msgs").len(), 4);

    let deleted = store
        .truncate_chat_from(cid, u2.id())
        .await
        .expect("truncate ok");
    assert_eq!(
        deleted, 2,
        "commit physically deletes boundary target and tail (>= boundary)"
    );
    let after = svc.messages(cid).await.expect("msgs after commit");
    assert_eq!(after.len(), 2, "only pre-boundary rows remain in storage");
    assert_eq!(after[0].content(), "first question keep");

    let second = store
        .truncate_chat_from(cid, u2.id())
        .await
        .expect("idempotent commit");
    assert_eq!(second, 0, "committing already-removed boundary returns 0");

    let mut stream = store.stream_reply(
        cid,
        "NEW_AFTER_COMMIT_PROMPT".to_string(),
        Vec::new(),
        tessari_chat_ui::ComposerMode::ChatOnly,
        tessari_chat_ui::ComposerEffort::High,
        None,
    );
    while let Some(ev) = stream.next().await {
        ev.unwrap_or_else(|e| panic!("stream err: {e}"));
    }
    drop(stream);

    let reqs: Vec<_> = srv
        .snapshot()
        .into_iter()
        .filter(|r| r.path.ends_with("/chat/completions"))
        .collect();
    assert_eq!(reqs.len(), 1, "one model request for new turn after commit");
    let body: String = reqs[0].raw_body.clone();
    assert!(
        body.contains("NEW_AFTER_COMMIT_PROMPT"),
        "new prompt in model request body"
    );
    assert!(
        body.contains("first question keep"),
        "pre-boundary prompt preserved in model context"
    );
    assert!(
        !body.contains("second prompt reverted"),
        "reverted user prompt excluded from model history: {body}"
    );
    assert!(
        !body.contains("answer reverted"),
        "reverted assistant answer excluded from model history"
    );
}

#[test]
fn opencode_chat_adoption_draft_stash_take_append_and_edit_safe_clear() {
    let mut st = DraftStash::default();
    let a = ChatId::new();
    let b = ChatId::new();
    st.save_draft(a, "note".to_string(), 4);
    assert!(st.has_draft(a), "saved draft is stashed");
    assert!(!st.has_draft(b), "drafts isolated per session");

    let appended = st.append_to_session_prompt(a, "restored", None, true);
    assert_eq!(
        appended, "note\n\nrestored",
        "appendPrompt joins with blank line"
    );
    assert!(
        st.has_draft(a),
        "unmounted append writes updated draft back into stash"
    );

    let after_clear = st.clear_restored_prompt(a, "note\n\nrestored plus user text");
    assert_eq!(
        after_clear, "note\n\n plus user text",
        "removePrompt removes only recorded segment + separator, keeping later text"
    );

    let mounted = st.append_to_session_prompt(b, "keep it", Some(""), true);
    assert_eq!(mounted, "keep it");
    let user_edited = "edited it by hand".to_string();
    assert_eq!(
        st.clear_restored_prompt(b, &user_edited),
        user_edited,
        "user-edited restored text must never be clobbered on unrevert"
    );

    st.save_draft(b, "stash b".to_string(), 0);
    assert_eq!(
        st.take_draft(b).map(|d| d.text),
        Some("stash b".to_string())
    );
    assert!(
        st.take_draft(b).is_none(),
        "take_draft consumes entry - no stale copy left"
    );
    assert!(!st.has_draft(b));

    let _ = st.append_to_session_prompt(a, "xyz", Some("pre"), true);
    st.forget_restored(a);
    assert_eq!(
        st.clear_restored_prompt(a, "pre\n\nxyz"),
        "pre\n\nxyz",
        "forget drops redo records after submit/clear"
    );
}
