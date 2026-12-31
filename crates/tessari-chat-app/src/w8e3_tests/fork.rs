//! Pure fork planner and real storage fork tests (`opencode_chat_fork` filter, `app`).

use tessari_chat_core::chats::fork::{
    default_fork_boundary, fork_message_slice, next_fork_title, ForkBoundary,
};
use tessari_chat_core::chats::{ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};
use tessari_chat_ui::views::ChatStore as _;

use crate::cloud_engine_test_support::make_store;

fn m(cid: ChatId, role: Role, text: &str) -> ChatMessage {
    ChatMessage::new(
        MessageId::new(),
        cid,
        role,
        text,
        std::time::SystemTime::now(),
    )
    .expect("msg")
}

#[test]
fn opencode_chat_fork_pure_boundaries_and_revert_default() {
    let cid = ChatId::new();
    let m0 = m(cid, Role::User, "m0");
    let m1 = m(cid, Role::Assistant, "m1");
    let m2 = m(cid, Role::User, "m2");
    let m3 = m(cid, Role::Assistant, "m3");
    let m4 = m(cid, Role::User, "m4");
    let m2_id = m2.id();
    let m4_id = m4.id();
    let msgs = vec![m0, m1, m2, m3, m4];

    let before = fork_message_slice(&msgs, m2_id, ForkBoundary::Before);
    assert!(before.is_ok(), "Before slice valid");
    assert_eq!(
        before.unwrap_or(&[]).len(),
        2,
        "Before excludes target message (2 messages before m2)"
    );

    let through = fork_message_slice(&msgs, m2_id, ForkBoundary::Through).unwrap_or(&[]);
    assert_eq!(through.len(), 3, "Through includes target message");
    assert_eq!(through[2].id(), m2_id);

    let at_last = fork_message_slice(&msgs, m4_id, ForkBoundary::Through).unwrap_or(&[]);
    assert_eq!(at_last.len(), 5, "Through at last message copies all 5");

    let unknown = fork_message_slice(&msgs, MessageId::new(), ForkBoundary::Through);
    assert!(
        unknown.is_err(),
        "unknown boundary message id rejected with Err"
    );

    let staged = MessageId::new();
    let explicit = MessageId::new();
    assert_eq!(
        default_fork_boundary(Some(explicit), Some(staged)),
        Some(explicit),
        "explicit before target overrides staged revert"
    );
    assert_eq!(
        default_fork_boundary(None, Some(staged)),
        Some(staged),
        "staged revert boundary used when explicit target omitted"
    );

    let t = next_fork_title("Design chat");
    assert!(
        t.contains("Design chat") && t != "Design chat",
        "fork title derived from source and marked as branch: {t}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opencode_chat_fork_store_persists_branch_keeps_source_intact_and_lineage() {
    let (store, storage, _tmp) = make_store().await;
    let chat = store.create_chat(None).await.expect("create source");
    let src_id = chat.id();
    let svc = storage.chats();
    let _u1 = svc
        .append_message(src_id, Role::User, "first question", Vec::new())
        .await
        .expect("u1");
    let _a1 = svc
        .append_message(src_id, Role::Assistant, "first answer", Vec::new())
        .await
        .expect("a1");
    let u2 = svc
        .append_message(src_id, Role::User, "second question boundary", Vec::new())
        .await
        .expect("u2");
    let _a2 = svc
        .append_message(src_id, Role::Assistant, "second answer", Vec::new())
        .await
        .expect("a2");
    let _u3 = svc
        .append_message(src_id, Role::User, "third question", Vec::new())
        .await
        .expect("u3");

    let res = store.fork_chat(src_id, u2.id(), true).await;
    assert!(
        res.is_ok(),
        "fork Through branch via store succeeds: {res:?}"
    );
    let fork = res.expect("forked chat");
    assert_ne!(fork.id(), src_id, "fork is a new independent chat id");
    assert_eq!(
        fork.messages().len(),
        3,
        "Through includes target boundary message (3 messages)"
    );
    assert_eq!(fork.messages()[2].content(), "second question boundary");

    // Source untouched.
    let src_after = svc.get_chat(src_id).await.expect("source reload");
    assert_eq!(
        src_after.messages().len(),
        5,
        "source chat message count unchanged (no deletion!)"
    );

    // Persisted reload from storage returns fork's copied messages.
    let fork_reloaded = svc
        .get_chat(fork.id())
        .await
        .expect("fork reload from storage");
    assert_eq!(
        fork_reloaded.messages().len(),
        3,
        "fork branch persisted in storage across reload"
    );
    assert_eq!(fork_reloaded.messages()[0].content(), "first question");

    // Before boundary fork excludes target.
    let before_fork = store
        .fork_chat(src_id, u2.id(), false)
        .await
        .expect("fork Before");
    assert_eq!(
        before_fork.messages().len(),
        2,
        "Before excludes boundary target (only 2 messages)"
    );

    // Parent lineage persisted in KV.
    let parent = storage
        .settings()
        .get::<String>(&format!("chat_fork_parent:{}", fork.id()))
        .await
        .expect("lineage read");
    assert_eq!(
        parent,
        Some(src_id.to_string()),
        "parent chat lineage persisted in settings KV"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opencode_chat_fork_branches_independent_from_each_other_and_source() {
    let (store, storage, _tmp) = make_store().await;
    let chat = store.create_chat(None).await.expect("create source");
    let src_id = chat.id();
    let svc = storage.chats();
    let m0 = svc
        .append_message(src_id, Role::User, "u0", Vec::new())
        .await
        .expect("m0");
    let m1 = svc
        .append_message(src_id, Role::User, "u1", Vec::new())
        .await
        .expect("m1");
    let _m2 = svc
        .append_message(src_id, Role::User, "u2", Vec::new())
        .await
        .expect("m2");

    let f1 = store
        .fork_chat(src_id, m1.id(), true)
        .await
        .expect("fork 1");
    let f2 = store
        .fork_chat(src_id, m0.id(), true)
        .await
        .expect("fork 2");

    assert_ne!(f1.id(), f2.id(), "two forks get distinct new chat ids");
    assert_ne!(f1.id(), src_id);
    assert_eq!(f1.messages().len(), 2);
    assert_eq!(f2.messages().len(), 1);

    let f1_again = svc.get_chat(f1.id()).await.expect("f1 reload");
    assert_eq!(
        f1_again.messages().len(),
        2,
        "second fork creation never mutates earlier branch"
    );
    assert_eq!(
        svc.get_chat(src_id).await.expect("src").messages().len(),
        3,
        "source still has all 3 original messages"
    );
}
