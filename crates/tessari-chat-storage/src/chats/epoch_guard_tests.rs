//! TDD guards for write-only timestamps: `now` is assigned on message write,
//! and reads never re-key, mutate or move stored message rows (user directive P1-D).

use std::sync::Arc;
use std::time::UNIX_EPOCH;

use tessari_chat_core::chats::Role;
use tessari_chat_types::{ChatId, MessageId};

use super::{ChatRepository, ChatService, MemoryChatRepository, MessageEntity};

fn zero_user_entity(chat_id: ChatId, content: &str) -> (MessageId, MessageEntity) {
    let mid = MessageId::new();
    let entity = MessageEntity {
        id: mid.to_string(),
        chat_id: chat_id.to_string(),
        role: "user".to_string(),
        content: content.to_string(),
        attachment_path: Some("/tmp/shot1.png".to_string()),
        attachments: vec!["/tmp/shot1.png".to_string()],
        prompt_tokens: None,
        completion_tokens: None,
        reasoning: None,
        created_at_millis: 0,
    };
    (mid, entity)
}

fn row_fingerprints(rows: &[MessageEntity]) -> Vec<(String, i64, String)> {
    rows.iter()
        .map(|r| (r.id.clone(), r.created_at_millis, r.content.clone()))
        .collect()
}

#[tokio::test]
async fn first_append_after_restart_gets_real_now_and_next_is_monotonic() {
    let repo = Arc::new(MemoryChatRepository::default());
    let dyn_repo: Arc<dyn ChatRepository> = repo.clone();
    let svc = ChatService::new(dyn_repo);

    let chat = svc
        .create_chat(Some("write-only-now".to_string()), None)
        .await
        .expect("create chat");
    let cid = chat.id();

    let first = svc
        .append_message(cid, Role::User, "first after fresh service", Vec::new())
        .await
        .expect("append first");
    let second = svc
        .append_message(cid, Role::Assistant, "second", Vec::new())
        .await
        .expect("append second");

    let first_ms = first
        .created_at()
        .duration_since(UNIX_EPOCH)
        .expect("after epoch")
        .as_millis();
    let second_ms = second
        .created_at()
        .duration_since(UNIX_EPOCH)
        .expect("after epoch")
        .as_millis();
    assert!(first_ms > 1_700_000_000_000, "first_ms={first_ms}");
    assert!(second_ms > first_ms, "first={first_ms} second={second_ms}");

    let rows = repo.list_messages(&cid.to_string()).await.expect("list");
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.created_at_millis > 1_700_000_000_000));
    assert!(rows[1].created_at_millis > rows[0].created_at_millis);
}

#[tokio::test]
async fn read_path_does_not_mutate_or_move_stored_rows() {
    let repo = Arc::new(MemoryChatRepository::default());
    let dyn_repo: Arc<dyn ChatRepository> = repo.clone();
    let svc = ChatService::new(dyn_repo);

    let chat = svc
        .create_chat(Some("no-read-repair".to_string()), None)
        .await
        .expect("create chat");
    let cid = chat.id();

    // Simulate a legacy stored row that carries millis=0 (plus a later row).
    let (zero_mid, zero_entity) = zero_user_entity(cid, "LEGACY-ZERO-ROW");
    repo.append_message(&zero_entity)
        .await
        .expect("seed zero row");
    svc.append_message(cid, Role::Assistant, "REAL-TIMESTAMP-ROW", Vec::new())
        .await
        .expect("append real row");

    let before = repo.list_messages(&cid.to_string()).await.expect("before");
    let before_fp = row_fingerprints(&before);
    assert_eq!(before_fp[0].1, 0);

    // Every read surface must be a pure read: get_chat and list_chats both call messages_for.
    let loaded = svc.get_chat(cid).await.expect("get chat");
    assert_eq!(loaded.messages().len(), 2);
    svc.list_chats().await.expect("list chats");
    let loaded_again = svc.get_chat(cid).await.expect("get chat again");
    assert_eq!(loaded_again.messages().len(), 2);

    let after = repo.list_messages(&cid.to_string()).await.expect("after");
    assert_eq!(
        row_fingerprints(&after),
        before_fp,
        "read path must never change created_at_millis or move stored rows"
    );

    // Usage recording updates the row in place and preserves its stored timestamp.
    svc.set_message_usage(cid, zero_mid, 5, 6)
        .await
        .expect("usage on zero row");
    let rows_after_usage = repo
        .list_messages(&cid.to_string())
        .await
        .expect("usage base");
    assert_eq!(
        row_fingerprints(&rows_after_usage),
        before_fp,
        "usage update must preserve stored created_at_millis and position"
    );

    // New writes still stamp real `now` even when legacy zero rows exist.
    let next = svc
        .append_message(cid, Role::User, "NEW-WRITE-AFTER-ZERO", Vec::new())
        .await
        .expect("append next");
    let next_ms = next
        .created_at()
        .duration_since(UNIX_EPOCH)
        .expect("after epoch")
        .as_millis();
    assert!(next_ms > 1_700_000_000_000, "next_ms={next_ms}");
}

#[tokio::test]
async fn set_message_usage_preserves_created_at_and_never_duplicates() {
    let repo = Arc::new(MemoryChatRepository::default());
    let dyn_repo: Arc<dyn ChatRepository> = repo.clone();
    let svc = ChatService::new(dyn_repo);

    let chat = svc.create_chat(None, None).await.expect("create chat");
    let cid = chat.id();

    let (zero_mid, zero_entity) = zero_user_entity(cid, "ZERO-WITH-USAGE");
    repo.append_message(&zero_entity).await.expect("seed zero");
    svc.set_message_usage(cid, zero_mid, 11, 22)
        .await
        .expect("usage on zero row");

    let normal = svc
        .append_message(
            cid,
            Role::Assistant,
            "NORMAL-WITH-USAGE",
            vec!["a.png".to_string()],
        )
        .await
        .expect("append normal");
    let normal_ms = i64::try_from(
        normal
            .created_at()
            .duration_since(UNIX_EPOCH)
            .expect("epoch")
            .as_millis(),
    )
    .expect("millis fit i64");
    let updated_normal = svc
        .set_message_usage(cid, normal.id(), 33, 44)
        .await
        .expect("usage on normal");

    let rows = repo.list_messages(&cid.to_string()).await.expect("list");
    assert_eq!(rows.len(), 2, "no duplicate rows after usage updates");
    let zero_row = rows
        .iter()
        .find(|r| r.content == "ZERO-WITH-USAGE")
        .expect("zero row");
    assert_eq!(
        zero_row.created_at_millis, 0,
        "usage update must not rewrite created_at"
    );
    assert_eq!(zero_row.prompt_tokens, Some(11));
    assert_eq!(zero_row.completion_tokens, Some(22));

    let norm_row = rows
        .iter()
        .find(|r| r.content == "NORMAL-WITH-USAGE")
        .expect("normal row");
    assert_eq!(norm_row.created_at_millis, normal_ms);
    assert_eq!(norm_row.attachments, vec!["a.png".to_string()]);
    assert_eq!(updated_normal.attachments(), &["a.png".to_string()]);
}
