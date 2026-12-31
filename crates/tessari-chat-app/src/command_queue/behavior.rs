//! TDD tests for W8c queue clear and immediate bypass send (`app` VAL filters).

use tessari_chat_ui::composer_keymap::{route_immediate_hotkey, SendRoute};
use tessari_chat_ui::views::ChatStore;

use crate::cloud_engine_test_support::{make_store, ok_or_panic, sse_reply_raw, KEY};
use crate::command_queue::SharedSteerQueue;
use crate::mcp_manager_http_fixture::LoopbackHttp;

async fn store_with_loopback() -> (
    crate::store::StorageStore,
    tessari_chat_storage::Storage,
    crate::cloud_engine_test_support::TempDirGuard,
    LoopbackHttp,
) {
    let sse = concat!(
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":null}]}\n\n",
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
async fn queue_clear_all_button_store_clears_pending_with_zero_sends_and_other_untouched() {
    let (store, storage, _tmp, srv) = store_with_loopback().await;
    let chat = ok_or_panic(store.create_chat(None).await).await;

    store.enqueue_steer_queue_command("/keep-a");
    store.enqueue_steer_text("keep text");
    store.enqueue_steer_queue_command("/keep-b");
    assert_eq!(store.steer_queue_pending_count(), 3);

    let other_q = SharedSteerQueue::new();
    other_q.enqueue("/other-chat-1");
    other_q.enqueue("/other-chat-2");

    let reqs_before = srv.snapshot().len();
    let removed = store.clear_store_queue_for_chat(chat.id());
    assert_eq!(removed, 3, "clear removed all 3 pending items");
    assert_eq!(
        store.steer_queue_pending_count(),
        0,
        "store queue empty immediately after clear"
    );
    assert_eq!(other_q.pending_len(), 2, "other queue untouched");
    assert_eq!(
        srv.snapshot().len(),
        reqs_before,
        "0 model HTTP dispatches caused by clear"
    );
    assert!(
        store.steer_queue_loss_accounting_holds(),
        "cleared items accounted in loss equation"
    );
    assert!(other_q.loss_accounting_holds());

    let stored = storage.chats().get_chat(chat.id()).await.expect("get chat");
    assert_eq!(
        stored.messages().len(),
        0,
        "0 messages appended to chat on clear"
    );
}

#[test]
fn queue_clear_all_button_pure_steer_queue_clear_counts_and_loss() {
    let mut q = crate::command_queue::SteerQueue::new();
    q.enqueue("t1");
    q.enqueue("/c1");
    q.enqueue("t2");
    assert_eq!(q.clear_pending(), 3);
    assert_eq!(q.pending_len(), 0);
    assert_eq!(q.clear_pending(), 0, "second clear removes nothing");
    assert!(q.loss_accounting_holds());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn send_hotkey_hint_and_immediate_send_app_bypass_inserts_zero_and_keeps_pending() {
    let (store, storage, _tmp, srv) = store_with_loopback().await;
    let chat = ok_or_panic(store.create_chat(None).await).await;

    assert_eq!(
        route_immediate_hotkey(true, true),
        SendRoute::ImmediateBypassQueue
    );
    assert_eq!(
        route_immediate_hotkey(false, true),
        SendRoute::DefaultSendOrNewline
    );
    assert_eq!(
        route_immediate_hotkey(false, false),
        SendRoute::DefaultSendOrNewline
    );

    store.enqueue_steer_queue_command("/pre-one");
    store.enqueue_steer_queue_command("/pre-two");
    assert_eq!(store.steer_queue_pending_count(), 2);

    ok_or_panic(
        store
            .send_now_bypassing_queue(chat.id(), "IMMEDIATE-BYPASS-MARKER".to_string())
            .await,
    )
    .await;

    assert_eq!(
        store.steer_queue_pending_count(),
        2,
        "immediate send added 0 items to pending queue"
    );
    assert!(store.steer_queue_loss_accounting_holds());
    let stored = storage.chats().get_chat(chat.id()).await.expect("get chat");
    let user_texts: Vec<&str> = stored
        .messages()
        .iter()
        .filter(|m| m.role() == tessari_chat_core::chats::Role::User)
        .map(|m| m.content())
        .collect();
    assert_eq!(
        user_texts,
        vec!["IMMEDIATE-BYPASS-MARKER"],
        "immediate message delivered straight to model turn, not into queue: {user_texts:?}"
    );
    let reqs: Vec<_> = srv
        .snapshot()
        .into_iter()
        .filter(|r| r.path.ends_with("/chat/completions"))
        .collect();
    assert_eq!(
        reqs.len(),
        1,
        "exactly 1 model HTTP call for immediate send"
    );
}
