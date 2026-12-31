//! Real-store integration tests for terminal chat lock (`terminal_chat_lock` filter).

use std::sync::Arc;

use tessari_chat_core::chats::Role;
use tessari_chat_infrastructure::models_discovery::ModelDiscovery;
use tessari_chat_types::EngineId;
use tessari_chat_ui::views::ChatStore;

use super::detector::TerminalSignalInput;
use crate::cloud_engine_test_support::{
    make_store, ok_or_panic, sse_reply_raw, NoopEngine, TempDirGuard, KEY,
};
use crate::mcp_manager_http_fixture::LoopbackHttp;
use crate::store::{StorageServices, StorageStore};
use tessari_chat_storage::Storage;

async fn connected_store() -> (StorageStore, Storage, TempDirGuard, LoopbackHttp) {
    let sse = concat!(
        "data: {\"id\":\"t1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"t1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"k3.2-flash\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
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

async fn run_stream_to_end(
    store: &StorageStore,
    chat_id: tessari_chat_types::ChatId,
    prompt: &str,
) {
    use futures::StreamExt;
    let mut s = store.stream_reply(
        chat_id,
        prompt.to_string(),
        Vec::new(),
        tessari_chat_ui::ComposerMode::ChatOnly,
        tessari_chat_ui::ComposerEffort::High,
        None,
    );
    while let Some(ev) = s.next().await {
        if let Err(e) = ev {
            panic!("stream error: {e}");
        }
    }
}

fn completion_reqs(srv: &LoopbackHttp) -> usize {
    srv.snapshot()
        .iter()
        .filter(|r| r.path.ends_with("/chat/completions"))
        .count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn terminal_chat_lock_store_blocks_user_rows_and_model_turns_and_holds_non_terminal_control()
{
    let (store, storage, _tmp, srv) = connected_store().await;
    let locked_chat = ok_or_panic(store.create_chat(None).await).await;
    let control_chat = ok_or_panic(store.create_chat(None).await).await;

    ok_or_panic(
        store
            .mark_chat_terminal_overflow(locked_chat.id(), "terminal overflow reached".to_string())
            .await,
    )
    .await;
    let lock = ok_or_panic(store.chat_terminal_overflow_lock(locked_chat.id()).await).await;
    assert!(lock.is_some(), "persisted terminal lock must be readable");
    assert!(
        lock.as_ref().is_some_and(|l| l.marked_at_ms > 0),
        "persisted lock carries timestamp"
    );
    assert_eq!(
        lock.map(|l| l.reason),
        Some("terminal overflow reached".to_string())
    );

    let before_reqs = completion_reqs(&srv);
    run_stream_to_end(&store, locked_chat.id(), "must NOT be sent").await;
    assert_eq!(
        completion_reqs(&srv),
        before_reqs,
        "0 model HTTP calls for terminal-locked chat"
    );

    let stored_locked = storage
        .chats()
        .get_chat(locked_chat.id())
        .await
        .expect("load locked chat");
    let user_rows: Vec<&str> = stored_locked
        .messages()
        .iter()
        .filter(|m| m.role() == Role::User)
        .map(|m| m.content())
        .collect();
    assert_eq!(
        user_rows.len(),
        0,
        "0 user messages appended to terminal-locked chat: {user_rows:?}"
    );

    run_stream_to_end(&store, control_chat.id(), "control works").await;
    let stored_control = storage
        .chats()
        .get_chat(control_chat.id())
        .await
        .expect("load control chat");
    assert_eq!(
        stored_control
            .messages()
            .iter()
            .filter(|m| m.role() == Role::User)
            .count(),
        1,
        "non-terminal control chat unaffected"
    );
    assert!(
        completion_reqs(&srv) > before_reqs,
        "control chat still reaches model"
    );

    let overflow_sig = TerminalSignalInput {
        compactable_context_overflow: true,
        provider_error_code: Some("context_length_exceeded".into()),
        http_status: Some(400),
        finish_reason: Some("stop".into()),
        ..Default::default()
    };
    assert!(
        !ok_or_panic(
            store
                .detect_and_mark_terminal_signal(control_chat.id(), &overflow_sig)
                .await
        )
        .await
    );
    assert!(
        ok_or_panic(store.chat_terminal_overflow_lock(control_chat.id()).await)
            .await
            .is_none()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn terminal_chat_lock_persists_across_fresh_store_instance_and_signal_marking() {
    let (store, storage, tmp, _srv) = connected_store().await;
    let chat = ok_or_panic(store.create_chat(None).await).await;
    let closed_sig = TerminalSignalInput {
        session_closed: true,
        ..Default::default()
    };
    assert!(
        ok_or_panic(
            store
                .detect_and_mark_terminal_signal(chat.id(), &closed_sig)
                .await
        )
        .await,
        "terminal session_closed signal marks chat"
    );
    let l1 = ok_or_panic(store.chat_terminal_overflow_lock(chat.id()).await).await;
    assert!(
        l1.as_ref().is_some_and(|l| l.marked_at_ms > 0),
        "lock persisted with timestamp"
    );

    let services2 = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    let store2 = StorageStore::new(
        services2,
        tmp.0.join("engines2"),
        Vec::new(),
        Arc::new(NoopEngine),
        EngineId::new("fake2"),
        "fake2".to_string(),
        ModelDiscovery::default(),
    );
    let reloaded = ok_or_panic(store2.chat_terminal_overflow_lock(chat.id()).await).await;
    assert!(
        reloaded.as_ref().is_some_and(|l| !l.reason.is_empty()),
        "lock must survive fresh StorageStore instance reload"
    );
}
