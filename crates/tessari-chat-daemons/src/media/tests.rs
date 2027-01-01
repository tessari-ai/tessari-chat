//! Policy, gate adapter and chat-scanner separation tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

use futures::stream::BoxStream;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};

use super::gate::{
    CallbackChatMemoryGate, ChatMemoryGate, EngineHandleMemoryGate, ManagedChatEngineSlot,
};
use super::memory_policy::{can_evict_session, eviction_plan, ChatSessionInfo, EvictPolicy};

#[test]
fn can_evict_session_keeps_embeddings_and_voice() {
    assert!(can_evict_session(&ChatSessionInfo::chat("c1", Some(10))));
    assert!(!can_evict_session(&ChatSessionInfo::embedding("e1", 10)));
    let voice = ChatSessionInfo {
        id: "v1".into(),
        bytes: Some(10),
        embedding: false,
        is_voice: true,
    };
    assert!(!can_evict_session(&voice));
}

#[test]
fn eviction_plan_only_if_needed_deterministic_order_and_embedding_keep() {
    let sessions = vec![
        ChatSessionInfo::embedding("emb", 4_000_000_000),
        ChatSessionInfo::chat("small", Some(2_000_000_000)),
        ChatSessionInfo::chat("big", Some(8_000_000_000)),
        ChatSessionInfo::chat("unknown", None),
    ];
    let plan = eviction_plan(
        6_000_000_000,
        EvictPolicy::OnlyIfNeeded,
        &sessions,
        true,
        true,
        14_000_000_000,
    );
    assert_eq!(
        plan.chat_ids,
        vec!["unknown".to_string(), "big".to_string()],
        "plan={plan:?}"
    );
    assert!(!plan.evict_voice && plan.fits_after);

    let fit = eviction_plan(
        6_000_000_000,
        EvictPolicy::OnlyIfNeeded,
        &sessions,
        true,
        true,
        25_000_000_000,
    );
    assert!(fit.chat_ids.is_empty() && fit.fits_after);

    let vp = eviction_plan(
        14_000_000_000,
        EvictPolicy::OnlyIfNeeded,
        &sessions,
        true,
        false,
        14_000_000_000,
    );
    assert!(
        vp.evict_voice,
        "expected voice eviction when keep_voice=false and still over budget: {vp:?}"
    );
    let vp_keep = eviction_plan(
        14_000_000_000,
        EvictPolicy::OnlyIfNeeded,
        &sessions,
        true,
        true,
        14_000_000_000,
    );
    assert!(!vp_keep.evict_voice);

    let never = eviction_plan(
        50_000_000_000,
        EvictPolicy::Never,
        &sessions,
        true,
        false,
        14_000_000_000,
    );
    assert!(never.chat_ids.is_empty() && !never.evict_voice && !never.fits_after);

    let always = eviction_plan(
        1_000_000,
        EvictPolicy::Always,
        &sessions,
        true,
        false,
        14_000_000_000,
    );
    assert_eq!(always.chat_ids.len(), 3);
    assert!(!always.chat_ids.contains(&"emb".to_string()));
    assert!(always.fits_after);
}

#[tokio::test]
async fn callback_gate_delegates_to_closures() -> crate::Result<()> {
    let items = vec![ChatSessionInfo::chat("c1", Some(5))];
    let removed = Arc::new(StdMutex::new(Vec::<String>::new()));
    let removed_c = Arc::clone(&removed);
    let gate = CallbackChatMemoryGate::new(
        move || {
            let it = items.clone();
            Box::pin(async move { Ok(it) })
        },
        move |id: &str| {
            let id = id.to_string();
            let r = Arc::clone(&removed_c);
            Box::pin(async move {
                r.lock()
                    .map(|mut g| {
                        g.push(id);
                        true
                    })
                    .map_err(|_| crate::Error::backend("lock"))
            })
        },
        || Box::pin(async move { Ok(true) }),
    );
    let listed = gate.resident_chat_sessions().await?;
    assert_eq!(listed.len(), 1);
    assert!(gate.evict_chat_session("c1").await?);
    assert_eq!(removed.lock().map(|g| g.len()).unwrap_or(0), 1);
    assert!(gate.evict_voice().await?);
    Ok(())
}

struct FakeChatEngine {
    shutdown_calls: Arc<AtomicUsize>,
}

impl Engine for FakeChatEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(futures::stream::empty())
    }
    fn shutdown(&self) -> futures::future::BoxFuture<'_, ()> {
        let c = Arc::clone(&self.shutdown_calls);
        Box::pin(async move {
            c.fetch_add(1, Ordering::SeqCst);
        })
    }
}

#[tokio::test]
async fn engine_handle_gate_evicts_non_embedding_via_real_engine_shutdown_and_keeps_embedding(
) -> crate::Result<()> {
    let c_chat = Arc::new(AtomicUsize::new(0));
    let c_emb = Arc::new(AtomicUsize::new(0));
    let slots = vec![
        ManagedChatEngineSlot {
            info: ChatSessionInfo::embedding("emb1", 1_000),
            engine: Arc::new(FakeChatEngine {
                shutdown_calls: Arc::clone(&c_emb),
            }),
        },
        ManagedChatEngineSlot {
            info: ChatSessionInfo::chat("chat1", Some(2_000)),
            engine: Arc::new(FakeChatEngine {
                shutdown_calls: Arc::clone(&c_chat),
            }),
        },
    ];
    let gate = EngineHandleMemoryGate::new(slots);
    assert_eq!(gate.resident_chat_sessions().await?.len(), 2);
    assert!(!gate.evict_chat_session("emb1").await?);
    assert_eq!(c_emb.load(Ordering::SeqCst), 0);
    assert!(gate.evict_chat_session("chat1").await?);
    assert_eq!(c_chat.load(Ordering::SeqCst), 1);
    assert!(!gate.evict_chat_session("chat1").await?);
    assert_eq!(c_chat.load(Ordering::SeqCst), 1);
    assert_eq!(gate.len().await, 1);
    Ok(())
}

#[test]
fn chat_model_discovery_does_not_list_media_weights_folder(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use tessari_chat_infrastructure::models_discovery::ModelDiscovery;
    let root = std::env::temp_dir().join(format!("w009-chat-scan-{}", uuid::Uuid::new_v4()));
    let media_dir = root.join("models").join("media").join("speech");
    std::fs::create_dir_all(&media_dir)?;
    std::fs::write(
        media_dir.join("qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"),
        b"GGUF-fake",
    )?;
    let disc = ModelDiscovery::with_only_tessari_root(root.join("models"));
    let found = disc.scan();
    assert!(
        found
            .iter()
            .all(|m| !m.path.to_string_lossy().contains("qwen3-tts")),
        "chat scanner listed media DiT weights: {found:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn policy_for_system_ram_computes_ram_minus_reserve() {
    let p = super::memory_policy::policy_for_system_ram();
    assert_eq!(
        p.unified_reserve_bytes,
        tessari_chat_engine::UNIFIED_RESERVE_BYTES
    );
    let mut sys = sysinfo::System::new_all();
    sys.refresh_memory();
    let ram = sys.total_memory();
    if ram > p.unified_reserve_bytes {
        assert_eq!(p.coexist_budget_bytes, ram - p.unified_reserve_bytes);
    } else {
        assert_eq!(
            p.coexist_budget_bytes,
            super::memory_policy::MemoryPolicy::default().coexist_budget_bytes
        );
    }
}
