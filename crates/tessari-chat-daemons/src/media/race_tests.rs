//! Multi-threaded serial arbiter race tests and cross-engine eviction order tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

use super::arbiter::{MediaArbiter, MediaSessionClass, ResidentMedia};
use super::gate::{ChatMemoryGate, GateFuture};
use super::memory_policy::{ChatSessionInfo, EvictPolicy, MemoryPolicy};

struct RecordingGate {
    sessions: Arc<StdMutex<Vec<ChatSessionInfo>>>,
    in_critical: Arc<AtomicUsize>,
    max_in_critical: Arc<AtomicUsize>,
    evict_log: Arc<StdMutex<Vec<String>>>,
}

impl ChatMemoryGate for RecordingGate {
    fn resident_chat_sessions(&self) -> GateFuture<'_, crate::Result<Vec<ChatSessionInfo>>> {
        let s = Arc::clone(&self.sessions);
        Box::pin(async move {
            s.lock()
                .map(|g| g.clone())
                .map_err(|_| crate::Error::backend("lock"))
        })
    }

    fn evict_chat_session(&self, id: &str) -> GateFuture<'_, crate::Result<bool>> {
        let now = self
            .in_critical
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        self.max_in_critical.fetch_max(now, Ordering::SeqCst);
        let id_owned = id.to_string();
        let sessions = Arc::clone(&self.sessions);
        let log = Arc::clone(&self.evict_log);
        let in_c = Arc::clone(&self.in_critical);
        Box::pin(async move {
            for _ in 0..3 {
                tokio::task::yield_now().await;
            }
            let removed = match sessions.lock() {
                Ok(mut g) => {
                    let before = g.len();
                    g.retain(|s| s.id != id_owned);
                    g.len() != before
                }
                Err(_) => false,
            };
            if let Ok(mut l) = log.lock() {
                l.push(id_owned);
            }
            in_c.fetch_sub(1, Ordering::SeqCst);
            Ok(removed)
        })
    }

    fn evict_voice(&self) -> GateFuture<'_, crate::Result<bool>> {
        Box::pin(async move { Ok(false) })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_arbiter_acquire_and_release_serialised_max_in_critical_1(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for _round in 0..3 {
        let in_c = Arc::new(AtomicUsize::new(0));
        let max_c = Arc::new(AtomicUsize::new(0));
        let sessions = Arc::new(StdMutex::new(vec![
            ChatSessionInfo::embedding("emb-keep", 2_000_000_000),
            ChatSessionInfo::chat("chat-1", Some(5_000_000_000)),
            ChatSessionInfo::chat("chat-2", Some(5_000_000_000)),
            ChatSessionInfo::chat("chat-3", Some(5_000_000_000)),
        ]));
        let log = Arc::new(StdMutex::new(Vec::new()));
        let gate: Arc<dyn ChatMemoryGate> = Arc::new(RecordingGate {
            sessions: Arc::clone(&sessions),
            in_critical: Arc::clone(&in_c),
            max_in_critical: Arc::clone(&max_c),
            evict_log: Arc::clone(&log),
        });
        let unloader_calls = Arc::new(AtomicUsize::new(0));
        let uc = Arc::clone(&unloader_calls);
        let unloader: Arc<dyn Fn() -> GateFuture<'static, crate::Result<bool>> + Send + Sync> =
            Arc::new(move || {
                let u = Arc::clone(&uc);
                Box::pin(async move {
                    u.fetch_add(1, Ordering::SeqCst);
                    Ok(true)
                })
            });
        let policy = MemoryPolicy {
            coexist_budget_bytes: 20_000_000_000,
            ..MemoryPolicy::default()
        };
        let arbiter = Arc::new(MediaArbiter::new(gate, policy, unloader));

        let mut handles = Vec::new();
        for i in 0..20 {
            let a = Arc::clone(&arbiter);
            handles.push(tokio::spawn(async move {
                if i % 2 == 0 {
                    a.acquire_gpu(
                        "heavy-model",
                        MediaSessionClass::HeavyDiffusion,
                        12_000_000_000,
                        EvictPolicy::OnlyIfNeeded,
                    )
                    .await
                    .map(|_| ())
                } else {
                    a.release_gpu_for_chat(4_000_000_000).await.map(|_| ())
                }
            }));
        }
        for h in handles {
            assert!(h.await.is_ok(), "spawned arbitration task panicked");
        }
        assert_eq!(in_c.load(Ordering::SeqCst), 0);
        assert_eq!(
            max_c.load(Ordering::SeqCst),
            1,
            "critical section must never exceed concurrency 1"
        );
        let remaining = sessions.lock().map(|g| g.clone()).unwrap_or_default();
        assert!(
            remaining.iter().any(|s| s.id == "emb-keep"),
            "embedding session must never be evicted"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reverse_chat_load_unloads_media_only_if_over_budget_and_only_once(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let sessions = Arc::new(StdMutex::new(Vec::<ChatSessionInfo>::new()));
    let in_c = Arc::new(AtomicUsize::new(0));
    let max_c = Arc::new(AtomicUsize::new(0));
    let log = Arc::new(StdMutex::new(Vec::new()));
    let gate: Arc<dyn ChatMemoryGate> = Arc::new(RecordingGate {
        sessions,
        in_critical: in_c,
        max_in_critical: max_c,
        evict_log: log,
    });
    let unloader_calls = Arc::new(AtomicUsize::new(0));
    let uc = Arc::clone(&unloader_calls);
    let unloader: Arc<dyn Fn() -> GateFuture<'static, crate::Result<bool>> + Send + Sync> =
        Arc::new(move || {
            let u = Arc::clone(&uc);
            Box::pin(async move {
                u.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            })
        });
    let policy = MemoryPolicy {
        coexist_budget_bytes: 20_000_000_000,
        ..MemoryPolicy::default()
    };
    let arbiter = MediaArbiter::new(gate, policy, unloader);

    arbiter
        .note_media_loaded(ResidentMedia {
            model_id: "heavy".into(),
            bytes: 8_000_000_000,
            class: MediaSessionClass::HeavyDiffusion,
        })
        .await?;
    assert!(!arbiter.release_gpu_for_chat(6_000_000_000).await?);
    assert_eq!(unloader_calls.load(Ordering::SeqCst), 0);

    assert!(arbiter.release_gpu_for_chat(15_000_000_000).await?);
    assert_eq!(unloader_calls.load(Ordering::SeqCst), 1);

    assert!(!arbiter.release_gpu_for_chat(15_000_000_000).await?);
    assert_eq!(unloader_calls.load(Ordering::SeqCst), 1);
    Ok(())
}
