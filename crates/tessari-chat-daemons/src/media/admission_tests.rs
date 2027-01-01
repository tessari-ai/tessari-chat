//! LoadModel budget admission, conflict refusal and pre-load chat eviction tests.

use std::time::Duration;

use super::memory_policy::{ChatSessionInfo, EvictPolicy};
use super::testkit::{load_spec, never_ttl_policy, spawn_test_host, RunBehavior};

fn ok_behavior() -> std::sync::Arc<RunBehavior> {
    std::sync::Arc::new(|_, _| {
        Ok(tessari_chat_engine::contract::RunOutcome::Completed {
            artifacts: Vec::new(),
        })
    })
}

async fn finish_host(
    host: super::testkit::SpawnedHost,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}

#[tokio::test]
async fn load_over_coexist_budget_refuses_with_typed_conflict_and_keeps_prior_session(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut policy = never_ttl_policy();
    policy.coexist_budget_bytes = 10_000_000_000;
    let host = spawn_test_host(8, policy, ok_behavior(), Vec::new())?;

    host.handle
        .load(load_spec("prior-model", 2_000_000_000)?)
        .await?;
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["prior-model".to_string()]
    );

    let refused = match host
        .handle
        .load(load_spec("huge-model", 50_000_000_000)?)
        .await
    {
        Ok(lbl) => {
            return Err(format!("expected conflict refusal for huge model, got Ok({lbl})").into())
        }
        Err(e) => e,
    };
    assert!(
        matches!(refused, crate::Error::Conflict { .. }),
        "expected typed Conflict, got {refused:?}"
    );
    assert_eq!(refused.code(), "conflict");
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["prior-model".to_string()],
        "refused load must leave prior session untouched"
    );

    host.handle
        .load(load_spec("heavy-ok", 8_000_000_000)?)
        .await?;
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["heavy-ok".to_string()],
        "next fitting load must succeed cleanly after refusal"
    );
    finish_host(host).await
}

#[tokio::test]
async fn load_evicts_non_embedding_chat_sessions_via_gate_before_loading(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut policy = never_ttl_policy();
    policy.coexist_budget_bytes = 20_000_000_000;
    policy.evict_policy = EvictPolicy::OnlyIfNeeded;
    let initial = vec![
        ChatSessionInfo::chat("chat-a", Some(9_000_000_000)),
        ChatSessionInfo::chat("chat-b", Some(4_000_000_000)),
        ChatSessionInfo::embedding("emb-1", 1_000_000_000),
    ];
    let host = spawn_test_host(8, policy, ok_behavior(), initial)?;

    let label = host
        .handle
        .load(load_spec("media-12gb", 12_000_000_000)?)
        .await?;
    assert_eq!(label, "media-12gb");
    let remaining: Vec<String> = {
        let g = host
            .chat_sessions
            .lock()
            .map_err(|_| "fake chat state lock poisoned")?;
        g.iter().map(|s| s.id.clone()).collect()
    };
    assert_eq!(
        remaining,
        vec!["chat-b".to_string(), "emb-1".to_string()],
        "only largest non-embedding chat needed to fit budget must be evicted"
    );
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["media-12gb".to_string()]
    );
    finish_host(host).await
}

#[tokio::test]
async fn load_never_evict_policy_refuses_over_budget_media_and_keeps_chat(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut policy = never_ttl_policy();
    policy.coexist_budget_bytes = 20_000_000_000;
    policy.evict_policy = EvictPolicy::Never;
    let initial = vec![ChatSessionInfo::chat("chat-keep", Some(9_000_000_000))];
    let host = spawn_test_host(8, policy, ok_behavior(), initial)?;

    let refused = match host
        .handle
        .load(load_spec("media-25gb", 25_000_000_000)?)
        .await
    {
        Ok(lbl) => return Err(format!("expected Never-evict conflict, got Ok({lbl})").into()),
        Err(e) => e,
    };
    assert!(matches!(refused, crate::Error::Conflict { .. }));
    assert_eq!(refused.code(), "conflict");
    let remaining: Vec<String> = {
        let g = host
            .chat_sessions
            .lock()
            .map_err(|_| "fake chat state lock poisoned")?;
        g.iter().map(|s| s.id.clone()).collect()
    };
    assert_eq!(remaining, vec!["chat-keep".to_string()]);
    assert!(host.handle.snapshot().await?.resident_models.is_empty());
    finish_host(host).await
}
