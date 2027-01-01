//! Deterministic `start_paused` TTL and keep_loaded tests (advance/yield_now only, zero tokio sleep).

use std::sync::{mpsc as std_mpsc, Arc};
use std::time::Duration;

use tessari_chat_engine::contract::RunOutcome;

use super::memory_policy::{IdleTtl, MemoryPolicy};
use super::testkit::{load_spec, make_job, spawn_test_host};

async fn advance_and_settle(secs: u64) {
    tokio::time::advance(Duration::from_secs(secs)).await;
    for _ in 0..6 {
        tokio::task::yield_now().await;
    }
}

#[tokio::test(start_paused = true)]
async fn idle_ttl_unloads_after_expiry() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let behavior = Arc::new(
        |_req: &tessari_chat_engine::contract::JobRequest,
         _c: &tessari_chat_engine::CancelToken| {
            Ok(RunOutcome::Completed {
                artifacts: Vec::new(),
            })
        },
    );
    let policy = MemoryPolicy {
        idle_ttl: IdleTtl::After(Duration::from_secs(600)),
        ..MemoryPolicy::default()
    };
    let host = spawn_test_host(8, policy, behavior, Vec::new())?;
    host.handle.load(load_spec("ttl-model", 1_000_000)?).await?;
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["ttl-model".to_string()]
    );

    advance_and_settle(601).await;
    let snap = host.handle.snapshot().await?;
    assert!(
        snap.resident_models.is_empty(),
        "idle model must be unloaded after TTL 600s: {snap:?}"
    );
    assert!(snap.last_unload_reason.is_some());
    advance_and_settle(1200).await;
    assert!(host.handle.snapshot().await?.resident_models.is_empty());
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn idle_ttl_keeps_when_keep_loaded_active_job_and_resets_on_new_job(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (started_tx, mut started_rx) = tokio::sync::mpsc::channel::<u32>(4);
    let (release_tx, release_rx) = std_mpsc::sync_channel::<()>(4);
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let behavior = Arc::new(
        move |_req: &tessari_chat_engine::contract::JobRequest,
              _c: &tessari_chat_engine::CancelToken| {
            if started_tx.try_send(1).is_ok() {
                if let Ok(rx) = release_rx.lock() {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
            Ok(RunOutcome::Completed {
                artifacts: Vec::new(),
            })
        },
    );
    let policy = MemoryPolicy {
        idle_ttl: IdleTtl::After(Duration::from_secs(600)),
        ..MemoryPolicy::default()
    };
    let host = spawn_test_host(8, policy, behavior, Vec::new())?;
    host.handle
        .load(load_spec("busy-model", 1_000_000)?)
        .await?;

    host.handle.set_keep_loaded(true).await?;
    advance_and_settle(1200).await;
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["busy-model".to_string()],
        "keep_loaded must block TTL unload"
    );

    host.handle.set_keep_loaded(false).await?;
    let _ = host.handle.submit(make_job("busy-job-1", 1)?)?;
    let sig = tokio::time::timeout(Duration::from_secs(2), started_rx.recv())
        .await
        .map_err(|_| "active job signal timeout")?;
    assert_eq!(sig, Some(1), "active job should start");
    advance_and_settle(1500).await;
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["busy-model".to_string()],
        "TTL must not unload while job active"
    );

    assert!(release_tx.send(()).is_ok());
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    advance_and_settle(550).await;
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["busy-model".to_string()],
        "timer must reset on job completion"
    );
    advance_and_settle(60).await;
    assert!(
        host.handle.snapshot().await?.resident_models.is_empty(),
        "timer must unload after post-completion TTL expires"
    );

    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn idle_ttl_never_variant_never_unloads(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let behavior = Arc::new(
        |_req: &tessari_chat_engine::contract::JobRequest,
         _c: &tessari_chat_engine::CancelToken| {
            Ok(RunOutcome::Completed {
                artifacts: Vec::new(),
            })
        },
    );
    let policy = MemoryPolicy {
        idle_ttl: IdleTtl::Never,
        ..MemoryPolicy::default()
    };
    let host = spawn_test_host(8, policy, behavior, Vec::new())?;
    host.handle.load(load_spec("never-ttl", 1_000_000)?).await?;
    advance_and_settle(100_000).await;
    assert_eq!(
        host.handle.snapshot().await?.resident_models,
        vec!["never-ttl".to_string()]
    );
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}
