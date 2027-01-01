//! Bounded mpsc saturation, queued/running cancel, model switch and outcome mapping tests.

use std::sync::{mpsc as std_mpsc, Arc, Mutex as StdMutex};
use std::time::Duration;

use tessari_chat_engine::contract::{ItemFailure, RunOutcome};
use tessari_chat_engine::session::JobStatus;

use super::testkit::{load_spec, make_job, never_ttl_policy, spawn_test_host, wait_terminal};

async fn recv_sig(
    rx: &mut tokio::sync::mpsc::Receiver<u32>,
) -> std::result::Result<u32, Box<dyn std::error::Error>> {
    let got = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .map_err(|_| "timed out waiting runner signal")?;
    got.ok_or_else(|| "runner signal channel closed".into())
}

#[tokio::test]
async fn bounded_queue_saturation_loss_accounting_no_dropped_accepted(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (started_tx, mut started_rx) = tokio::sync::mpsc::channel::<u32>(8);
    let (release_tx, release_rx) = std_mpsc::sync_channel::<()>(4);
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let behavior = Arc::new(
        move |req: &tessari_chat_engine::contract::JobRequest,
              _cancel: &tessari_chat_engine::CancelToken| {
            if req.job_id.as_str() == "job-q-0" {
                let _ = started_tx.try_send(1);
                if let Ok(rx) = release_rx.lock() {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
            Ok(RunOutcome::Completed {
                artifacts: Vec::new(),
            })
        },
    );
    let mut policy = never_ttl_policy();
    policy.queue_capacity = 2;
    let host = spawn_test_host(2, policy, behavior, Vec::new())?;
    host.handle.load(load_spec("m1", 1_000_000)?).await?;
    let _ = host.handle.submit(make_job("job-q-0", 1)?)?;
    assert_eq!(
        recv_sig(&mut started_rx).await?,
        1,
        "first job must start running before saturation burst"
    );

    let mut submitted = 0_usize;
    let mut accepted = 0_usize;
    let mut refused = 0_usize;
    for i in 1..=12 {
        submitted += 1;
        match host.handle.submit(make_job(&format!("job-q-{i}"), 1)?) {
            Ok(_) => accepted += 1,
            Err(e) => {
                assert_eq!(
                    e.code(),
                    "queue_full",
                    "only QueueFull expected on saturation, got {e}"
                );
                refused += 1;
            }
        }
    }
    assert_eq!(submitted, 12);
    assert_eq!(accepted + refused, submitted);
    assert!(
        accepted <= 2,
        "queue capacity 2 accepted {accepted} jobs while busy"
    );
    assert!(refused >= 10);

    let _ = release_tx.send(());
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}

#[tokio::test]
async fn queued_job_cancelled_before_start_never_invokes_runner(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (started_tx, mut started_rx) = tokio::sync::mpsc::channel::<u32>(8);
    let (release_tx, release_rx) = std_mpsc::sync_channel::<()>(4);
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let calls = Arc::new(StdMutex::new(Vec::<String>::new()));
    let calls_c = Arc::clone(&calls);
    let release_rx_c = Arc::clone(&release_rx);
    let behavior = Arc::new(
        move |req: &tessari_chat_engine::contract::JobRequest,
              _cancel: &tessari_chat_engine::CancelToken| {
            let id = req.job_id.as_str().to_string();
            if let Ok(mut l) = calls_c.lock() {
                l.push(id.clone());
            }
            if id == "job-run-a" {
                let _ = started_tx.try_send(1);
                if let Ok(rx) = release_rx_c.lock() {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
            Ok(RunOutcome::Completed {
                artifacts: Vec::new(),
            })
        },
    );
    let host = spawn_test_host(8, never_ttl_policy(), behavior, Vec::new())?;
    host.handle.load(load_spec("m1", 1_000_000)?).await?;
    let jb = make_job("job-run-b", 1)?;
    let jb_id = jb.job_id.clone();
    let _ = host.handle.submit(make_job("job-run-a", 1)?)?;
    assert_eq!(recv_sig(&mut started_rx).await?, 1, "job A must be running");
    let _ = host.handle.submit(jb)?;
    host.handle.cancel(&jb_id).await?;
    let _ = host.handle.snapshot().await?;
    assert!(release_tx.send(()).is_ok());

    let jb_snap = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Some(s) = host.handle.get_job(&jb_id).await? {
                if matches!(s.status, JobStatus::Cancelled) {
                    return Ok::<
                        Option<tessari_chat_engine::session::JobSnapshot>,
                        Box<dyn std::error::Error>,
                    >(Some(s));
                }
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    assert_eq!(jb_snap.map(|s| s.status), Some(JobStatus::Cancelled));
    let logged = calls.lock().map(|g| g.clone()).unwrap_or_default();
    assert!(
        !logged.iter().any(|c| c == "job-run-b"),
        "cancelled queued job must never invoke runner: {logged:?}"
    );
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}

#[tokio::test]
async fn running_series_cancel_preserves_completed_items_and_suppresses_error_banner(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (started_tx, mut started_rx) = tokio::sync::mpsc::channel::<u32>(8);
    let (release_tx, release_rx) = std_mpsc::sync_channel::<()>(4);
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let count = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let count_c = Arc::clone(&count);
    let behavior = Arc::new(
        move |_req: &tessari_chat_engine::contract::JobRequest,
              cancel: &tessari_chat_engine::CancelToken| {
            let n = count_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                return Ok(RunOutcome::Completed {
                    artifacts: Vec::new(),
                });
            }
            if n == 1 {
                let _ = started_tx.try_send(n);
                if let Ok(rx) = release_rx.lock() {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
            if cancel.is_cancelled() {
                return Ok(RunOutcome::Cancelled {
                    completed: Vec::new(),
                });
            }
            Ok(RunOutcome::Completed {
                artifacts: Vec::new(),
            })
        },
    );
    let host = spawn_test_host(8, never_ttl_policy(), behavior, Vec::new())?;
    host.handle.load(load_spec("m1", 1_000_000)?).await?;
    let jid = host.handle.submit(make_job("job-series-cancel", 5)?)?;
    let sig = recv_sig(&mut started_rx).await?;
    assert_eq!(sig, 1, "second run must be running before cancel");
    host.handle.cancel(&jid).await?;
    assert!(release_tx.send(()).is_ok());
    let snap = wait_terminal(&host.handle, &jid)
        .await?
        .ok_or("terminal snapshot missing")?;
    assert_eq!(snap.status, JobStatus::Cancelled);
    assert!(
        !snap.report_error_banner,
        "user cancel must not raise error banner: {snap:?}"
    );
    assert!(
        snap.completed_items >= 1,
        "completed items before cancel must be preserved: {snap:?}"
    );
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}

#[tokio::test]
async fn failed_series_with_zero_outputs_maps_to_failed_and_recovers_via_list(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let behavior = Arc::new(
        move |req: &tessari_chat_engine::contract::JobRequest,
              _cancel: &tessari_chat_engine::CancelToken| {
            if req.job_id.as_str().ends_with("fail") {
                Ok(RunOutcome::Partial {
                    artifacts: Vec::new(),
                    failures: vec![ItemFailure {
                        item_index: 0,
                        code: "bad_frame".into(),
                        message: "frame decode failed".into(),
                    }],
                })
            } else {
                Ok(RunOutcome::Completed {
                    artifacts: Vec::new(),
                })
            }
        },
    );
    let host = spawn_test_host(8, never_ttl_policy(), behavior, Vec::new())?;
    host.handle.load(load_spec("m1", 1_000_000)?).await?;
    let id_ok = host.handle.submit(make_job("job-complete-ok", 1)?)?;
    let id_bad = host.handle.submit(make_job("job-partial-fail", 1)?)?;
    let s_ok = wait_terminal(&host.handle, &id_ok)
        .await?
        .ok_or("s_ok missing")?;
    let s_bad = wait_terminal(&host.handle, &id_bad)
        .await?
        .ok_or("s_bad missing")?;
    assert_eq!(s_ok.status, JobStatus::Succeeded);
    assert_eq!(s_bad.status, JobStatus::Failed);
    assert!(s_bad.report_error_banner);
    assert!(s_bad.error_summary.is_some());
    assert_eq!(host.handle.list_recent_jobs(10).await?.len(), 2);
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}

#[tokio::test]
async fn model_switching_load_replaces_prior_session(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let behavior = Arc::new(
        |_req: &tessari_chat_engine::contract::JobRequest,
         _c: &tessari_chat_engine::CancelToken| {
            Ok(RunOutcome::Completed {
                artifacts: Vec::new(),
            })
        },
    );
    let host = spawn_test_host(8, never_ttl_policy(), behavior, Vec::new())?;
    host.handle.load(load_spec("model-a", 1_000_000)?).await?;
    host.handle.load(load_spec("model-b", 2_000_000)?).await?;
    let snap = host.handle.snapshot().await?;
    assert_eq!(
        snap.resident_models,
        vec!["model-b".to_string()],
        "switching models must leave only latest loaded: {snap:?}"
    );
    assert!(host.handle.unload().await?);
    assert!(host.handle.snapshot().await?.resident_models.is_empty());
    let _ = host.shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), host.worker_handle).await;
    Ok(())
}
