//! Tests for the public `spawn_media_host` factory with fake backend and zero wall sleeps.

use std::sync::Arc;
use std::time::Duration;

use tessari_chat_engine::contract::RunOutcome;
use tessari_chat_engine::job::JobId;
use tessari_chat_engine::session::JobStatus;

use super::gate::{CallbackChatMemoryGate, ChatMemoryGate};
use super::memory_policy::MemoryPolicy;
use super::worker::{spawn_media_host, BackendLoader};

#[tokio::test(flavor = "multi_thread")]
async fn spawn_media_host_loads_runs_and_shuts_down_cleanly(
) -> Result<(), Box<dyn std::error::Error>> {
    let loader: BackendLoader = Arc::new(|spec| {
        Box::pin(async move {
            Ok(Box::new(super::testkit::FakeBackend {
                label: spec.label.clone(),
                fid: spec.family_id.clone(),
                behavior: Arc::new(|_req, _cancel| {
                    Ok(RunOutcome::Completed {
                        artifacts: Vec::new(),
                    })
                }),
            })
                as Box<
                    dyn tessari_chat_engine::backend::MediaBackend + Send,
                >)
        })
    });
    let gate: Arc<dyn ChatMemoryGate> = Arc::new(CallbackChatMemoryGate::new(
        || Box::pin(async { Ok(Vec::new()) }),
        |_id| Box::pin(async { Ok(false) }),
        || Box::pin(async { Ok(false) }),
    ));
    let (handle, shutdown_tx, wh) = spawn_media_host(loader, MemoryPolicy::default(), 4, gate);

    let spec = super::testkit::load_spec("factory-model", 1_000_000)?;
    let label = handle.load(spec).await?;
    assert_eq!(label, "factory-model");
    assert_eq!(
        handle.snapshot().await?.resident_models,
        vec!["factory-model"]
    );

    let job = super::testkit::make_job("factory-job-1", 1)?;
    let jid: JobId = handle.submit(job)?;
    let snap_opt = tokio::time::timeout(
        Duration::from_secs(5),
        super::testkit::wait_terminal(&handle, &jid),
    )
    .await
    .map_err(|_| crate::Error::backend("job did not finish within 5s"))??;
    let snap = snap_opt.ok_or_else(|| crate::Error::backend("job snapshot missing"))?;
    assert_eq!(snap.status, JobStatus::Succeeded);
    assert_eq!(snap.completed_items, 1);

    assert!(handle.unload().await?);
    assert!(handle.snapshot().await?.resident_models.is_empty());

    shutdown_tx
        .send(true)
        .map_err(|_| crate::Error::backend("shutdown channel closed"))?;
    tokio::time::timeout(Duration::from_secs(5), wh).await??;
    Ok(())
}
