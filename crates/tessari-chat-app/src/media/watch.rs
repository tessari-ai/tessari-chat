//! Ordered host command consumer and per-job status watcher (bounded queues, non-blocking UI).

use std::sync::Arc;
use std::time::{Duration, Instant};

use tessari_chat_daemons::media::{LoadRequestSpec, MediaHostHandle};
use tessari_chat_engine::job::JobId;
use tessari_chat_engine::session::{JobStatus, MediaJob};
use tokio::sync::mpsc;

use tessari_chat_ui::views::media::messages::MediaMsg;
use tessari_chat_ui::views::media::model::JobOutcome;

use super::host::JobMap;
use super::{BridgeEmitter, MediaBridge};

#[derive(Clone, Debug)]
pub(crate) enum HostCmd {
    Load(LoadRequestSpec),
    Unload,
    KeepLoaded(bool),
    Submit { operation_id: u64, job: MediaJob },
    Cancel(String),
}

pub(crate) fn send_host(b: &Arc<MediaBridge>, cmd: HostCmd) {
    if let Err(e) = b.host_tx.try_send(cmd) {
        b.emit.send(MediaMsg::EffectNotice(format!(
            "Media host queue busy: {e}"
        )));
    }
}

pub(crate) async fn run_host_consumer(
    mut rx: mpsc::Receiver<HostCmd>,
    weak: std::sync::Weak<MediaBridge>,
) {
    while let Some(cmd) = rx.recv().await {
        let Some(bridge) = weak.upgrade() else {
            break;
        };
        let handle = match bridge.ensure_host() {
            Ok(h) => h.handle.clone(),
            Err(e) => {
                bridge.emit.send(MediaMsg::EffectNotice(e));
                continue;
            }
        };
        match cmd {
            HostCmd::Load(spec) => {
                let cur = handle
                    .snapshot()
                    .await
                    .map(|s| s.resident_models)
                    .unwrap_or_default();
                bridge.emit.send(MediaMsg::HostSnapshotUpdated {
                    loading: true,
                    resident_models: cur,
                });
                let res = handle.load(spec).await;
                let snap = handle.snapshot().await.ok();
                bridge.emit.send(MediaMsg::HostSnapshotUpdated {
                    loading: false,
                    resident_models: snap
                        .as_ref()
                        .map(|s| s.resident_models.clone())
                        .unwrap_or_default(),
                });
                match res {
                    Ok(label) => bridge.emit.send(MediaMsg::EffectNotice(format!(
                        "Loaded {label} on media host."
                    ))),
                    Err(e) => bridge
                        .emit
                        .send(MediaMsg::EffectNotice(format!("Could not load model: {e}"))),
                }
            }
            HostCmd::Unload => {
                let _ = handle.unload().await;
                if let Ok(snap) = handle.snapshot().await {
                    bridge.emit.send(MediaMsg::HostSnapshotUpdated {
                        loading: false,
                        resident_models: snap.resident_models,
                    });
                }
            }
            HostCmd::KeepLoaded(keep) => {
                if let Err(e) = handle.set_keep_loaded(keep).await {
                    bridge.emit.send(MediaMsg::EffectNotice(format!(
                        "Keep-loaded setting failed: {e}"
                    )));
                }
            }
            HostCmd::Submit { operation_id, job } => {
                let job_key = job.job_id.as_str().to_string();
                let runs = job.runs.max(1);
                if let Ok(mut m) = bridge.job_tracks.lock() {
                    m.insert(
                        job_key.clone(),
                        super::host::JobTrack {
                            op_id: operation_id,
                            done: 0,
                            runs,
                        },
                    );
                }
                match handle.submit(job) {
                    Ok(jid) => {
                        let tracks = Arc::clone(&bridge.job_tracks);
                        let emit = bridge.emit.clone();
                        tokio::spawn(watch_job(handle.clone(), jid, operation_id, tracks, emit));
                    }
                    Err(e) => {
                        if let Ok(mut m) = bridge.job_tracks.lock() {
                            m.remove(&job_key);
                        }
                        bridge.emit.send(MediaMsg::JobFinished {
                            operation_id,
                            outcome: JobOutcome::Failed,
                            error_summary: Some(format!("Job rejected by media host: {e}")),
                            report_error_banner: true,
                            partial_errors: Vec::new(),
                        });
                    }
                }
            }
            HostCmd::Cancel(job_id) => {
                if let Ok(jid) = JobId::parse(&job_id) {
                    if let Err(e) = handle.cancel(&jid).await {
                        bridge
                            .emit
                            .send(MediaMsg::EffectNotice(format!("Could not cancel job: {e}")));
                    }
                }
            }
        }
    }
}

async fn watch_job(
    handle: MediaHostHandle,
    jid: JobId,
    operation_id: u64,
    tracks: JobMap,
    emit: BridgeEmitter,
) {
    let deadline = Instant::now() + Duration::from_secs(4 * 60 * 60);
    let mut last_key: Option<(String, u32, u32, u32)> = None;
    loop {
        if Instant::now() >= deadline {
            emit.send(MediaMsg::EffectNotice(
                "Job status watch timed out".to_string(),
            ));
            break;
        }
        match handle.get_job(&jid).await {
            Ok(Some(s)) => match s.status {
                JobStatus::Running {
                    ref phase,
                    step,
                    total_steps,
                } => {
                    let key = (phase.clone(), step, total_steps, s.completed_items);
                    if last_key.as_ref() != Some(&key) {
                        last_key = Some(key);
                        emit.send(MediaMsg::JobProgress {
                            operation_id,
                            step,
                            total_steps,
                            stage: phase.clone(),
                            completed_items: s.completed_items,
                            total_items: s.total_items,
                        });
                    }
                }
                JobStatus::LoadingModel => {
                    let key = ("Loading model".to_string(), 0, 0, s.completed_items);
                    if last_key.as_ref() != Some(&key) {
                        last_key = Some(key);
                        emit.send(MediaMsg::JobProgress {
                            operation_id,
                            step: 0,
                            total_steps: 0,
                            stage: "Loading model".to_string(),
                            completed_items: s.completed_items,
                            total_items: s.total_items,
                        });
                    }
                }
                JobStatus::Queued => {}
                JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled => {
                    if let Ok(mut m) = tracks.lock() {
                        m.remove(s.job_id.as_str());
                    }
                    let outcome = match s.status {
                        JobStatus::Succeeded => JobOutcome::Succeeded,
                        JobStatus::Failed => JobOutcome::Failed,
                        _ => JobOutcome::Cancelled,
                    };
                    emit.send(MediaMsg::JobFinished {
                        operation_id,
                        outcome,
                        error_summary: s.error_summary,
                        report_error_banner: s.report_error_banner,
                        partial_errors: s.partial_errors,
                    });
                    break;
                }
            },
            Ok(None) => {}
            Err(e) => {
                if let Ok(mut m) = tracks.lock() {
                    m.remove(jid.as_str());
                }
                emit.send(MediaMsg::JobFinished {
                    operation_id,
                    outcome: JobOutcome::Failed,
                    error_summary: Some(format!("Media host query failed: {e}")),
                    report_error_banner: true,
                    partial_errors: Vec::new(),
                });
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}
