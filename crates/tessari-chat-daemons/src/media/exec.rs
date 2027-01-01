//! Blocking job execution handoff and terminal snapshot mapping for `WorkerCore`.

use tessari_chat_engine::session::{JobSnapshot, JobStatus, MediaJob};
use tessari_chat_engine::CancelToken;
use tokio::sync::watch;
use tokio::time::Instant;

use super::actor::WorkerCore;
use super::runner::{run_job_blocking, BlockingJoinOutput};
use super::worker::MediaChannelEnds;

impl WorkerCore {
    pub(super) async fn execute_job(
        &mut self,
        job: MediaJob,
        ends: &mut MediaChannelEnds,
        shutdown: &mut watch::Receiver<bool>,
    ) {
        let job_key = job.job_id.as_str().to_string();
        if self.was_cancelled(&job.job_id, &ends.cancel_requests) {
            self.store_job(self.make_cancelled_snapshot(&job_key, job.runs), true);
            self.emit_terminal(&job_key, JobStatus::Cancelled);
            return;
        }
        let backend_opt = self.worker.store.lock().await.backend.take();
        let Some(backend) = backend_opt else {
            self.store_job(
                JobSnapshot {
                    job_id: job_key.clone(),
                    status: JobStatus::Failed,
                    completed_items: 0,
                    total_items: job.runs,
                    error_summary: Some("no resident model loaded".into()),
                    report_error_banner: true,
                    partial_errors: Vec::new(),
                },
                true,
            );
            self.emit_terminal(&job_key, JobStatus::Failed);
            return;
        };
        let jr = match job.to_job_request() {
            Ok(r) => r,
            Err(e) => {
                self.worker.store.lock().await.backend = Some(backend);
                self.store_job(
                    JobSnapshot {
                        job_id: job_key.clone(),
                        status: JobStatus::Failed,
                        completed_items: 0,
                        total_items: job.runs,
                        error_summary: Some(e.to_string()),
                        report_error_banner: true,
                        partial_errors: Vec::new(),
                    },
                    true,
                );
                self.emit_terminal(&job_key, JobStatus::Failed);
                return;
            }
        };
        self.store_job(
            JobSnapshot {
                job_id: job_key.clone(),
                status: JobStatus::Running {
                    phase: "run".into(),
                    step: 0,
                    total_steps: job.runs,
                },
                completed_items: 0,
                total_items: job.runs,
                error_summary: None,
                report_error_banner: false,
                partial_errors: Vec::new(),
            },
            false,
        );

        let cancel_tok = CancelToken::new();
        if let Ok(mut m) = ends.running_cancels.lock() {
            m.insert(job_key.clone(), cancel_tok.clone());
        }
        self.active_job = Some(job_key.clone());
        self.active_cancel = Some(cancel_tok.clone());

        let runs_total = usize::try_from(job.runs).unwrap_or(usize::MAX).max(1);
        let cancel_for_run = cancel_tok.clone();
        let mut join = tokio::task::spawn_blocking(move || {
            run_job_blocking(backend, jr, runs_total, cancel_for_run)
        });
        let mut ctrl_closed = false;
        let mut drained = false;

        let joined: Option<BlockingJoinOutput> = loop {
            tokio::select! {
                biased;
                _ = shutdown.changed() => {
                    cancel_tok.cancel();
                    drained = true;
                    match tokio::time::timeout(self.worker.policy.shutdown_drain_timeout, &mut join).await {
                        Ok(r) => break Some(r),
                        Err(_) => break None,
                    }
                }
                res = &mut join => break Some(res),
                cmd = ends.ctrl_rx.recv(), if !ctrl_closed => {
                    match cmd {
                        None => ctrl_closed = true,
                        Some(c) => {
                            let queued = u32::try_from(ends.job_rx.len()).unwrap_or(u32::MAX);
                            self.handle_ctrl_for_exec(c, ends, queued).await;
                        }
                    }
                }
            }
        };

        if let Ok(mut m) = ends.running_cancels.lock() {
            m.remove(&job_key);
        }
        self.active_job = None;
        self.active_cancel = None;
        self.last_activity = Instant::now();

        let snap = match joined {
            Some(Ok((backend_back, res))) => {
                if res.drop_session {
                    self.worker.store.lock().await.meta = None;
                    let _ = self.worker.arbiter.note_media_unloaded().await;
                } else {
                    let mut g = self.worker.store.lock().await;
                    g.backend = Some(backend_back);
                    if let Some(m) = g.meta.as_mut() {
                        m.last_used = Instant::now();
                    }
                }
                JobSnapshot {
                    job_id: job_key.clone(),
                    status: res.status,
                    completed_items: res.completed_items,
                    total_items: job.runs,
                    error_summary: res.error_summary,
                    report_error_banner: res.report_banner,
                    partial_errors: res.partial_errors,
                }
            }
            other => {
                self.worker.store.lock().await.meta = None;
                let _ = self.worker.arbiter.note_media_unloaded().await;
                let detail = if drained {
                    "job drain timed out on shutdown".to_string()
                } else {
                    match &other {
                        Some(Err(je)) => format!("job worker join error: {je}"),
                        _ => "job worker dropped without result".to_string(),
                    }
                };
                JobSnapshot {
                    job_id: job_key.clone(),
                    status: JobStatus::Failed,
                    completed_items: 0,
                    total_items: job.runs,
                    error_summary: Some(detail),
                    report_error_banner: false,
                    partial_errors: Vec::new(),
                }
            }
        };
        let status = snap.status.clone();
        self.store_job(snap, true);
        self.emit_terminal(&job_key, status);
    }

    pub(super) fn make_cancelled_snapshot(&self, key: &str, runs: u32) -> JobSnapshot {
        JobSnapshot {
            job_id: key.to_string(),
            status: JobStatus::Cancelled,
            completed_items: 0,
            total_items: runs,
            error_summary: None,
            report_error_banner: false,
            partial_errors: Vec::new(),
        }
    }

    pub(super) fn emit_terminal(&self, key: &str, status: JobStatus) {
        let _ = self.etx.send(super::commands::MediaEvent {
            job_id: key.to_string(),
            status,
        });
    }
}
