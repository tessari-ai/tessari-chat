//! Worker core state, command handling, idle TTL loop and model load/unload.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex as StdMutex};

use tokio::sync::{broadcast, watch};
use tokio::time::Instant;

use tessari_chat_engine::job::JobId;
use tessari_chat_engine::session::JobSnapshot;
use tessari_chat_engine::CancelToken;

use crate::{Error, Result};

use super::arbiter::{MediaSessionClass, ResidentMedia};
use super::commands::{ControlCommand, LoadRequestSpec, MediaEvent};
use super::memory_policy::IdleTtl;
use super::state::{push_log, HostSnapshot, StoredSession};
use super::worker::{MediaChannelEnds, MediaWorker};

pub(super) struct WorkerCore {
    pub(super) worker: MediaWorker,
    pub(super) jobs: HashMap<String, JobSnapshot>,
    pub(super) job_order: Vec<String>,
    pub(super) keep_loaded: bool,
    pub(super) last_activity: Instant,
    pub(super) last_unload_reason: Option<String>,
    pub(super) completed_jobs_total: u64,
    pub(super) active_job: Option<String>,
    pub(super) active_cancel: Option<CancelToken>,
    pub(super) run_log: Arc<StdMutex<Vec<String>>>,
    pub(super) stx: watch::Sender<HostSnapshot>,
    pub(super) etx: broadcast::Sender<MediaEvent>,
}

impl WorkerCore {
    pub(super) fn new(
        worker: MediaWorker,
        run_log: Arc<StdMutex<Vec<String>>>,
        etx: broadcast::Sender<MediaEvent>,
        stx: watch::Sender<HostSnapshot>,
    ) -> Self {
        Self {
            stx,
            etx,
            keep_loaded: worker.policy.keep_loaded,
            worker,
            jobs: HashMap::new(),
            job_order: Vec::new(),
            last_activity: Instant::now(),
            last_unload_reason: None,
            completed_jobs_total: 0,
            active_job: None,
            active_cancel: None,
            run_log,
        }
    }

    pub(super) async fn snapshot(&self, queued_jobs: u32) -> HostSnapshot {
        let mut labels = Vec::new();
        if let Some(l) = self.worker.store.lock().await.label() {
            labels.push(l);
        }
        HostSnapshot {
            keep_loaded: self.keep_loaded,
            resident_models: labels,
            active_job: self.active_job.clone(),
            queued_jobs,
            last_unload_reason: self.last_unload_reason.clone(),
            offload_note: "unified memory: CPU/group placement frees 0 bytes of unified RAM"
                .to_string(),
            completed_jobs_total: self.completed_jobs_total,
        }
    }

    pub(super) fn publish(&self, snap: HostSnapshot) {
        let _ = self.stx.send(snap);
    }

    pub(super) fn store_job(&mut self, snap: JobSnapshot, terminal: bool) {
        if terminal {
            if !self.job_order.contains(&snap.job_id) {
                self.job_order.push(snap.job_id.clone());
            }
            self.completed_jobs_total = self.completed_jobs_total.saturating_add(1);
        }
        self.jobs.insert(snap.job_id.clone(), snap);
    }

    fn mark_cancel(&mut self, job_id: &JobId, shared: &Arc<StdMutex<HashSet<String>>>) {
        if let Ok(mut set) = shared.lock() {
            set.insert(job_id.as_str().to_string());
        }
        if self.active_job.as_deref() == Some(job_id.as_str()) {
            if let Some(tok) = &self.active_cancel {
                tok.cancel();
            }
        }
    }

    pub(super) fn was_cancelled(
        &self,
        job_id: &JobId,
        shared: &Arc<StdMutex<HashSet<String>>>,
    ) -> bool {
        shared
            .lock()
            .map(|set| set.contains(job_id.as_str()))
            .unwrap_or(false)
    }

    async fn handle_ctrl(
        &mut self,
        cmd: ControlCommand,
        ends: &mut MediaChannelEnds,
        queued: u32,
        busy: bool,
    ) {
        match cmd {
            ControlCommand::CancelJob { job_id } => {
                self.mark_cancel(&job_id, &ends.cancel_requests)
            }
            ControlCommand::SetKeepLoaded { keep, reply } => {
                self.keep_loaded = keep;
                self.last_activity = Instant::now();
                let snap = self.snapshot(queued).await;
                self.publish(snap);
                let _ = reply.send(Ok(()));
            }
            ControlCommand::LoadModel { spec, reply } => {
                if busy {
                    let _ = reply.send(Err(Error::conflict("worker busy running job")));
                } else {
                    let r = self.load_model(&spec).await;
                    self.last_activity = Instant::now();
                    let snap = self.snapshot(queued).await;
                    self.publish(snap);
                    let _ = reply.send(r);
                }
            }
            ControlCommand::UnloadNow { reply } => {
                if busy {
                    let _ = reply.send(Ok(false));
                } else {
                    let r = self.unload_now("explicit unload").await;
                    let snap = self.snapshot(queued).await;
                    self.publish(snap);
                    let _ = reply.send(r);
                }
            }
            ControlCommand::GetSnapshot { reply } => {
                let _ = reply.send(self.snapshot(queued).await);
            }
            ControlCommand::GetJob { job_id, reply } => {
                let _ = reply.send(self.jobs.get(job_id.as_str()).cloned());
            }
            ControlCommand::ListRecentJobs { limit, reply } => {
                let v: Vec<JobSnapshot> = self
                    .job_order
                    .iter()
                    .rev()
                    .take(limit)
                    .filter_map(|id| self.jobs.get(id).cloned())
                    .collect();
                let _ = reply.send(v);
            }
        }
    }

    pub(super) async fn handle_ctrl_for_exec(
        &mut self,
        cmd: ControlCommand,
        ends: &mut MediaChannelEnds,
        queued: u32,
    ) {
        self.handle_ctrl(cmd, ends, queued, true).await;
    }

    async fn load_model(&mut self, spec: &LoadRequestSpec) -> Result<String> {
        let class = if spec.estimated_bytes <= 4_000_000_000 {
            MediaSessionClass::SmallAudio
        } else {
            MediaSessionClass::HeavyDiffusion
        };
        let fit_out = self
            .worker
            .arbiter
            .acquire_gpu(
                &spec.model_id,
                class,
                spec.estimated_bytes,
                self.worker.policy.evict_policy,
            )
            .await?;
        if !fit_out.allowed {
            return Err(Error::conflict("model does not fit coexist budget"));
        }
        let loaded = (self.worker.loader)(spec.clone()).await?;
        let bytes = loaded.estimated_resident_bytes();
        {
            let mut g = self.worker.store.lock().await;
            g.backend = Some(loaded);
            g.meta = Some(StoredSession {
                label: spec.label.clone(),
                bytes,
                last_used: Instant::now(),
            });
        }
        let _ = self
            .worker
            .arbiter
            .note_media_loaded(ResidentMedia {
                model_id: spec.model_id.clone(),
                bytes,
                class,
            })
            .await;
        self.last_unload_reason = None;
        push_log(&self.run_log, format!("loaded:{}", spec.label));
        Ok(spec.label.clone())
    }

    async fn unload_now(&mut self, reason: &str) -> Result<bool> {
        let had = {
            let mut g = self.worker.store.lock().await;
            let had = g.backend.take().is_some();
            if had {
                g.meta = None;
            }
            had
        };
        if had {
            let _ = self.worker.arbiter.note_media_unloaded().await;
            self.last_unload_reason = Some(reason.to_string());
            push_log(&self.run_log, format!("unloaded:{reason}"));
        }
        Ok(had)
    }

    pub(super) async fn run_loop(
        mut self,
        mut ends: MediaChannelEnds,
        mut shutdown: watch::Receiver<bool>,
    ) {
        loop {
            let queued = u32::try_from(ends.job_rx.len()).unwrap_or(u32::MAX);
            let has_backend = self.worker.store.lock().await.backend.is_some();
            let ttl_armed = match self.worker.policy.idle_ttl {
                IdleTtl::After(_) => !self.keep_loaded && has_backend,
                IdleTtl::Never => false,
            };
            let deadline = match self.worker.policy.idle_ttl {
                IdleTtl::After(d) if ttl_armed => self.last_activity.checked_add(d),
                _ => None,
            };
            tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                cmd = ends.ctrl_rx.recv() => {
                    let Some(c) = cmd else { break; };
                    self.handle_ctrl(c, &mut ends, queued, false).await;
                }
                job = ends.job_rx.recv() => {
                    let Some(j) = job else { break; };
                    self.execute_job(j, &mut ends, &mut shutdown).await;
                    let snap_h = self.snapshot(queued).await;
                    self.publish(snap_h);
                }
                _ = async {
                    match deadline {
                        Some(dl) => tokio::time::sleep_until(dl).await,
                        None => std::future::pending::<()>().await,
                    }
                }, if deadline.is_some() => {
                    let _ = self.unload_now("idle TTL expired").await;
                    let snap_h = self.snapshot(queued).await;
                    self.publish(snap_h);
                }
            }
        }
        if let Ok(mut m) = ends.running_cancels.lock() {
            m.clear();
        }
    }
}
