//! Media worker entry types, bounded channel bundle and cloneable client handle.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex as StdMutex};

use tessari_chat_engine::backend::MediaBackend;
use tessari_chat_engine::job::JobId;
use tessari_chat_engine::session::{JobSnapshot, MediaJob};
use tessari_chat_engine::CancelToken;
use tokio::sync::{broadcast, mpsc, watch, Mutex};

use crate::{Error, Result};

use super::actor::WorkerCore;

use super::arbiter::MediaArbiter;
use super::commands::{ControlCommand, LoadRequestSpec, MediaEvent};
use super::memory_policy::MemoryPolicy;
use super::state::{HostSnapshot, SessionStore};

pub type BackendLoader = Arc<
    dyn Fn(
            LoadRequestSpec,
        ) -> super::gate::GateFuture<'static, Result<Box<dyn MediaBackend + Send>>>
        + Send
        + Sync,
>;

pub struct MediaWorker {
    pub store: Arc<Mutex<SessionStore>>,
    pub arbiter: Arc<MediaArbiter>,
    pub policy: MemoryPolicy,
    pub loader: BackendLoader,
}

pub struct MediaChannels {
    pub job_tx: mpsc::Sender<MediaJob>,
    pub ctrl_tx: mpsc::Sender<ControlCommand>,
    pub queue_capacity: usize,
    pub etx: broadcast::Sender<MediaEvent>,
    pub stx: watch::Sender<HostSnapshot>,
    pub srx: watch::Receiver<HostSnapshot>,
    pub running_cancels: Arc<StdMutex<HashMap<String, CancelToken>>>,
    pub cancel_requests: Arc<StdMutex<HashSet<String>>>,
}

pub struct MediaChannelEnds {
    pub job_rx: mpsc::Receiver<MediaJob>,
    pub ctrl_rx: mpsc::Receiver<ControlCommand>,
    pub etx: broadcast::Sender<MediaEvent>,
    pub stx: watch::Sender<HostSnapshot>,
    pub running_cancels: Arc<StdMutex<HashMap<String, CancelToken>>>,
    pub cancel_requests: Arc<StdMutex<HashSet<String>>>,
}

impl MediaChannels {
    pub fn bundle(job_capacity: usize) -> (Self, MediaChannelEnds) {
        let (job_tx, job_rx) = mpsc::channel(job_capacity);
        let (ctrl_tx, ctrl_rx) = mpsc::channel(64);
        let (etx, _erx) = broadcast::channel(64);
        let (stx, srx) = watch::channel(HostSnapshot::default());
        let running_cancels = Arc::new(StdMutex::new(HashMap::new()));
        let cancel_requests = Arc::new(StdMutex::new(HashSet::new()));
        let ch = Self {
            job_tx,
            ctrl_tx,
            queue_capacity: job_capacity,
            etx: etx.clone(),
            stx: stx.clone(),
            srx,
            running_cancels: Arc::clone(&running_cancels),
            cancel_requests: Arc::clone(&cancel_requests),
        };
        let ends = MediaChannelEnds {
            job_rx,
            ctrl_rx,
            etx,
            stx,
            running_cancels,
            cancel_requests,
        };
        (ch, ends)
    }
}

impl MediaWorker {
    pub fn spawn(
        self,
        ends: MediaChannelEnds,
        shutdown: watch::Receiver<bool>,
        run_log: Arc<StdMutex<Vec<String>>>,
    ) -> tokio::task::JoinHandle<()> {
        let core = WorkerCore::new(self, run_log, ends.etx.clone(), ends.stx.clone());
        tokio::spawn(core.run_loop(ends, shutdown))
    }
}

#[derive(Clone)]
pub struct MediaHostHandle {
    job_tx: mpsc::Sender<MediaJob>,
    ctrl_tx: mpsc::Sender<ControlCommand>,
    queue_capacity: usize,
    events: broadcast::Sender<MediaEvent>,
    snapshots: watch::Receiver<HostSnapshot>,
    running_cancels: Arc<StdMutex<HashMap<String, CancelToken>>>,
    cancel_requests: Arc<StdMutex<HashSet<String>>>,
}

impl MediaHostHandle {
    pub fn from_channels(ch: &MediaChannels) -> Self {
        Self {
            job_tx: ch.job_tx.clone(),
            ctrl_tx: ch.ctrl_tx.clone(),
            queue_capacity: ch.queue_capacity,
            events: ch.etx.clone(),
            snapshots: ch.srx.clone(),
            running_cancels: Arc::clone(&ch.running_cancels),
            cancel_requests: Arc::clone(&ch.cancel_requests),
        }
    }

    pub fn submit(&self, job: MediaJob) -> Result<JobId> {
        let id = job.job_id.clone();
        self.job_tx.try_send(job).map_err(|e| match e {
            mpsc::error::TrySendError::Full(_) => Error::QueueFull {
                capacity: self.queue_capacity,
            },
            mpsc::error::TrySendError::Closed(_) => Error::backend("media job queue closed"),
        })?;
        Ok(id)
    }

    pub async fn cancel(&self, job_id: &JobId) -> Result<()> {
        if let Ok(mut set) = self.cancel_requests.lock() {
            set.insert(job_id.as_str().to_string());
        }
        if let Ok(map) = self.running_cancels.lock() {
            if let Some(tok) = map.get(job_id.as_str()) {
                tok.cancel();
            }
        }
        self.ctrl_tx
            .send(ControlCommand::CancelJob {
                job_id: job_id.clone(),
            })
            .await
            .map_err(|_| Error::backend("worker control closed"))
    }

    pub async fn set_keep_loaded(&self, keep: bool) -> Result<()> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.ctrl_tx
            .send(ControlCommand::SetKeepLoaded { keep, reply })
            .await
            .map_err(|_| Error::backend("worker control closed"))?;
        rx.await
            .map_err(|_| Error::backend("worker dropped set_keep_loaded reply"))?
    }

    pub async fn load(&self, spec: LoadRequestSpec) -> Result<String> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.ctrl_tx
            .send(ControlCommand::LoadModel { spec, reply })
            .await
            .map_err(|_| Error::backend("worker control closed"))?;
        rx.await
            .map_err(|_| Error::backend("worker dropped load reply"))?
    }

    pub async fn unload(&self) -> Result<bool> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.ctrl_tx
            .send(ControlCommand::UnloadNow { reply })
            .await
            .map_err(|_| Error::backend("worker control closed"))?;
        rx.await
            .map_err(|_| Error::backend("worker dropped unload reply"))?
    }

    pub fn snapshot_watch(&self) -> watch::Receiver<HostSnapshot> {
        self.snapshots.clone()
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<MediaEvent> {
        self.events.subscribe()
    }

    pub async fn snapshot(&self) -> Result<HostSnapshot> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.ctrl_tx
            .send(ControlCommand::GetSnapshot { reply })
            .await
            .map_err(|_| Error::backend("worker control closed"))?;
        rx.await
            .map_err(|_| Error::backend("worker dropped snapshot reply"))
    }

    pub async fn get_job(&self, job_id: &JobId) -> Result<Option<JobSnapshot>> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.ctrl_tx
            .send(ControlCommand::GetJob {
                job_id: job_id.clone(),
                reply,
            })
            .await
            .map_err(|_| Error::backend("worker control closed"))?;
        rx.await
            .map_err(|_| Error::backend("worker dropped get_job reply"))
    }

    pub async fn list_recent_jobs(&self, limit: usize) -> Result<Vec<JobSnapshot>> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.ctrl_tx
            .send(ControlCommand::ListRecentJobs { limit, reply })
            .await
            .map_err(|_| Error::backend("worker control closed"))?;
        rx.await
            .map_err(|_| Error::backend("worker dropped list reply"))
    }
}

/// Spawns a standalone media host worker on the current Tokio runtime with bounded channels.
pub fn spawn_media_host(
    loader: BackendLoader,
    policy: MemoryPolicy,
    capacity: usize,
    gate: Arc<dyn super::gate::ChatMemoryGate>,
) -> (
    MediaHostHandle,
    watch::Sender<bool>,
    tokio::task::JoinHandle<()>,
) {
    let store = Arc::new(Mutex::new(SessionStore::new()));
    let unloader_log = Arc::new(StdMutex::new(Vec::<String>::new()));
    let unloader = super::state::make_unloader(Arc::clone(&store), unloader_log, "unloaded");
    let arbiter = Arc::new(MediaArbiter::new(gate, policy, unloader));
    let (ch, ends) = MediaChannels::bundle(capacity.max(1));
    let handle = MediaHostHandle::from_channels(&ch);
    let run_log = Arc::new(StdMutex::new(Vec::<String>::new()));
    let worker = MediaWorker {
        store,
        arbiter,
        policy,
        loader,
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let worker_handle = worker.spawn(ends, shutdown_rx, run_log);
    (handle, shutdown_tx, worker_handle)
}
