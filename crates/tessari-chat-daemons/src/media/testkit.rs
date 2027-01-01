//! Shared deterministic fakes and builders for media host unit tests (no wall sleeps).

use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use tokio::sync::{watch, Mutex};

use tessari_chat_engine::backend::MediaBackend;
use tessari_chat_engine::cancel::CancelToken;
use tessari_chat_engine::contract::{FamilyId, JobRequest, Modality, RunOutcome};
use tessari_chat_engine::job::{JobId, SeedSpec};
use tessari_chat_engine::progress::ProgressSink;
use tessari_chat_engine::session::{
    AudioMode, AudioRequest, JobStatus, MediaJob, MediaJobSpec, ModelRef,
};

use super::arbiter::MediaArbiter;
use super::commands::LoadRequestSpec;
use super::gate::{CallbackChatMemoryGate, ChatMemoryGate};
use super::memory_policy::{ChatSessionInfo, IdleTtl, MemoryPolicy};
use super::state::{make_unloader, SessionStore};
use super::worker::{BackendLoader, MediaChannels, MediaHostHandle, MediaWorker};

pub type RunBehavior =
    dyn Fn(&JobRequest, &CancelToken) -> tessari_chat_engine::Result<RunOutcome> + Send + Sync;

pub struct FakeBackend {
    pub label: String,
    pub fid: FamilyId,
    pub behavior: Arc<RunBehavior>,
}

impl MediaBackend for FakeBackend {
    fn descriptor_id(&self) -> &str {
        &self.label
    }
    fn family_id(&self) -> &FamilyId {
        &self.fid
    }
    fn modality(&self) -> Modality {
        Modality::Audio
    }
    fn estimated_resident_bytes(&self) -> u64 {
        1_000_000
    }
    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &CancelToken,
        _progress: &mut dyn ProgressSink,
    ) -> tessari_chat_engine::Result<RunOutcome> {
        (self.behavior)(request, cancel)
    }
}

pub fn make_job(id: &str, runs: u32) -> Result<MediaJob, Box<dyn std::error::Error>> {
    Ok(MediaJob {
        job_id: JobId::parse(id)?,
        target_model: ModelRef {
            family_id: FamilyId::new("fake-family")?,
            model_id: "fake-model".into(),
        },
        task: tessari_chat_engine::contract::TaskKind::SoundEffect,
        spec: MediaJobSpec::Audio(AudioRequest {
            mode: AudioMode::SoundEffect,
            text_or_prompt: "chime".into(),
            language: None,
            voice: None,
            style_instruct: None,
            duration_sec: Some(5.0),
            steps: 8,
            seed: SeedSpec::Fixed(42),
        }),
        files: Vec::new(),
        runs,
    })
}

pub fn load_spec(label: &str, bytes: u64) -> Result<LoadRequestSpec, Box<dyn std::error::Error>> {
    Ok(LoadRequestSpec {
        label: label.to_string(),
        family_id: FamilyId::new("fake-family")?,
        model_id: label.to_string(),
        modality: Modality::Audio,
        estimated_bytes: bytes,
        files: Vec::new(),
    })
}

pub struct SpawnedHost {
    pub handle: MediaHostHandle,
    pub shutdown_tx: watch::Sender<bool>,
    pub worker_handle: tokio::task::JoinHandle<()>,
    pub chat_sessions: Arc<StdMutex<Vec<ChatSessionInfo>>>,
}

pub fn spawn_test_host(
    capacity: usize,
    policy: MemoryPolicy,
    behavior: Arc<RunBehavior>,
    initial_sessions: Vec<ChatSessionInfo>,
) -> Result<SpawnedHost, Box<dyn std::error::Error>> {
    let store = Arc::new(Mutex::new(SessionStore::new()));
    let unloader_log = Arc::new(StdMutex::new(Vec::<String>::new()));
    let unloader = make_unloader(Arc::clone(&store), unloader_log, "unloaded");
    let chat_state_l = Arc::new(StdMutex::new(initial_sessions));
    let chat_state_e = Arc::clone(&chat_state_l);
    let chat_state_out = Arc::clone(&chat_state_l);
    let gate: Arc<dyn ChatMemoryGate> = Arc::new(CallbackChatMemoryGate::new(
        move || {
            let s = Arc::clone(&chat_state_l);
            Box::pin(async move {
                s.lock()
                    .map(|g| g.clone())
                    .map_err(|_| crate::Error::backend("fake lock"))
            })
        },
        move |id: &str| {
            let id = id.to_string();
            let s = Arc::clone(&chat_state_e);
            Box::pin(async move {
                let mut g = s.lock().map_err(|_| crate::Error::backend("fake lock"))?;
                let before = g.len();
                g.retain(|s| s.id != id);
                Ok(g.len() != before)
            })
        },
        || Box::pin(async move { Ok(false) }),
    ));
    let arbiter = Arc::new(MediaArbiter::new(gate, policy, unloader));
    let loader: BackendLoader = Arc::new(move |spec: LoadRequestSpec| {
        let behavior = Arc::clone(&behavior);
        Box::pin(async move {
            Ok(Box::new(FakeBackend {
                label: spec.label.clone(),
                fid: spec.family_id.clone(),
                behavior,
            }) as Box<dyn MediaBackend + Send>)
        })
    });
    let (ch, ends) = MediaChannels::bundle(capacity);
    let handle = MediaHostHandle::from_channels(&ch);
    let run_log = Arc::new(StdMutex::new(Vec::<String>::new()));
    let worker = MediaWorker {
        store: Arc::clone(&store),
        arbiter: Arc::clone(&arbiter),
        policy,
        loader,
    };
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let worker_handle = worker.spawn(ends, shutdown_rx, Arc::clone(&run_log));
    Ok(SpawnedHost {
        handle,
        shutdown_tx,
        worker_handle,
        chat_sessions: chat_state_out,
    })
}

pub async fn wait_terminal(
    handle: &MediaHostHandle,
    job_id: &JobId,
) -> std::result::Result<
    Option<tessari_chat_engine::session::JobSnapshot>,
    Box<dyn std::error::Error>,
> {
    let fut = async {
        loop {
            if let Some(s) = handle.get_job(job_id).await? {
                if matches!(
                    s.status,
                    JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled
                ) {
                    return Ok::<
                        Option<tessari_chat_engine::session::JobSnapshot>,
                        Box<dyn std::error::Error>,
                    >(Some(s));
                }
            }
            tokio::task::yield_now().await;
        }
    };
    tokio::time::timeout(Duration::from_secs(2), fut)
        .await
        .map_err(|_| -> Box<dyn std::error::Error> { "wait_terminal timed out".into() })?
}

pub fn never_ttl_policy() -> MemoryPolicy {
    MemoryPolicy {
        idle_ttl: IdleTtl::Never,
        ..MemoryPolicy::default()
    }
}
