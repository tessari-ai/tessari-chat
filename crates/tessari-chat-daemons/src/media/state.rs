//! Host state, session slot and snapshot types.

use std::sync::{Arc, Mutex as StdMutex};

use tessari_chat_engine::backend::MediaBackend;
use tokio::time::Instant;

use super::gate::GateFuture;

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct HostSnapshot {
    pub keep_loaded: bool,
    pub resident_models: Vec<String>,
    pub active_job: Option<String>,
    pub queued_jobs: u32,
    pub last_unload_reason: Option<String>,
    pub offload_note: String,
    pub completed_jobs_total: u64,
}

#[derive(Clone, Debug)]
pub struct StoredSession {
    pub label: String,
    pub bytes: u64,
    pub last_used: Instant,
}

pub struct SessionStore {
    pub backend: Option<Box<dyn MediaBackend + Send>>,
    pub meta: Option<StoredSession>,
}

impl Default for SessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionStore {
    pub fn new() -> Self {
        Self {
            backend: None,
            meta: None,
        }
    }

    pub fn label(&self) -> Option<String> {
        self.meta.as_ref().map(|m| m.label.clone())
    }
}

pub fn make_unloader(
    store: Arc<tokio::sync::Mutex<SessionStore>>,
    reason_log: Arc<StdMutex<Vec<String>>>,
    reason: &str,
) -> Arc<dyn Fn() -> GateFuture<'static, crate::Result<bool>> + Send + Sync> {
    let reason_owned = reason.to_string();
    Arc::new(move || {
        let store = Arc::clone(&store);
        let log = Arc::clone(&reason_log);
        let reason_inner = reason_owned.clone();
        Box::pin(async move {
            let mut g = store.lock().await;
            let had = g.backend.take().is_some();
            if had {
                g.meta = None;
                if let Ok(mut lg) = log.lock() {
                    lg.push(reason_inner);
                }
            }
            Ok(had)
        })
    })
}

pub fn push_log(log: &Arc<StdMutex<Vec<String>>>, line: String) {
    if let Ok(mut g) = log.lock() {
        g.push(line);
    }
}
