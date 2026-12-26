//! Shared fixture and fake session/factory helpers for LSP pool unit tests.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use super::{
    LspPool, LspPoolConfig, LspSessionApi, LspSessionFactory, PostEditCheckRequest,
    SessionStartSpec,
};
use crate::lsp::diagnostics::{DiagnosticItem, DiagnosticSeverity};
use crate::lsp::{
    BinaryOverrides, CheckStatus, DocumentCheckOutcome, LspError, LspResult, PositionEncoding,
};

static NEXT_DIR: AtomicUsize = AtomicUsize::new(1);

pub(super) struct Fixture {
    pub(super) base: PathBuf,
    exe: PathBuf,
}

impl Fixture {
    pub(super) fn new() -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let base =
            std::env::temp_dir().join(format!("tessari-lsp-pool-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("create fixture base");
        let exe = base.join("fake-lsp-bin");
        std::fs::write(&exe, b"#!/bin/sh\nexit 0\n").expect("write fake bin");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755))
                .expect("chmod fake bin");
        }
        Self { base, exe }
    }

    pub(super) fn mkdirs(&self, rels: &[&str]) {
        for r in rels {
            std::fs::create_dir_all(self.base.join(r)).expect("mkdir rel");
        }
    }

    pub(super) fn write(&self, rel: &str, body: &str) -> PathBuf {
        let p = self.base.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir parent");
        }
        std::fs::write(&p, body).expect("write file");
        p
    }

    pub(super) fn overrides(&self) -> BinaryOverrides {
        let s = self.exe.to_string_lossy().into_owned();
        BinaryOverrides {
            rust: s.clone(),
            typescript: s.clone(),
            python: s,
        }
    }

    pub(super) fn req(
        &self,
        file_rel: &str,
        root_rel: &str,
        trusted_rels: &[&str],
    ) -> PostEditCheckRequest {
        PostEditCheckRequest {
            enabled: true,
            remote: false,
            workspace_root: self.base.join(root_rel),
            file_path: self.base.join(file_rel),
            trusted_roots: trusted_rels.iter().map(|r| self.base.join(r)).collect(),
            overrides: self.overrides(),
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

#[derive(Clone)]
pub(super) enum FakeReply {
    Outcome(DocumentCheckOutcome),
    FailClosed,
}

pub(super) struct FakeSession {
    replies: Mutex<VecDeque<FakeReply>>,
    fallback: FakeReply,
    pub(super) shutdown_calls: AtomicUsize,
    checks: AtomicUsize,
    active_calls: AtomicUsize,
    pub(super) max_concurrent: AtomicUsize,
}

impl FakeSession {
    pub(super) fn new(fallback: FakeReply) -> Self {
        Self {
            replies: Mutex::new(VecDeque::new()),
            fallback,
            shutdown_calls: AtomicUsize::new(0),
            checks: AtomicUsize::new(0),
            active_calls: AtomicUsize::new(0),
            max_concurrent: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl LspSessionApi for FakeSession {
    async fn check_document(
        &self,
        _uri: &str,
        _language_id: &str,
        _text: &str,
        _budget: std::time::Duration,
    ) -> LspResult<DocumentCheckOutcome> {
        let cur = self
            .active_calls
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        self.max_concurrent.fetch_max(cur, Ordering::SeqCst);
        for _ in 0..24 {
            tokio::task::yield_now().await;
        }
        self.active_calls.fetch_sub(1, Ordering::SeqCst);
        self.checks.fetch_add(1, Ordering::SeqCst);
        let reply = {
            let mut q = self.replies.lock().expect("fake replies lock");
            q.pop_front().unwrap_or_else(|| self.fallback.clone())
        };
        match reply {
            FakeReply::Outcome(o) => Ok(o),
            FakeReply::FailClosed => Err(LspError::Closed),
        }
    }

    fn position_encoding(&self) -> PositionEncoding {
        PositionEncoding::Utf16
    }

    async fn shutdown(&self) {
        self.shutdown_calls.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
pub(super) struct FakeFactory {
    sessions: Mutex<Vec<Arc<FakeSession>>>,
    fallback: Mutex<Option<FakeReply>>,
    pub(super) fail_next_start: AtomicUsize,
}

impl FakeFactory {
    pub(super) fn new(fallback: FakeReply) -> Self {
        Self {
            sessions: Mutex::new(Vec::new()),
            fallback: Mutex::new(Some(fallback)),
            fail_next_start: AtomicUsize::new(0),
        }
    }

    pub(super) fn launches(&self) -> usize {
        self.sessions.lock().expect("sessions lock").len()
    }

    pub(super) fn session(&self, idx: usize) -> Arc<FakeSession> {
        self.sessions.lock().expect("sessions lock")[idx].clone()
    }

    pub(super) fn push_reply(&self, reply: FakeReply) {
        let s = self.sessions.lock().expect("sessions lock");
        let last = s.last().expect("at least one session");
        last.replies.lock().expect("replies lock").push_back(reply);
    }
}

#[async_trait]
impl LspSessionFactory for FakeFactory {
    async fn start(&self, _spec: SessionStartSpec) -> LspResult<Arc<dyn LspSessionApi>> {
        if self.fail_next_start.swap(0, Ordering::SeqCst) > 0 {
            return Err(LspError::Spawn("fake start failure".to_string()));
        }
        let fallback = self
            .fallback
            .lock()
            .expect("fallback lock")
            .clone()
            .unwrap_or(FakeReply::Outcome(DocumentCheckOutcome {
                status: CheckStatus::Clean,
                items: Vec::new(),
            }));
        let s = Arc::new(FakeSession::new(fallback));
        self.sessions.lock().expect("sessions lock").push(s.clone());
        Ok(s)
    }
}

pub(super) fn clean_outcome() -> DocumentCheckOutcome {
    DocumentCheckOutcome {
        status: CheckStatus::Clean,
        items: Vec::new(),
    }
}

pub(super) fn item_e0308() -> DiagnosticItem {
    DiagnosticItem {
        line: 0,
        character: 0,
        severity: DiagnosticSeverity::Error,
        code: Some("E0308".to_string()),
        message: "mismatched types".to_string(),
    }
}

pub(super) fn pool_with(factory: Arc<FakeFactory>, mut config: LspPoolConfig) -> LspPool {
    if config.max_sessions_per_root == 0 {
        config.max_sessions_per_root = 3;
    }
    LspPool::with_factory(config, factory)
}
