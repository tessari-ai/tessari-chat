//! Warm per-root LSP session pool with strict local/trust gates and compact post-edit notices.

#[path = "pool_types.rs"]
mod pool_types;

pub use pool_types::{
    gate_allows, LspPoolConfig, LspSessionApi, LspSessionFactory, PostEditCheckOutcome,
    PostEditCheckRequest, RealLspSessionFactory,
};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::Mutex as TokioMutex;

use crate::lsp::diagnostics::{format_diagnostic_notice, CheckStatus};
use crate::lsp::position::PositionEncoding;
use crate::lsp::servers::{resolve_server_binary_with_managed, LanguageFamily};

const MAX_DOC_LOCKS: usize = 512;
use crate::lsp::session::{SessionStartSpec, SessionTimeouts};
use crate::lsp::uri::path_to_file_uri;

type PoolKey = (PathBuf, LanguageFamily);

struct PoolEntry {
    session: Arc<dyn LspSessionApi>,
    last_used_seq: u64,
    last_used_at: tokio::time::Instant,
}

struct PoolInner {
    // bgv-allow(shared-map-lock): single-owner tokio mutex over pool map + monotonic LRU counter; guard dropped before all session awaits
    sessions: HashMap<PoolKey, PoolEntry>,
    // bgv-allow(shared-map-lock): per-document lock handles looked up atomically under pool lock, guard dropped immediately after clone
    doc_locks: HashMap<String, Arc<TokioMutex<()>>>,
    // bgv-allow(shared-map-lock): per-(root, family) cold-start locks so concurrent first checks spawn one server, never a throwaway duplicate
    start_locks: HashMap<PoolKey, Arc<TokioMutex<()>>>,
    seq_counter: u64,
}

impl PoolInner {
    fn bump_seq(&mut self) -> u64 {
        self.seq_counter = self.seq_counter.saturating_add(1);
        self.seq_counter
    }

    fn touch(
        &mut self,
        key: &PoolKey,
        now: tokio::time::Instant,
    ) -> Option<Arc<dyn LspSessionApi>> {
        let seq = self.bump_seq();
        if let Some(entry) = self.sessions.get_mut(key) {
            entry.last_used_seq = seq;
            entry.last_used_at = now;
            return Some(entry.session.clone());
        }
        None
    }

    fn reap_idle(
        &mut self,
        now: tokio::time::Instant,
        ttl: Duration,
    ) -> Vec<Arc<dyn LspSessionApi>> {
        let stale: Vec<PoolKey> = self
            .sessions
            .iter()
            .filter(|(_, e)| now.saturating_duration_since(e.last_used_at) >= ttl)
            .map(|(k, _)| k.clone())
            .collect();
        stale
            .into_iter()
            .filter_map(|k| self.sessions.remove(&k).map(|e| e.session))
            .collect()
    }

    fn evict_to_caps(
        &mut self,
        root: &Path,
        max_per_root: usize,
        max_total: usize,
    ) -> Vec<Arc<dyn LspSessionApi>> {
        let mut evicted = Vec::new();
        loop {
            let count = self.sessions.keys().filter(|(r, _)| r == root).count();
            if count <= max_per_root {
                break;
            }
            let oldest = self
                .sessions
                .iter()
                .filter(|((r, _), _)| r == root)
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(k, _)| k.clone());
            match oldest.and_then(|k| self.sessions.remove(&k)) {
                Some(e) => evicted.push(e.session),
                None => break,
            }
        }
        while self.sessions.len() > max_total {
            let oldest = self
                .sessions
                .iter()
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(k, _)| k.clone());
            match oldest.and_then(|k| self.sessions.remove(&k)) {
                Some(e) => evicted.push(e.session),
                None => break,
            }
        }
        evicted
    }

    fn start_lock(&mut self, key: &PoolKey) -> Arc<TokioMutex<()>> {
        if self.start_locks.len() >= MAX_DOC_LOCKS {
            self.start_locks.retain(|_, v| Arc::strong_count(v) > 1);
        }
        self.start_locks
            .entry(key.clone())
            .or_insert_with(|| Arc::new(TokioMutex::new(())))
            .clone()
    }

    fn doc_lock(&mut self, uri: &str) -> Arc<TokioMutex<()>> {
        if self.doc_locks.len() >= MAX_DOC_LOCKS {
            self.doc_locks.retain(|_, v| Arc::strong_count(v) > 1);
        }
        self.doc_locks
            .entry(uri.to_string())
            .or_insert_with(|| Arc::new(TokioMutex::new(())))
            .clone()
    }
}

/// Warm LSP session pool (lazy, no processes or tasks spawned at construction).
pub struct LspPool {
    config: LspPoolConfig,
    factory: Arc<dyn LspSessionFactory>,
    state: TokioMutex<PoolInner>,
    clock_override: std::sync::Mutex<Option<tokio::time::Instant>>,
}

impl Default for LspPool {
    fn default() -> Self {
        Self::new(LspPoolConfig::default())
    }
}

impl Drop for LspPool {
    fn drop(&mut self) {
        self.state.get_mut().sessions.clear();
        self.state.get_mut().doc_locks.clear();
        self.state.get_mut().start_locks.clear();
    }
}

impl LspPool {
    /// Builds pool with real process factory (pure, starts no tasks or processes).
    pub fn new(config: LspPoolConfig) -> Self {
        Self::with_factory(config, Arc::new(RealLspSessionFactory))
    }

    /// Builds pool with injected session factory.
    pub fn with_factory(config: LspPoolConfig, factory: Arc<dyn LspSessionFactory>) -> Self {
        Self {
            config,
            factory,
            state: TokioMutex::new(PoolInner {
                sessions: HashMap::new(),
                doc_locks: HashMap::new(),
                start_locks: HashMap::new(),
                seq_counter: 0,
            }),
            clock_override: std::sync::Mutex::new(None),
        }
    }

    /// Runs post-edit check if enabled, local, trusted and supported; never fails caller.
    pub async fn check_after_edit(&self, req: &PostEditCheckRequest) -> PostEditCheckOutcome {
        if self.config.max_sessions_per_root == 0 || self.config.max_sessions_total == 0 {
            return skipped_outcome();
        }
        let Some(family) = LanguageFamily::from_path(&req.file_path) else {
            return skipped_outcome();
        };
        let (Ok(canon_root), Ok(canon_file)) = (
            tokio::fs::canonicalize(&req.workspace_root).await,
            tokio::fs::canonicalize(&req.file_path).await,
        ) else {
            return skipped_outcome();
        };
        let mut canon_trusted = Vec::with_capacity(req.trusted_roots.len());
        for r in &req.trusted_roots {
            if let Ok(c) = tokio::fs::canonicalize(r).await {
                canon_trusted.push(c);
            }
        }
        if !gate_allows(
            req.enabled,
            req.remote,
            &canon_root,
            &canon_file,
            &canon_trusted,
        ) {
            return skipped_outcome();
        }
        let Ok(uri) = path_to_file_uri(&canon_file) else {
            return skipped_outcome();
        };
        let rel_display = canon_file
            .strip_prefix(&canon_root)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| canon_file.to_string_lossy().into_owned());
        let key: PoolKey = (canon_root.clone(), family);
        let now = self.now_instant();

        let (warm, idle_evicted) = {
            let mut g = self.state.lock().await;
            let idle = g.reap_idle(now, self.config.idle_ttl);
            let s = g.touch(&key, now);
            (s, idle)
        };
        for s in idle_evicted {
            s.shutdown().await;
        }

        let cold_binary = if warm.is_none() {
            match resolve_server_binary_with_managed(
                family,
                &req.overrides,
                &canon_root,
                self.config.managed_root.as_deref(),
            ) {
                Some(b) => Some(b),
                None => {
                    let notice = format_diagnostic_notice(
                        &rel_display,
                        family.server_label(),
                        CheckStatus::NotInstalled,
                        &[],
                        "",
                        PositionEncoding::Utf16,
                    );
                    return PostEditCheckOutcome {
                        status: CheckStatus::NotInstalled,
                        item_count: 0,
                        notice: if notice.is_empty() {
                            None
                        } else {
                            Some(notice)
                        },
                    };
                }
            }
        } else {
            None
        };

        let size_ok = tokio::fs::metadata(&canon_file)
            .await
            .ok()
            .filter(|m| m.is_file())
            .and_then(|m| usize::try_from(m.len()).ok())
            .is_some_and(|len| len <= self.config.max_file_bytes);
        if !size_ok {
            return skipped_outcome();
        }
        let Ok(text) = tokio::fs::read_to_string(&canon_file).await else {
            return skipped_outcome();
        };

        let session: Arc<dyn LspSessionApi> = match warm {
            Some(s) => s,
            None => {
                let start_lock = { self.state.lock().await.start_lock(&key) };
                let _start_guard = start_lock.lock().await;
                let after_wait = { self.state.lock().await.touch(&key, self.now_instant()) };
                if let Some(existing) = after_wait {
                    existing
                } else {
                    let program = cold_binary.unwrap_or_default();
                    let spec = SessionStartSpec {
                        program,
                        args: family.args().iter().map(|a| (*a).to_string()).collect(),
                        root: canon_root.clone(),
                        initialization_options: merged_init_options(
                            family,
                            self.config.initialization_overrides.as_ref(),
                        ),
                        timeouts: session_timeouts(&self.config),
                    };
                    let spawned = match self.factory.start(spec).await {
                        Ok(s) => s,
                        Err(e) => {
                            tracing::warn!(error = %e, family = family.server_label(), "LSP server start failed");
                            return skipped_outcome();
                        }
                    };
                    let (chosen, evicted) = {
                        let mut g = self.state.lock().await;
                        if let Some(existing) = g.touch(&key, now) {
                            (Some(existing), vec![spawned])
                        } else {
                            let seq = g.bump_seq();
                            g.sessions.insert(
                                key.clone(),
                                PoolEntry {
                                    session: spawned,
                                    last_used_seq: seq,
                                    last_used_at: now,
                                },
                            );
                            let ev = g.evict_to_caps(
                                &canon_root,
                                self.config.max_sessions_per_root,
                                self.config.max_sessions_total,
                            );
                            (g.sessions.get(&key).map(|e| e.session.clone()), ev)
                        }
                    };
                    for s in evicted {
                        s.shutdown().await;
                    }
                    match chosen {
                        Some(s) => s,
                        None => return skipped_outcome(),
                    }
                }
            }
        };

        let doc_lock = { self.state.lock().await.doc_lock(&uri) };
        let _doc_guard = doc_lock.lock().await;
        match session
            .check_document(&uri, family.language_id(), &text, self.config.pull_budget)
            .await
        {
            Ok(out) => {
                let notice_text = format_diagnostic_notice(
                    &rel_display,
                    family.server_label(),
                    out.status,
                    &out.items,
                    &text,
                    session.position_encoding(),
                );
                PostEditCheckOutcome {
                    status: out.status,
                    item_count: out.items.len(),
                    notice: if notice_text.is_empty() {
                        None
                    } else {
                        Some(notice_text)
                    },
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, family = family.server_label(), "LSP post-edit check failed");
                let removed = {
                    let mut g = self.state.lock().await;
                    if g.sessions
                        .get(&key)
                        .is_some_and(|entry| Arc::ptr_eq(&entry.session, &session))
                    {
                        g.sessions.remove(&key)
                    } else {
                        None
                    }
                };
                if let Some(entry) = removed {
                    entry.session.shutdown().await;
                }
                skipped_outcome()
            }
        }
    }

    /// Gracefully shuts down and removes every warm session in the pool.
    pub async fn shutdown_all(&self) {
        let drained: Vec<Arc<dyn LspSessionApi>> = {
            let mut g = self.state.lock().await;
            g.sessions.drain().map(|(_, e)| e.session).collect()
        };
        for s in drained {
            s.shutdown().await;
        }
    }

    /// Number of currently warm pooled sessions.
    pub async fn active_session_count(&self) -> usize {
        self.state.lock().await.sessions.len()
    }

    #[cfg(test)]
    pub(crate) fn advance_idle_clock(&self, delta: Duration) {
        let next = self.now_instant() + delta;
        if let Ok(mut g) = self.clock_override.lock() {
            *g = Some(next);
        }
    }

    fn now_instant(&self) -> tokio::time::Instant {
        self.clock_override
            .lock()
            .ok()
            .and_then(|g| *g)
            .unwrap_or_else(tokio::time::Instant::now)
    }
}

fn skipped_outcome() -> PostEditCheckOutcome {
    PostEditCheckOutcome {
        status: CheckStatus::Skipped,
        item_count: 0,
        notice: None,
    }
}

fn merged_init_options(family: LanguageFamily, extra: Option<&Value>) -> Value {
    match (family.initialization_options(), extra) {
        (Value::Object(mut b), Some(Value::Object(e))) => {
            for (k, v) in e {
                b.insert(k.clone(), v.clone());
            }
            Value::Object(b)
        }
        (_, Some(other)) if !other.is_null() => other.clone(),
        (base, _) => base,
    }
}

fn session_timeouts(config: &LspPoolConfig) -> SessionTimeouts {
    SessionTimeouts {
        initialize: config.init_timeout,
        shutdown: config.shutdown_timeout,
        ..SessionTimeouts::default()
    }
}

#[cfg(test)]
#[path = "pool_test_support.rs"]
mod pool_test_support;

#[cfg(test)]
#[path = "pool_tests.rs"]
mod pool_tests;
