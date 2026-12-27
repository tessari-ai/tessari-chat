//! Public configuration, session/factory contracts and canonical gate for LSP pool.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::lsp::diagnostics::{CheckStatus, DocumentCheckOutcome};
use crate::lsp::error::LspResult;
use crate::lsp::position::PositionEncoding;
use crate::lsp::servers::BinaryOverrides;
use crate::lsp::session::{LspSession, SessionStartSpec};

/// Default maximum sessions per canonical workspace root (one per language family).
pub const DEFAULT_MAX_SESSIONS_PER_ROOT: usize = 3;
/// Default maximum sessions across all roots.
pub const DEFAULT_MAX_SESSIONS_TOTAL: usize = 8;
/// Default idle session lifetime in seconds (lazy reaping on pool access).
pub const DEFAULT_IDLE_TTL_SECS: u64 = 600;
/// Default per-check pull/diagnostic budget in seconds.
pub const DEFAULT_PULL_BUDGET_SECS: u64 = 6;
/// Default `initialize` handshake budget in seconds.
pub const DEFAULT_INIT_TIMEOUT_SECS: u64 = 10;
/// Default graceful `shutdown` budget in seconds.
pub const DEFAULT_SHUTDOWN_TIMEOUT_SECS: u64 = 3;
/// Default maximum file size synced to LSP (4 MiB).
pub const DEFAULT_MAX_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Pool budgets and optional extra `initializationOptions` overrides.
#[derive(Debug, Clone)]
pub struct LspPoolConfig {
    /// Maximum warm sessions per canonical workspace root.
    pub max_sessions_per_root: usize,
    /// Maximum warm sessions globally.
    pub max_sessions_total: usize,
    /// Idle TTL after which an unused session is reaped on next pool access.
    pub idle_ttl: Duration,
    /// Per-document diagnostic pull/wait budget.
    pub pull_budget: Duration,
    /// Server `initialize` handshake timeout.
    pub init_timeout: Duration,
    /// Graceful `shutdown` request timeout.
    pub shutdown_timeout: Duration,
    /// Maximum document size in bytes eligible for LSP sync.
    pub max_file_bytes: usize,
    /// Optional extra `initializationOptions` object merged over family defaults.
    pub initialization_overrides: Option<Value>,
    /// Optional app-managed LSP install root probed after standard binary lookup.
    pub managed_root: Option<std::path::PathBuf>,
}

impl Default for LspPoolConfig {
    fn default() -> Self {
        Self {
            max_sessions_per_root: DEFAULT_MAX_SESSIONS_PER_ROOT,
            max_sessions_total: DEFAULT_MAX_SESSIONS_TOTAL,
            idle_ttl: Duration::from_secs(DEFAULT_IDLE_TTL_SECS),
            pull_budget: Duration::from_secs(DEFAULT_PULL_BUDGET_SECS),
            init_timeout: Duration::from_secs(DEFAULT_INIT_TIMEOUT_SECS),
            shutdown_timeout: Duration::from_secs(DEFAULT_SHUTDOWN_TIMEOUT_SECS),
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            initialization_overrides: None,
            managed_root: None,
        }
    }
}

/// Minimal session contract consumed by the pool (mockable at factory boundary).
#[async_trait]
pub trait LspSessionApi: Send + Sync {
    /// Syncs full text and returns readiness-aware diagnostics outcome.
    async fn check_document(
        &self,
        uri: &str,
        language_id: &str,
        text: &str,
        budget: Duration,
    ) -> LspResult<DocumentCheckOutcome>;
    /// Negotiated position encoding for converting diagnostic positions.
    fn position_encoding(&self) -> PositionEncoding;
    /// Idempotent graceful session shutdown.
    async fn shutdown(&self);
}

#[async_trait]
impl LspSessionApi for LspSession {
    async fn check_document(
        &self,
        uri: &str,
        language_id: &str,
        text: &str,
        budget: Duration,
    ) -> LspResult<DocumentCheckOutcome> {
        LspSession::check_document(self, uri, language_id, text, budget).await
    }

    fn position_encoding(&self) -> PositionEncoding {
        LspSession::position_encoding(self)
    }

    async fn shutdown(&self) {
        LspSession::shutdown(self).await;
    }
}

/// Factory spawning and initializing LSP sessions (injectable in tests).
#[async_trait]
pub trait LspSessionFactory: Send + Sync {
    /// Starts a server process for `spec`, completes `initialize`, returns session.
    async fn start(&self, spec: SessionStartSpec) -> LspResult<Arc<dyn LspSessionApi>>;
}

/// Real factory spawning stdio `LspSession` and shutting it down on failed init.
#[derive(Debug, Default)]
pub struct RealLspSessionFactory;

#[async_trait]
impl LspSessionFactory for RealLspSessionFactory {
    async fn start(&self, spec: SessionStartSpec) -> LspResult<Arc<dyn LspSessionApi>> {
        let session = LspSession::spawn(&spec).await?;
        match session
            .initialize(
                &spec.root,
                spec.initialization_options.clone(),
                spec.timeouts.initialize,
            )
            .await
        {
            Ok(_) => Ok(Arc::new(session)),
            Err(e) => {
                session.shutdown().await;
                Err(e)
            }
        }
    }
}

/// Inputs for a post-edit diagnostic check request.
#[derive(Debug, Clone)]
pub struct PostEditCheckRequest {
    /// Global user opt-in flag (`AppSettings.lsp_diagnostics.enabled`).
    pub enabled: bool,
    /// True when chat runs on a remote SSH host (LSP is local-only).
    pub remote: bool,
    /// Chat working root (canonicalized by pool before gate check).
    pub workspace_root: PathBuf,
    /// Edited file path (canonicalized by pool before containment check).
    pub file_path: PathBuf,
    /// User-approved trusted folders (canonicalized before exact comparison).
    pub trusted_roots: Vec<PathBuf>,
    /// Optional explicit absolute binary overrides.
    pub overrides: BinaryOverrides,
}

/// Non-fatal result of a post-edit LSP check (never interrupts the edit flow).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostEditCheckOutcome {
    /// Status of the check.
    pub status: CheckStatus,
    /// Number of diagnostic items returned (`0` for clean/skipped/status notices).
    pub item_count: usize,
    /// Compact non-color notice for model `pending_notices`, or `None` when silent.
    pub notice: Option<String>,
}

/// Pure canonical-path gate: enabled, local, exact trusted root, file inside root.
pub fn gate_allows(
    enabled: bool,
    remote: bool,
    canon_root: &Path,
    canon_file: &Path,
    canon_trusted_roots: &[PathBuf],
) -> bool {
    enabled
        && !remote
        && canon_trusted_roots
            .iter()
            .any(|r| r.as_path() == canon_root)
        && canon_file.starts_with(canon_root)
}
