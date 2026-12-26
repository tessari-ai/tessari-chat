//! Typed errors for LSP framing, session lifecycle and workspace trust.

use thiserror::Error;

/// Error categories for LSP operations. Errors from language servers are
/// mapped at the session boundary; callers never panic on them.
#[derive(Debug, Error)]
pub enum LspError {
    /// Invalid or oversized Content-Length header/body.
    #[error("LSP framing error: {0}")]
    Framing(String),
    /// JSON-RPC or LSP lifecycle violation.
    #[error("LSP protocol error: {0}")]
    Protocol(String),
    /// Bounded operation exceeded its deadline.
    #[error("LSP operation timed out: {op}")]
    Timeout { op: &'static str },
    /// Server stdout closed or session already shut down.
    #[error("LSP session closed")]
    Closed,
    /// Server child process could not be spawned.
    #[error("LSP server spawn failed: {0}")]
    Spawn(String),
    /// Underlying stdio I/O failure.
    #[error("LSP I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON-RPC error response returned by server (`code` is numeric LSP/RPC code).
    #[error("LSP JSON-RPC error {code}: {message}")]
    Rpc {
        /// Numeric JSON-RPC or LSP error code.
        code: i64,
        /// Server error message text.
        message: String,
    },
    /// JSON payload serialization failure.
    #[error("LSP JSON serialization error: {0}")]
    Serialize(#[from] serde_json::Error),
    /// Requested language server binary is not installed locally.
    #[error("language server binary not found for {family}")]
    BinaryNotFound { family: &'static str },
    /// Workspace root is not trusted for LSP process launch.
    #[error("workspace root is not trusted for LSP")]
    NotTrusted,
}

/// Result alias for LSP module APIs.
pub type LspResult<T> = Result<T, LspError>;
