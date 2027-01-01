//! Crate error taxonomy.

use thiserror::Error;

/// Typed errors of the daemons crate.
#[derive(Debug, Error)]
pub enum Error {
    /// Invalid caller input or configuration.
    #[error("validation failed: {message}")]
    Validation { message: String },
    /// Bounded job queue reached capacity (no queued item dropped).
    #[error("queue is full (capacity {capacity})")]
    QueueFull { capacity: usize },
    /// Operation cancelled.
    #[error("cancelled")]
    Cancelled,
    /// Bounded wait exceeded deadline.
    #[error("operation timed out: {what}")]
    Timeout { what: &'static str },
    /// Requested item is not present.
    #[error("not found: {what}")]
    NotFound { what: String },
    /// State conflict (for example capacity/budget conflict).
    #[error("conflict: {message}")]
    Conflict { message: String },
    /// Underlying backend failure.
    #[error("backend error: {message}")]
    Backend { message: String },
}

impl Error {
    /// Construct a validation error.
    pub fn validation(message: impl Into<String>) -> Self {
        Self::Validation {
            message: message.into(),
        }
    }

    /// Construct a backend error.
    pub fn backend(message: impl Into<String>) -> Self {
        Self::Backend {
            message: message.into(),
        }
    }

    /// Construct a state conflict error.
    pub fn conflict(message: impl Into<String>) -> Self {
        Self::Conflict {
            message: message.into(),
        }
    }

    /// Stable machine-readable error code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Validation { .. } => "validation",
            Self::QueueFull { .. } => "queue_full",
            Self::Cancelled => "cancelled",
            Self::Timeout { .. } => "timeout",
            Self::NotFound { .. } => "not_found",
            Self::Conflict { .. } => "conflict",
            Self::Backend { .. } => "backend",
        }
    }
}

/// Convenient result alias.
pub type Result<T> = std::result::Result<T, Error>;
