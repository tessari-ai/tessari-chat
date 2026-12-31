//! Typed engine error taxonomy with stable codes and canonical categories.

use std::io::ErrorKind;

use serde::{Deserialize, Serialize};

/// Canonical error categories shared across public boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCategory {
    Validation,
    NotFound,
    Conflict,
    Unauthorized,
    Forbidden,
    Timeout,
    Unavailable,
    Internal,
}

impl ErrorCategory {
    /// Stable snake_case category identifier for telemetry and logs.
    pub fn code(self) -> &'static str {
        match self {
            Self::Validation => "validation",
            Self::NotFound => "not_found",
            Self::Conflict => "conflict",
            Self::Unauthorized => "unauthorized",
            Self::Forbidden => "forbidden",
            Self::Timeout => "timeout",
            Self::Unavailable => "unavailable",
            Self::Internal => "internal",
        }
    }
}

/// Fallible operation result alias for the engine crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed error type for media engine operations.
///
/// Specific `code()` values distinguish domain causes (e.g. `cancelled`,
/// `out_of_memory`) while `category()` maps them onto the canonical category set.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid input: {message}")]
    Validation { message: String },

    #[error("state conflict: {message}")]
    Conflict { message: String },

    #[error("model weights or component not found: {name}")]
    WeightsNotFound { name: String },

    #[error("invalid model weights: {detail}")]
    WeightsInvalid { detail: String },

    #[error("unsupported capability: {feature}")]
    Unsupported { feature: String },

    #[error("job queue is full (capacity {capacity})")]
    QueueFull { capacity: usize },

    #[error("operation {operation} timed out after {seconds}s")]
    Timeout { operation: String, seconds: u64 },

    #[error("insufficient memory for model or tensor: {detail}")]
    OutOfMemory { detail: String },

    #[error("generation cancelled")]
    Cancelled,

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("tensor backend error: {0}")]
    Tensor(#[from] candle_core::Error),
}

impl Error {
    /// Canonical category used for coarse routing (never match `Display`).
    pub fn category(&self) -> ErrorCategory {
        match self {
            Self::Conflict { .. } => ErrorCategory::Conflict,
            Self::Validation { .. } | Self::WeightsInvalid { .. } => ErrorCategory::Validation,
            Self::WeightsNotFound { .. } => ErrorCategory::NotFound,
            Self::QueueFull { .. } | Self::Cancelled => ErrorCategory::Conflict,
            Self::Timeout { .. } => ErrorCategory::Timeout,
            Self::Unsupported { .. } | Self::OutOfMemory { .. } => ErrorCategory::Unavailable,
            Self::Io(err) => match err.kind() {
                ErrorKind::NotFound => ErrorCategory::NotFound,
                ErrorKind::TimedOut => ErrorCategory::Timeout,
                _ => ErrorCategory::Unavailable,
            },
            Self::Tensor(_) => ErrorCategory::Internal,
        }
    }

    /// Stable machine-readable code for UI localisation keys and telemetry.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Conflict { .. } => "conflict",
            Self::Validation { .. } => "validation",
            Self::WeightsNotFound { .. } => "weights_not_found",
            Self::WeightsInvalid { .. } => "weights_invalid",
            Self::Unsupported { .. } => "unsupported",
            Self::QueueFull { .. } => "queue_full",
            Self::Timeout { .. } => "timeout",
            Self::OutOfMemory { .. } => "out_of_memory",
            Self::Cancelled => "cancelled",
            Self::Io(_) => "io",
            Self::Tensor(_) => "tensor_backend",
        }
    }

    /// Convenience constructor for validation failures.
    pub fn validation(message: impl Into<String>) -> Self {
        Self::Validation {
            message: message.into(),
        }
    }

    /// Convenience constructor for state conflicts.
    pub fn conflict(message: impl Into<String>) -> Self {
        Self::Conflict {
            message: message.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn categories_and_codes_match_stable_table() {
        let cases = [
            (
                Error::validation("bad dim"),
                ErrorCategory::Validation,
                "validation",
            ),
            (
                Error::conflict("duplicate id"),
                ErrorCategory::Conflict,
                "conflict",
            ),
            (
                Error::WeightsNotFound { name: "vae".into() },
                ErrorCategory::NotFound,
                "weights_not_found",
            ),
            (
                Error::WeightsInvalid {
                    detail: "shape".into(),
                },
                ErrorCategory::Validation,
                "weights_invalid",
            ),
            (
                Error::Unsupported {
                    feature: "inpaint".into(),
                },
                ErrorCategory::Unavailable,
                "unsupported",
            ),
            (
                Error::QueueFull { capacity: 8 },
                ErrorCategory::Conflict,
                "queue_full",
            ),
            (
                Error::Timeout {
                    operation: "load".into(),
                    seconds: 30,
                },
                ErrorCategory::Timeout,
                "timeout",
            ),
            (
                Error::OutOfMemory {
                    detail: "metal".into(),
                },
                ErrorCategory::Unavailable,
                "out_of_memory",
            ),
            (Error::Cancelled, ErrorCategory::Conflict, "cancelled"),
        ];
        for (err, category, code) in cases {
            assert_eq!(err.category(), category, "category for {code}");
            assert_eq!(err.code(), code, "code mismatch for {category:?}");
        }
        assert_eq!(ErrorCategory::Validation.code(), "validation");
        assert_eq!(ErrorCategory::NotFound.code(), "not_found");
        assert_eq!(ErrorCategory::Unavailable.code(), "unavailable");
        assert_eq!(ErrorCategory::Conflict.code(), "conflict");
        assert_eq!(ErrorCategory::Timeout.code(), "timeout");
        assert_eq!(ErrorCategory::Internal.code(), "internal");
    }

    #[test]
    fn io_error_category_and_source_chain() {
        let nf = Error::Io(std::io::Error::new(ErrorKind::NotFound, "missing file"));
        assert_eq!(nf.category(), ErrorCategory::NotFound);
        assert_eq!(nf.code(), "io");
        assert!(nf.source().is_some(), "io error preserves source chain");
        let cancelled = Error::Cancelled;
        assert!(cancelled.source().is_none());
        let t = Error::Tensor(candle_core::Error::Msg("backend".into()));
        assert!(t.source().is_some(), "tensor error preserves source chain");
        assert_eq!(t.category(), ErrorCategory::Internal);
        assert_eq!(t.code(), "tensor_backend");
    }
}
