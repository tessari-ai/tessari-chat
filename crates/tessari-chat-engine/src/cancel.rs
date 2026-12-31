//! Cooperative cancellation token shared across blocking worker steps.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::error::{Error, Result};

/// Clonable cancellation handle; clones share one lock-free boolean flag.
#[derive(Clone, Debug)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    /// Create a non-cancelled token.
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Request cancellation from any thread (idempotent).
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Observe whether cancellation was requested (acquire pair with release store).
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Return `Error::Cancelled` once cancellation is requested.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_check_returns_exact_cancelled_variant() {
        let token = CancelToken::new();
        assert!(!token.is_cancelled());
        assert!(token.check().is_ok());
        token.cancel();
        assert!(token.is_cancelled());
        assert!(matches!(token.check(), Err(Error::Cancelled)));
        token.cancel();
        assert!(token.is_cancelled());
    }

    #[test]
    fn cancellation_visible_across_clones_and_threads() {
        let token = CancelToken::new();
        let clones: Vec<_> = (0..4).map(|_| token.clone()).collect();
        let handles: Vec<_> = clones
            .into_iter()
            .map(|watcher| {
                std::thread::spawn(move || {
                    while !watcher.is_cancelled() {
                        std::thread::yield_now();
                    }
                    watcher.check()
                })
            })
            .collect();
        token.cancel();
        for h in handles {
            assert!(matches!(
                h.join().expect("join worker"),
                Err(Error::Cancelled)
            ));
        }
    }
}
