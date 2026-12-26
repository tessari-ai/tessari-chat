//! Bounded `Db` lifecycle handle for clean embedder shutdown.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use tessarikv::Db;

#[cfg(test)]
mod tests;

struct DbLifecycleInner {
    /// Single canonical strong `Arc<Db>` slot shared by all handle clones; taken once at close.
    slot: Mutex<Option<Arc<Db>>>,
}

/// Cloneable handle to the canonical `Arc<Db>` slot for bounded clean `Db::close`.
///
/// Holds no repository/service handles; `close_with_budget` waits until other strong
/// holders drop their `Arc<Db>` refs (bounded by `budget`) before calling `Db::close`.
#[derive(Clone)]
pub struct DbCloseHandle {
    inner: Arc<DbLifecycleInner>,
}

impl DbCloseHandle {
    pub(crate) fn new(db: Arc<Db>) -> Self {
        Self {
            inner: Arc::new(DbLifecycleInner {
                slot: Mutex::new(Some(db)),
            }),
        }
    }

    /// Closes the database cleanly within `budget`, or returns an error without breaking live handles.
    pub async fn close_with_budget(self, budget: Duration) -> crate::Result<()> {
        let slot_arc = {
            self.inner
                .slot
                .lock()
                .map_err(|_| crate::Error::Engine("db close slot lock poisoned".to_string()))?
                .take()
        }
        .ok_or_else(|| crate::Error::Engine("database close already initiated".to_string()))?;

        let deadline = tokio::time::Instant::now() + budget;
        let mut current = slot_arc;
        loop {
            match Arc::try_unwrap(current) {
                Ok(db) => {
                    let now = tokio::time::Instant::now();
                    let remaining = deadline.saturating_duration_since(now);
                    if remaining.is_zero() {
                        return Err(crate::Error::Engine(
                            "db close budget exhausted before Db::close started".to_string(),
                        ));
                    }
                    return bounded_close_future(remaining, db.close())
                        .await
                        .map_err(crate::Error::Engine);
                }
                Err(held) => {
                    current = held;
                    if tokio::time::Instant::now() >= deadline {
                        let strong_count = Arc::strong_count(&current);
                        drop(current);
                        return Err(crate::Error::Engine(format!(
                            "db close could not release repository handles within budget (strong_count={strong_count}, budget_ms={})",
                            budget.as_millis()
                        )));
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        }
    }
}

pub(crate) async fn bounded_close_future<F>(
    budget: Duration,
    future: F,
) -> std::result::Result<(), String>
where
    F: std::future::Future<Output = tessarikv::Result<()>>,
{
    match tokio::time::timeout(budget, future).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(format!("tessarikv Db::close failed: {error}")),
        Err(_) => Err(format!(
            "db close timed out after {} ms",
            budget.as_millis()
        )),
    }
}
