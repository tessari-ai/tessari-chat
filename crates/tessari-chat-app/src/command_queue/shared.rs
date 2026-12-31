//! Thread-safe atomic wrapper around `SteerQueue` (sync critical sections only, never across `.await`).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::notice::QueueNotice;
use super::queue::{QueueItem, SteerBoundary, SteerQueue};

/// Cloneable thread-safe handle; every check-and-pop runs inside ONE mutex critical section.
#[derive(Clone, Default)]
pub struct SharedSteerQueue {
    inner: Arc<Mutex<SteerQueue>>,
}

impl SharedSteerQueue {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, SteerQueue> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn enqueue(&self, raw: &str) -> u64 {
        self.lock().enqueue(raw)
    }

    pub fn set_agent_busy(&self, busy: bool) {
        self.lock().set_agent_busy(busy);
    }

    pub fn busy_guard(&self) -> AgentBusyGuard {
        self.set_agent_busy(true);
        AgentBusyGuard {
            queue: self.clone(),
        }
    }

    pub fn steer_texts(&self) -> Vec<QueueItem> {
        self.lock().steer_texts()
    }

    pub fn clear_pending(&self) -> usize {
        self.lock().clear_pending()
    }

    pub fn return_unsteered_items(&self, items: Vec<QueueItem>) {
        self.lock().return_unsteered_items(items);
    }

    pub fn steer_boundary(&self, running_bg: usize) -> SteerBoundary {
        self.lock().steer_boundary(running_bg)
    }

    pub fn claim_command(&self, running_bg: usize) -> Option<QueueItem> {
        self.lock().claim_command(running_bg)
    }

    pub fn complete_command(&self, command_id: u64, result: &str) -> bool {
        self.lock().complete_command(command_id, result)
    }

    pub fn record_background_completion(&self, job_id: &str, state: &str, output: &str) {
        self.lock()
            .record_background_completion(job_id, state, output);
    }

    pub fn sync_background_jobs(&self, terminal_jobs: &[(String, String, String)]) {
        self.lock().sync_background_jobs(terminal_jobs);
    }

    pub fn drain_notices(&self) -> Vec<QueueNotice> {
        self.lock().drain_notices()
    }

    pub fn pending_len(&self) -> usize {
        self.lock().pending_len()
    }

    pub fn in_flight_count(&self) -> usize {
        self.lock().in_flight_count()
    }

    pub fn processed_command_results(&self) -> Vec<(u64, String)> {
        self.lock().processed_command_results().to_vec()
    }

    pub fn loss_accounting_holds(&self) -> bool {
        self.lock().loss_accounting_holds()
    }
}

/// RAII turn-busy slot: marks `agent_busy = true` and always clears it on drop (any exit path).
pub struct AgentBusyGuard {
    queue: SharedSteerQueue,
}

impl Drop for AgentBusyGuard {
    fn drop(&mut self) {
        self.queue.set_agent_busy(false);
    }
}
