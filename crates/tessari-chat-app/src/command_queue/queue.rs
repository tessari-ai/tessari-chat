//! Pure queue steering state machine (text steer vs slash-command gating).

use std::collections::{BTreeSet, VecDeque};

use super::notice::{BackgroundNotice, QueueNotice};

fn to_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// Kind of pending queue entry: plain user text (steerable) or slash command (strictly gated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntryKind {
    PlainText(String),
    SlashCommand(String),
}

impl EntryKind {
    pub fn classify(raw: &str) -> Self {
        if raw.trim_start().starts_with('/') {
            Self::SlashCommand(raw.to_string())
        } else {
            Self::PlainText(raw.to_string())
        }
    }

    pub fn is_command(&self) -> bool {
        matches!(self, Self::SlashCommand(_))
    }

    pub fn text(&self) -> &str {
        match self {
            Self::PlainText(s) | Self::SlashCommand(s) => s.as_str(),
        }
    }
}

/// One queued item with a stable monotonic id for exactly-once completion tracking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueueItem {
    pub id: u64,
    pub kind: EntryKind,
}

impl QueueItem {
    pub fn text(&self) -> &str {
        self.kind.text()
    }
}

/// Result of advancing the queue at a model step / turn boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteerBoundary {
    pub steered_texts: Vec<QueueItem>,
    pub next_command: Option<QueueItem>,
    pub parked_commands: usize,
    pub remaining_items: usize,
}

impl SteerBoundary {
    pub fn is_idle_empty(&self) -> bool {
        self.remaining_items == 0 && self.steered_texts.is_empty() && self.next_command.is_none()
    }
}

/// Single-owner queue state (shared concurrently through `SharedSteerQueue`).
pub struct SteerQueue {
    pending: VecDeque<QueueItem>,
    next_id: u64,
    agent_busy: bool,
    enqueued_total: u64,
    steered_total: u64,
    command_completed_total: u64,
    cleared_pending_total: u64,
    in_flight_commands: BTreeSet<u64>,
    command_results: Vec<(u64, String)>,
    notices: VecDeque<QueueNotice>,
    acknowledged_jobs: BTreeSet<String>,
}

impl Default for SteerQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl SteerQueue {
    pub fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            next_id: 0,
            agent_busy: false,
            enqueued_total: 0,
            steered_total: 0,
            command_completed_total: 0,
            cleared_pending_total: 0,
            in_flight_commands: BTreeSet::new(),
            command_results: Vec::new(),
            notices: VecDeque::new(),
            acknowledged_jobs: BTreeSet::new(),
        }
    }

    pub fn enqueue(&mut self, raw: &str) -> u64 {
        self.next_id = self.next_id.saturating_add(1);
        let id = self.next_id;
        self.pending.push_back(QueueItem {
            id,
            kind: EntryKind::classify(raw),
        });
        self.enqueued_total = self.enqueued_total.saturating_add(1);
        id
    }

    pub fn set_agent_busy(&mut self, busy: bool) {
        self.agent_busy = busy;
    }

    /// Steers pending plain text items in text-FIFO order, leaving commands queued in FIFO order.
    pub fn steer_texts(&mut self) -> Vec<QueueItem> {
        let mut steered = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.pending.len());
        while let Some(item) = self.pending.pop_front() {
            if item.kind.is_command() {
                remaining.push_back(item);
            } else {
                steered.push(item);
            }
        }
        self.pending = remaining;
        self.steered_total = self.steered_total.saturating_add(to_u64(steered.len()));
        steered
    }

    /// Clears all pending items (keeps in-flight commands tracked); returns removed count.
    pub fn clear_pending(&mut self) -> usize {
        let removed = self.pending.len();
        self.pending.clear();
        self.cleared_pending_total = self.cleared_pending_total.saturating_add(to_u64(removed));
        removed
    }

    /// Returns items back to the front after a failed persistence step (restores loss accounting).
    pub fn return_unsteered_items(&mut self, items: Vec<QueueItem>) {
        self.steered_total = self.steered_total.saturating_sub(to_u64(items.len()));
        for item in items.into_iter().rev() {
            self.pending.push_front(item);
        }
    }

    /// Steers pending text and, when both guards clear, pops one FIFO command.
    pub fn steer_boundary(&mut self, running_bg: usize) -> SteerBoundary {
        let steered_texts = self.steer_texts();
        let next_command = self.claim_command(running_bg);
        let parked_commands = self
            .pending
            .iter()
            .filter(|it| it.kind.is_command())
            .count();
        SteerBoundary {
            steered_texts,
            next_command,
            parked_commands,
            remaining_items: self.pending.len(),
        }
    }

    /// Pops the oldest queued command iff `running_bg == 0` and `agent_busy == false`.
    pub fn claim_command(&mut self, running_bg: usize) -> Option<QueueItem> {
        if running_bg != 0 || self.agent_busy {
            return None;
        }
        let pos = self.pending.iter().position(|it| it.kind.is_command())?;
        let item = self.pending.remove(pos)?;
        self.in_flight_commands.insert(item.id);
        Some(item)
    }

    /// Records a command result once per started command; emits non-user completion notice.
    pub fn complete_command(&mut self, command_id: u64, result: &str) -> bool {
        if !self.in_flight_commands.remove(&command_id) {
            return false;
        }
        self.command_completed_total = self.command_completed_total.saturating_add(1);
        self.command_results.push((command_id, result.to_string()));
        self.notices.push_back(QueueNotice::CommandCompleted {
            command_id,
            result: result.to_string(),
        });
        true
    }

    pub fn record_background_completion(&mut self, job_id: &str, state: &str, output: &str) {
        self.notices
            .push_back(QueueNotice::BackgroundCompleted(BackgroundNotice {
                job_id: job_id.to_string(),
                state: state.to_string(),
                summary: output.to_string(),
            }));
    }

    /// Idempotently acknowledges terminal background job snapshots (never duplicates per job id).
    pub fn sync_background_jobs(&mut self, terminal_jobs: &[(String, String, String)]) {
        for (job_id, state, detail) in terminal_jobs {
            if self.acknowledged_jobs.insert(job_id.clone()) {
                self.record_background_completion(job_id, state, detail);
            }
        }
    }

    pub fn drain_notices(&mut self) -> Vec<QueueNotice> {
        self.notices.drain(..).collect()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight_commands.len()
    }

    pub fn processed_command_results(&self) -> &[(u64, String)] {
        &self.command_results
    }

    pub fn loss_accounting_holds(&self) -> bool {
        let accounted = self
            .steered_total
            .saturating_add(self.command_completed_total)
            .saturating_add(self.cleared_pending_total)
            .saturating_add(to_u64(self.in_flight_commands.len()))
            .saturating_add(to_u64(self.pending.len()));
        self.enqueued_total == accounted
    }
}
