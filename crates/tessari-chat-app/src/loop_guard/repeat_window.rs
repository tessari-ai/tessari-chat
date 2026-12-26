//! Pure sliding-window detector for identical canonical tool requests in a short time window.

use std::collections::{HashMap, VecDeque};

/// Trailing window length in milliseconds for tight repeat-loop detection (60 s).
pub(crate) const LOOP_TIME_WINDOW_MS: u64 = 60_000;
/// In-window count of one exact `(tool, canonical_args)` key that triggers `TightRepeatLoop`.
pub(crate) const LOOP_IDENTICAL_CALLS_THRESHOLD: usize = 16;

/// Bounded memory cap on retained entries under very long runs (oldest evicted first).
const MAX_WINDOW_ENTRIES: usize = 4096;

/// Sliding window keyed by `(tool_name, canonical_args_key)` holding monotonic `elapsed_ms` stamps.
pub(crate) struct RepeatWindow {
    entries: VecDeque<(String, u64)>,
    counts: HashMap<String, usize>,
}

impl Default for RepeatWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl RepeatWindow {
    pub(crate) fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            counts: HashMap::new(),
        }
    }

    /// Records a key at `elapsed_ms` and returns its remaining count inside the trailing window.
    pub(crate) fn record(&mut self, key: &str, elapsed_ms: u64) -> usize {
        self.prune(elapsed_ms);
        while self.entries.len() >= MAX_WINDOW_ENTRIES {
            self.pop_oldest();
        }
        self.entries.push_back((key.to_string(), elapsed_ms));
        let count = self.counts.entry(key.to_string()).or_insert(0);
        *count = count.saturating_add(1);
        *count
    }

    pub(crate) fn count_of(&self, key: &str) -> usize {
        self.counts.get(key).copied().unwrap_or(0)
    }

    pub(crate) fn has_tight_loop(&self) -> bool {
        self.counts
            .values()
            .any(|count| *count >= LOOP_IDENTICAL_CALLS_THRESHOLD)
    }

    fn prune(&mut self, now_ms: u64) {
        while let Some((_, ts)) = self.entries.front() {
            if now_ms.saturating_sub(*ts) >= LOOP_TIME_WINDOW_MS {
                self.pop_oldest();
            } else {
                break;
            }
        }
    }

    fn pop_oldest(&mut self) {
        if let Some((key, _)) = self.entries.pop_front() {
            if let Some(entry) = self.counts.get_mut(&key) {
                *entry = entry.saturating_sub(1);
                if *entry == 0 {
                    self.counts.remove(&key);
                }
            }
        }
    }
}
