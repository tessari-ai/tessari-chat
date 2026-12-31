//! Pure duration formatter, fake-clock tracker and 1 Hz timer lifecycle (C19).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Instant;

/// Monotonic milliseconds since process-local epoch (never jumps backward with wall clock).
pub fn monotonic_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let ms = START.get_or_init(Instant::now).elapsed().as_millis();
    u64::try_from(ms).unwrap_or(u64::MAX)
}

pub fn tool_track_key(key: &str) -> String {
    format!("tool:{key}")
}

pub fn thinking_track_key(id: tessari_chat_types::MessageId) -> String {
    format!("thinking:{id}")
}

/// Exact duration string without parentheses: `0s`, `59s`, `1m 0s`, `1m 5s`, `59m 59s`, `1h 0m 0s`.
pub fn format_duration_secs(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {}s", secs / 60, secs % 60)
    } else {
        format!("{}h {}m {}s", secs / 3600, (secs % 3600) / 60, secs % 60)
    }
}

/// Per-item immutable start and latched finish timestamps with active running set.
#[derive(Debug, Default, Clone)]
pub struct DurationTracker {
    starts: BTreeMap<String, u64>,
    finished: BTreeMap<String, u64>,
    active: BTreeSet<String>,
}

impl DurationTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observes `(track_key, is_running)` states at `now_ms` (fake clock injected in tests).
    pub fn observe_items(&mut self, items: &[(String, bool)], now_ms: u64) {
        let next_active: BTreeSet<String> = items
            .iter()
            .filter(|(_, running)| *running)
            .map(|(k, _)| k.clone())
            .collect();

        for (key, running) in items {
            if *running {
                self.starts.entry(key.clone()).or_insert(now_ms);
                self.finished.remove(key);
            }
        }

        for prev_key in &self.active {
            if !next_active.contains(prev_key) {
                self.finished.entry(prev_key.clone()).or_insert(now_ms);
            }
        }
        for (key, running) in items {
            if !*running && self.starts.contains_key(key) {
                self.finished.entry(key.clone()).or_insert(now_ms);
            }
        }

        self.active = next_active;
    }

    /// Returns parenthesized badge `(0s)` / `(1m 5s)`, frozen after finish, or `None` if no start recorded.
    pub fn badge_text(&self, key: &str, now_ms: u64) -> Option<String> {
        let start = self.starts.get(key)?;
        let end_ms = self.finished.get(key).copied().unwrap_or(now_ms);
        let secs = end_ms.saturating_sub(*start) / 1000;
        Some(format!("({})", format_duration_secs(secs)))
    }

    /// True iff at least one tracked item is currently running.
    pub fn timer_active(&self) -> bool {
        !self.active.is_empty()
    }
}

/// Pure lifecycle/generation state for the owned 1 Hz timer task (no timer leak on completion).
#[derive(Debug, Default, Clone)]
pub struct TimerLifecycle {
    pub generation: u64,
    pub active: bool,
    pub running_task: bool,
}

impl TimerLifecycle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sync(&mut self, any_running: bool) {
        if any_running {
            if !self.running_task {
                self.generation = self.generation.saturating_add(1);
                self.running_task = true;
            }
            self.active = true;
        } else {
            if self.running_task {
                self.generation = self.generation.saturating_add(1);
            }
            self.running_task = false;
            self.active = false;
        }
    }

    pub fn should_continue_tick(&self, gen: u64) -> bool {
        self.running_task && self.active && self.generation == gen
    }
}
