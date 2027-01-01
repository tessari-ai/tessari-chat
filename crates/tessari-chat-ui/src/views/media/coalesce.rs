//! Progress coalescing buffer with strict loss accounting for discrete terminal events.

use std::collections::VecDeque;

use super::messages::MediaMsg;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoalesceStats {
    pub progress_in: u64,
    pub progress_out: u64,
    pub progress_replaced: u64,
    pub terminal_in: u64,
    pub terminal_out: u64,
    pub refused_terminals: u64,
}

pub struct MediaCoalescer {
    latest_progress: Option<MediaMsg>,
    terminals: VecDeque<MediaMsg>,
    cap: usize,
    pub stats: CoalesceStats,
}

impl MediaCoalescer {
    pub fn new(cap: usize) -> Self {
        Self {
            latest_progress: None,
            terminals: VecDeque::new(),
            cap,
            stats: CoalesceStats::default(),
        }
    }

    pub fn push_progress(&mut self, msg: MediaMsg) {
        self.stats.progress_in = self.stats.progress_in.saturating_add(1);
        if self.latest_progress.replace(msg).is_some() {
            self.stats.progress_replaced = self.stats.progress_replaced.saturating_add(1);
        }
    }

    pub fn push_terminal(&mut self, msg: MediaMsg) -> bool {
        self.stats.terminal_in = self.stats.terminal_in.saturating_add(1);
        if self.terminals.len() >= self.cap {
            self.stats.refused_terminals = self.stats.refused_terminals.saturating_add(1);
            return false;
        }
        self.terminals.push_back(msg);
        true
    }

    pub fn drain(&mut self) -> Vec<MediaMsg> {
        let term_count = self.terminals.len();
        let mut out = Vec::with_capacity(term_count + usize::from(self.latest_progress.is_some()));
        if let Some(p) = self.latest_progress.take() {
            out.push(p);
            self.stats.progress_out = self.stats.progress_out.saturating_add(1);
        }
        while let Some(t) = self.terminals.pop_front() {
            out.push(t);
        }
        let tc = u64::try_from(term_count).unwrap_or(u64::MAX);
        self.stats.terminal_out = self.stats.terminal_out.saturating_add(tc);
        out
    }
}
