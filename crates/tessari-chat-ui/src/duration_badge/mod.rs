//! Live elapsed duration badges for running tool cards and thinking blocks (C19 / CB-19).

pub mod model;
pub(crate) mod view;

pub use model::{
    format_duration_secs, monotonic_ms, thinking_track_key, tool_track_key, DurationTracker,
    TimerLifecycle,
};

#[cfg(test)]
mod tests;
