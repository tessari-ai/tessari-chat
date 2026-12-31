//! Public session-facing video backend contract (`VideoRequest`, `VideoArtifact`, `VideoBackend`).

mod engine;
mod types;

#[cfg(test)]
mod tests;

pub use self::engine::{VideoBackend, WanT2VEngine, WanVaceEngine};
pub use self::types::{VideoArtifact, VideoMode, VideoRequest};
