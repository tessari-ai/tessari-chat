//! Wan 2.1 VACE video edit conditioning, DiT residual branch and UniPC pipeline (`feature = "video"`).

mod cond;
mod config;
mod dit;
mod keymap;
mod loader;
mod pipeline;
mod request;
mod spec;
mod stage;

#[cfg(test)]
mod fixture_tests;
#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod markers_tests;
#[cfg(test)]
mod math_tests;
#[cfg(test)]
mod sidecar_tests;
#[cfg(test)]
mod smoke_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod video_mode_tests;

pub use self::pipeline::WanVacePipeline;
pub use self::spec::{VaceArtifact, VideoMode, VideoRequest};
