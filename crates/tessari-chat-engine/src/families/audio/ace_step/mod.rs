//! Native pure-Rust music generation for the local ACE-Step 1.5 Turbo all-in-one checkpoint.

pub(crate) mod blocks;
pub(crate) mod codes;
pub(crate) mod condenc;
pub(crate) mod condition;
pub(crate) mod config;
pub(crate) mod decoder;
pub(crate) mod denoise;
pub mod dit;
pub(crate) mod encode;
pub(crate) mod keymap;
pub mod math;
pub(crate) mod ode;
pub(crate) mod pipeline;
pub mod planner;
pub(crate) mod prompt;
pub(crate) mod request;
pub(crate) mod sample;
pub(crate) mod sidecar;
pub(crate) mod synth;
pub(crate) mod tokenize;
pub(crate) mod vae;
pub(crate) mod weights;

pub use self::config::{
    model_attribution, AceStepPaths, KeyScale, KEYS, LANGUAGES, MODEL_ATTRIBUTION, MODEL_LICENSE,
    MODEL_LICENSE_ATTRIBUTION, TIMESIGNATURES,
};
pub use self::pipeline::{AceStepMusicEngine, MusicBackend};
pub use self::prompt::{LmMetadata, PromptSet, TokenizedPrompts};
pub use self::request::{ace_step_control_specs, MusicRequest};
pub use self::sidecar::MusicSidecarRecord;
pub use crate::families::audio::chatterbox::sidecar::AudioArtifact;

#[cfg(test)]
mod block_tests;
#[cfg(test)]
mod buckets_tests;
#[cfg(test)]
mod cli_refusals_tests;
#[cfg(test)]
mod decoders_tests;
#[cfg(test)]
mod goldens_tests;
#[cfg(test)]
mod layers_tests;
#[cfg(test)]
mod parity_tests;
#[cfg(test)]
mod phases_tests;
#[cfg(test)]
mod smoke_help_tests;
#[cfg(test)]
mod smoke_tests;
#[cfg(test)]
mod strict_tests;
#[cfg(test)]
mod templates_tests;
#[cfg(test)]
mod tensor_tests;
#[cfg(test)]
mod verify_cli_tests;
#[cfg(test)]
mod warpers_tests;
