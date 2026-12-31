//! Chatterbox Multilingual native speech synthesis family modules.

pub mod camp;
pub mod conds;
pub(crate) mod controls;
pub(crate) mod paths;
pub mod pipeline;
pub mod plugin;
pub mod request;
pub mod s3gen;
pub mod s3tok;
pub mod sidecar;
pub mod t3;
pub mod tokenizer;
pub mod ve;
pub mod vocoder;

pub(crate) mod convops;
pub(crate) mod ops;
pub(crate) mod prepare;

#[cfg(test)]
mod gate_tests;
#[cfg(test)]
mod harness;
#[cfg(test)]
mod smoke_help_tests;
#[cfg(test)]
mod smoke_tests;
#[cfg(test)]
mod test_conds;
#[cfg(test)]
mod test_tokenizer;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod vesim_tests;

pub use self::pipeline::{ChatterboxPaths, ChatterboxTtsEngine, TtsBackend};
pub use self::plugin::{chatterbox_control_specs, ChatterboxFamilyPlugin, CHATTERBOX_FAMILY_ID};
pub use self::request::TtsRequest;
pub use self::sidecar::{AudioArtifact, SidecarRecord};
