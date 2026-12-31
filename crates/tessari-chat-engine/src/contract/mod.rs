//! Public engine contracts shared across families, host worker and UI.

pub mod artifact;
pub mod control;
pub mod descriptor;
pub mod ids;
pub mod params;
pub mod weights;

pub use artifact::{Artifact, ArtifactKind, ItemFailure, MediaMeta, RunOutcome};
pub use control::{ControlGroup, ControlSpec, ControlType, EnumOption, InputRole};
pub use descriptor::{ModelDescriptor, QuantSpec, RuntimeCapabilities, SlotRequirementRule};
pub use ids::{FamilyId, Modality, TaskKind};
pub use params::{
    ImageParams, JobPayload, JobRequest, MusicParams, SfxParams, SpeechParams, VideoParams,
};
pub use weights::{
    validate_files_for_slots, validate_slots, ModelFileSpec, WeightFormat, WeightRole,
    WeightSlotSpec,
};

#[cfg(test)]
mod test_params;

#[cfg(test)]
mod test_control;
#[cfg(test)]
mod test_descriptor;
#[cfg(test)]
mod test_weights;
