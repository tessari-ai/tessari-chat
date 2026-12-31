//! Component kinds inside model pipelines and their resident byte footprints.

use serde::{Deserialize, Serialize};

/// Hardware/phase component that occupies RAM while loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentKind {
    TextEncoder,
    VisionTower,
    PlannerLm,
    Denoiser,
    VaeEncoder,
    VaeDecoder,
    AudioCodec,
    Vocoder,
}

/// Component paired with its resident footprint in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentSpec {
    pub kind: ComponentKind,
    pub bytes: u64,
}

impl ComponentSpec {
    pub fn new(kind: ComponentKind, bytes: u64) -> Self {
        Self { kind, bytes }
    }
}
