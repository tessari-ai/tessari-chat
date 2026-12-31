//! Declarative catalog descriptor for Stable Audio 3 Small SFX.

use crate::contract::ModelDescriptor;
use crate::error::{Error, Result};

pub const SFX_FAMILY_ID: &str = "stable-audio-sfx";

pub fn sfx_descriptor() -> Result<ModelDescriptor> {
    Err(Error::validation("stub sfx_descriptor"))
}
