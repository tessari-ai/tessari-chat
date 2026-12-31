//! Declarative catalog descriptors for Qwen3-TTS CustomVoice, Base and VoiceDesign.

use crate::contract::ModelDescriptor;
use crate::error::{Error, Result};

pub const QWEN3_CUSTOMVOICE_FAMILY_ID: &str = "qwen3-tts-customvoice";
pub const QWEN3_BASE_FAMILY_ID: &str = "qwen3-tts-base";
pub const QWEN3_VD_FAMILY_ID: &str = "qwen3-tts-voicedesign";

pub fn normalize_speaker(_raw: &str) -> Result<String> {
    Err(Error::validation("stub normalize_speaker"))
}

pub fn qwen3_customvoice_descriptor() -> Result<ModelDescriptor> {
    Err(Error::validation("stub qwen3_customvoice_descriptor"))
}

pub fn qwen3_base_descriptor() -> Result<ModelDescriptor> {
    Err(Error::validation("stub qwen3_base_descriptor"))
}

pub fn qwen3_voicedesign_descriptor() -> Result<ModelDescriptor> {
    Err(Error::validation("stub qwen3_voicedesign_descriptor"))
}
