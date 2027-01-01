//! FamilyPlugin adapter for Qwen3-TTS CustomVoice, Base and VoiceDesign presets.

use std::path::PathBuf;

use crate::contract::{
    validate_files_for_slots, ModelDescriptor, ModelFileSpec, RuntimeCapabilities,
};
use crate::error::{Error, Result};
use crate::registry::{FamilyPlugin, LoadContext, ModelInstance};

use super::config::TtsModelType;
use super::descriptor::{
    qwen3_base_descriptor, qwen3_customvoice_descriptor, qwen3_voicedesign_descriptor,
};
use super::instance::Qwen3Instance;

#[derive(Clone, Debug)]
/// `FamilyPlugin` adapter for one Qwen3-TTS preset variant.
pub struct Qwen3FamilyPlugin {
    pub(crate) desc: ModelDescriptor,
    pub(crate) variant: TtsModelType,
}

impl Qwen3FamilyPlugin {
    /// Constructs the CustomVoice family plugin with a validated descriptor.
    pub fn custom_voice() -> Result<Self> {
        Ok(Self {
            desc: qwen3_customvoice_descriptor()?,
            variant: TtsModelType::CustomVoice,
        })
    }

    /// Constructs the Base family plugin with a validated descriptor.
    pub fn base() -> Result<Self> {
        Ok(Self {
            desc: qwen3_base_descriptor()?,
            variant: TtsModelType::Base,
        })
    }

    /// Constructs the VoiceDesign family plugin with a validated descriptor.
    pub fn voice_design() -> Result<Self> {
        Ok(Self {
            desc: qwen3_voicedesign_descriptor()?,
            variant: TtsModelType::VoiceDesign,
        })
    }

    /// Pure slot/format validation and path extraction — performs zero file I/O.
    pub fn model_paths_from_files(&self, files: &[ModelFileSpec]) -> Result<Vec<PathBuf>> {
        validate_files_for_slots(&self.desc.slots, files)?;
        let paths: Vec<PathBuf> = files
            .iter()
            .filter(|f| f.slot_key == "model")
            .map(|f| f.path.clone())
            .collect();
        if paths.is_empty() {
            return Err(Error::validation("required Qwen3 model GGUF slot missing"));
        }
        Ok(paths)
    }
}

impl FamilyPlugin for Qwen3FamilyPlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(&self, files: &[ModelFileSpec], ctx: &LoadContext) -> Result<Box<dyn ModelInstance>> {
        let paths = self.model_paths_from_files(files)?;
        let gguf_path = paths
            .first()
            .cloned()
            .ok_or_else(|| Error::validation("Qwen3 model path missing after slot validation"))?;
        let caps = RuntimeCapabilities {
            available_tasks: self.desc.tasks.clone(),
            max_batch: 1,
            supports_cancel: true,
        };
        Ok(Box::new(Qwen3Instance::new_lazy(
            self.desc.family_id.clone(),
            caps,
            gguf_path,
            self.variant,
            ctx.device.clone(),
        )))
    }
}
