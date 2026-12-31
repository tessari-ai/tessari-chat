//! FamilyPlugin adapter for Qwen3-TTS CustomVoice, Base and VoiceDesign presets.

use std::path::PathBuf;

use crate::contract::{ModelDescriptor, ModelFileSpec, RuntimeCapabilities};
use crate::error::{Error, Result};
use crate::registry::{FamilyPlugin, LoadContext, ModelInstance};

use super::config::TtsModelType;
use super::instance::Qwen3Instance;

#[derive(Clone, Debug)]
pub struct Qwen3FamilyPlugin {
    pub(crate) desc: ModelDescriptor,
    pub(crate) variant: TtsModelType,
}

impl Qwen3FamilyPlugin {
    pub fn custom_voice() -> Result<Self> {
        Err(Error::validation("stub Qwen3FamilyPlugin::custom_voice"))
    }

    pub fn base() -> Result<Self> {
        Err(Error::validation("stub Qwen3FamilyPlugin::base"))
    }

    pub fn voice_design() -> Result<Self> {
        Err(Error::validation("stub Qwen3FamilyPlugin::voice_design"))
    }

    pub fn model_paths_from_files(&self, _files: &[ModelFileSpec]) -> Result<Vec<PathBuf>> {
        Ok(Vec::new())
    }
}

impl FamilyPlugin for Qwen3FamilyPlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(&self, _files: &[ModelFileSpec], ctx: &LoadContext) -> Result<Box<dyn ModelInstance>> {
        let caps = RuntimeCapabilities {
            available_tasks: self.desc.tasks.clone(),
            max_batch: 1,
            supports_cancel: true,
        };
        let path = PathBuf::from("model.gguf");
        Ok(Box::new(Qwen3Instance::new_lazy(
            self.desc.family_id.clone(),
            caps,
            path,
            self.variant,
            ctx.device.clone(),
        )))
    }
}
