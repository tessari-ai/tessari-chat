//! FamilyPlugin adapter for Stable Audio 3 Small SFX.

use std::path::PathBuf;

use crate::contract::{ModelDescriptor, ModelFileSpec, RuntimeCapabilities};
use crate::error::{Error, Result};
use crate::registry::{FamilyPlugin, LoadContext, ModelInstance};

use super::instance::SfxInstance;

#[derive(Clone, Debug)]
pub struct SfxFamilyPlugin {
    pub(crate) desc: ModelDescriptor,
}

impl SfxFamilyPlugin {
    pub fn new() -> Result<Self> {
        Err(Error::validation("stub SfxFamilyPlugin::new"))
    }

    pub fn model_paths_from_files(&self, _files: &[ModelFileSpec]) -> Result<Vec<PathBuf>> {
        Ok(Vec::new())
    }
}

impl FamilyPlugin for SfxFamilyPlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(&self, _files: &[ModelFileSpec], ctx: &LoadContext) -> Result<Box<dyn ModelInstance>> {
        let caps = RuntimeCapabilities {
            available_tasks: self.desc.tasks.clone(),
            max_batch: 1,
            supports_cancel: true,
        };
        Ok(Box::new(SfxInstance::new_lazy(
            self.desc.family_id.clone(),
            caps,
            Vec::new(),
            ctx.device.clone(),
        )))
    }
}
