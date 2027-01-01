//! FamilyPlugin adapter for Stable Audio 3 Small SFX.

use std::path::PathBuf;

use crate::contract::{
    validate_files_for_slots, ModelDescriptor, ModelFileSpec, RuntimeCapabilities,
};
use crate::error::{Error, Result};
use crate::registry::{FamilyPlugin, LoadContext, ModelInstance};

use super::instance::SfxInstance;

#[derive(Clone, Debug)]
/// `FamilyPlugin` adapter exposing the SFX catalog descriptor and lazy loader.
pub struct SfxFamilyPlugin {
    pub(crate) desc: ModelDescriptor,
}

impl SfxFamilyPlugin {
    /// Constructs a validated plugin handle without reading model weights.
    pub fn new() -> Result<Self> {
        let desc = super::descriptor::sfx_descriptor()?;
        Ok(Self { desc })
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
            return Err(Error::validation("required model GGUF slot missing"));
        }
        Ok(paths)
    }
}

impl FamilyPlugin for SfxFamilyPlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(&self, files: &[ModelFileSpec], ctx: &LoadContext) -> Result<Box<dyn ModelInstance>> {
        let paths = self.model_paths_from_files(files)?;
        let caps = RuntimeCapabilities {
            available_tasks: self.desc.tasks.clone(),
            max_batch: 1,
            supports_cancel: true,
        };
        Ok(Box::new(SfxInstance::new_lazy(
            self.desc.family_id.clone(),
            caps,
            paths,
            ctx.device.clone(),
        )))
    }
}
