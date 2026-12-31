//! Deterministic `BTreeMap`-backed registry of model family plugins.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::contract::{FamilyId, Modality, ModelDescriptor, TaskKind};
use crate::error::{Error, Result};

use super::family::FamilyPlugin;

/// Registry of installed model family plugins; iteration order sorted by `FamilyId`.
#[derive(Default)]
pub struct FamilyRegistry {
    plugins: BTreeMap<FamilyId, Arc<dyn FamilyPlugin>>,
}

impl FamilyRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register plugin after validating its descriptor; rejects duplicate family ids with `Error::Conflict`.
    pub fn register(&mut self, plugin: Arc<dyn FamilyPlugin>) -> Result<()> {
        plugin.descriptor().validate()?;
        let id = plugin.descriptor().family_id.clone();
        if self.plugins.contains_key(&id) {
            return Err(Error::conflict(format!(
                "family '{id}' is already registered"
            )));
        }
        self.plugins.insert(id, plugin);
        Ok(())
    }

    pub fn get(&self, id: &FamilyId) -> Option<Arc<dyn FamilyPlugin>> {
        self.plugins.get(id).cloned()
    }

    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    /// Sorted list of all registered model descriptors.
    pub fn list_descriptors(&self) -> Vec<ModelDescriptor> {
        self.plugins
            .values()
            .map(|p| p.descriptor().clone())
            .collect()
    }

    /// Sorted descriptors belonging to one studio modality.
    pub fn for_modality(&self, modality: Modality) -> Vec<ModelDescriptor> {
        self.plugins
            .values()
            .map(|p| p.descriptor())
            .filter(|d| d.modality == modality)
            .cloned()
            .collect()
    }

    /// Sorted descriptors offering a specific task kind.
    pub fn supporting_task(&self, task: TaskKind) -> Vec<ModelDescriptor> {
        self.plugins
            .values()
            .map(|p| p.descriptor())
            .filter(|d| d.tasks.contains(&task))
            .cloned()
            .collect()
    }
}
