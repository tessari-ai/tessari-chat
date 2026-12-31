//! Model catalog descriptors, quantization variants and runtime capabilities.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::control::ControlSpec;
use super::ids::{FamilyId, Modality, TaskKind};
use super::weights::{validate_slots, WeightSlotSpec};

/// One downloadable or local quantization/package variant of a model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantSpec {
    pub id: String,
    pub label: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub download_repo: Option<String>,
    pub download_file: Option<String>,
}

/// Declarative rule mapping a task to slots required at runtime to serve it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotRequirementRule {
    pub task: TaskKind,
    pub required_slots: Vec<String>,
}

/// Runtime capabilities computed after inspecting actually loaded files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeCapabilities {
    pub available_tasks: Vec<TaskKind>,
    pub max_batch: u32,
    pub supports_cancel: bool,
}

impl RuntimeCapabilities {
    /// Filter candidate tasks by which weight slots are actually present (deterministic order preserved).
    pub fn from_slots(
        candidates: &[TaskKind],
        present_slots: &[String],
        rules: &[SlotRequirementRule],
        max_batch: u32,
        supports_cancel: bool,
    ) -> Self {
        let available_tasks = candidates
            .iter()
            .copied()
            .filter(|task| {
                rules.iter().filter(|r| r.task == *task).all(|rule| {
                    rule.required_slots
                        .iter()
                        .all(|slot| present_slots.iter().any(|p| p == slot))
                })
            })
            .collect();
        Self {
            available_tasks,
            max_batch,
            supports_cancel,
        }
    }
}

/// Full metadata for a catalog model entry consumed by host and UI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub family_id: FamilyId,
    pub model_id: String,
    pub display_name: String,
    pub description: String,
    pub modality: Modality,
    pub tasks: Vec<TaskKind>,
    pub slots: Vec<WeightSlotSpec>,
    pub rules: Vec<SlotRequirementRule>,
    pub controls: Vec<ControlSpec>,
    pub quants: Vec<QuantSpec>,
    pub default_quant_id: Option<String>,
    pub license: String,
    pub attribution: String,
    pub is_community_user_import: bool,
}

impl ModelDescriptor {
    /// Validate descriptor self-consistency (slots, controls, quant default, task modality).
    pub fn validate(&self) -> Result<()> {
        use std::collections::BTreeSet;
        if self.model_id.trim().is_empty()
            || self.display_name.trim().is_empty()
            || self.license.trim().is_empty()
        {
            return Err(Error::validation(
                "model_id, display_name and license must be non-empty",
            ));
        }
        if self.tasks.is_empty() {
            return Err(Error::validation(
                "model descriptor must declare at least one task",
            ));
        }
        let mut seen_tasks = BTreeSet::new();
        for task in &self.tasks {
            if task.modality() != self.modality {
                return Err(Error::validation(
                    "task modality does not match descriptor modality",
                ));
            }
            if !seen_tasks.insert(*task) {
                return Err(Error::validation("duplicate task in descriptor tasks"));
            }
        }
        validate_slots(&self.slots)?;
        for rule in &self.rules {
            if !self.tasks.contains(&rule.task) {
                return Err(Error::validation(
                    "slot requirement rule references a task not in descriptor tasks",
                ));
            }
            for key in &rule.required_slots {
                if !self.slots.iter().any(|s| &s.key == key) {
                    return Err(Error::validation(format!(
                        "rule required slot '{key}' is not declared in descriptor slots"
                    )));
                }
            }
        }
        let mut seen_controls = BTreeSet::new();
        for c in &self.controls {
            c.validate()?;
            if !seen_controls.insert(&c.key) {
                return Err(Error::validation("duplicate control key in descriptor"));
            }
        }
        let mut seen_quants = BTreeSet::new();
        for q in &self.quants {
            if q.id.is_empty() || !seen_quants.insert(&q.id) {
                return Err(Error::validation("quant ids must be non-empty and unique"));
            }
        }
        if self.quants.is_empty() {
            if self.default_quant_id.is_some() {
                return Err(Error::validation(
                    "default_quant_id must be None when quants list is empty",
                ));
            }
        } else {
            let def = self.default_quant_id.as_ref().ok_or_else(|| {
                Error::validation("default_quant_id required when quants are present")
            })?;
            if !seen_quants.contains(def) {
                return Err(Error::validation(
                    "default_quant_id must reference an existing quant id",
                ));
            }
        }
        Ok(())
    }

    /// Test-only minimal descriptor helper.
    #[cfg(test)]
    pub fn minimal_for_test(family_id: FamilyId, modality: Modality, tasks: Vec<TaskKind>) -> Self {
        Self {
            family_id,
            model_id: "test-model".into(),
            display_name: "Test model".into(),
            description: "test".into(),
            modality,
            tasks,
            slots: vec![],
            rules: vec![],
            controls: vec![],
            quants: vec![],
            default_quant_id: None,
            license: "test-license".into(),
            attribution: "test".into(),
            is_community_user_import: false,
        }
    }
}
