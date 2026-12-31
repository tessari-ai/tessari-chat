//! Declarative weight slots and file-bundle validation across model families.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// On-disk container format of a weight component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFormat {
    Gguf,
    Safetensors,
    TorchPt,
}

/// Semantic role a weight component plays inside a model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightRole {
    Denoiser,
    Vae,
    TextEncoder,
    VisionTower,
    VisionProjector,
    PlannerLm,
    AudioCodec,
    Vocoder,
    LoraAdapter,
    Tokenizer,
    Other,
}

/// Declarative requirement for one weight slot of a model family.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSlotSpec {
    pub key: String,
    pub role: WeightRole,
    pub required: bool,
    pub formats: Vec<WeightFormat>,
    pub min_files: u8,
    pub max_files: u8,
    pub description: String,
}

impl WeightSlotSpec {
    pub fn new(
        key: impl Into<String>,
        role: WeightRole,
        required: bool,
        formats: Vec<WeightFormat>,
    ) -> Self {
        let count = if required { 1 } else { 0 };
        Self {
            key: key.into(),
            role,
            required,
            formats,
            min_files: count,
            max_files: 1,
            description: String::new(),
        }
    }

    pub fn with_file_bounds(mut self, min_files: u8, max_files: u8) -> Self {
        self.min_files = min_files;
        self.max_files = max_files;
        self
    }
}

/// Concrete local weight file assigned to a declared slot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFileSpec {
    pub slot_key: String,
    pub path: PathBuf,
    pub expected_sha256: Option<String>,
    pub expected_bytes: Option<u64>,
}

impl ModelFileSpec {
    pub fn new(slot_key: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            slot_key: slot_key.into(),
            path: path.into(),
            expected_sha256: None,
            expected_bytes: None,
        }
    }
}

fn infer_format(path: &std::path::Path) -> Option<WeightFormat> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "gguf" => Some(WeightFormat::Gguf),
        "safetensors" => Some(WeightFormat::Safetensors),
        "pt" | "pth" => Some(WeightFormat::TorchPt),
        _ => None,
    }
}

/// Validate that slot definitions themselves are well-formed (unique keys, valid bounds).
pub fn validate_slots(slots: &[WeightSlotSpec]) -> Result<()> {
    use std::collections::BTreeSet;
    let mut seen = BTreeSet::new();
    for slot in slots {
        if slot.key.trim().is_empty() {
            return Err(Error::validation("weight slot key must not be empty"));
        }
        if !seen.insert(&slot.key) {
            return Err(Error::validation(format!(
                "duplicate weight slot key '{}'",
                slot.key
            )));
        }
        if slot.formats.is_empty() {
            return Err(Error::validation(format!(
                "slot '{}' has no accepted formats",
                slot.key
            )));
        }
        if slot.min_files > slot.max_files {
            return Err(Error::validation(format!(
                "slot '{}' min_files exceeds max_files",
                slot.key
            )));
        }
        if slot.required && slot.min_files == 0 {
            return Err(Error::validation(format!(
                "required slot '{}' must have min_files >= 1",
                slot.key
            )));
        }
    }
    Ok(())
}

/// Validate that a concrete file bundle satisfies slot requirements, allowed formats and counts.
pub fn validate_files_for_slots(slots: &[WeightSlotSpec], files: &[ModelFileSpec]) -> Result<()> {
    use std::collections::BTreeMap;
    validate_slots(slots)?;
    let by_key: BTreeMap<&str, &WeightSlotSpec> =
        slots.iter().map(|s| (s.key.as_str(), s)).collect();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for file in files {
        let spec = by_key
            .get(file.slot_key.as_str())
            .copied()
            .ok_or_else(|| Error::validation(format!("unknown weight slot '{}'", file.slot_key)))?;
        let fmt = infer_format(&file.path).ok_or_else(|| {
            Error::validation(format!(
                "cannot infer weight format from extension for file '{}' in slot '{}'",
                file.path.display(),
                file.slot_key
            ))
        })?;
        if !spec.formats.contains(&fmt) {
            return Err(Error::validation(format!(
                "slot '{}' does not allow file format {:?} ({})",
                file.slot_key,
                fmt,
                file.path.display()
            )));
        }
        if file.expected_bytes.is_some_and(|b| b == 0) {
            return Err(Error::validation(
                "expected_bytes must be positive when specified",
            ));
        }
        if let Some(sha) = &file.expected_sha256 {
            if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(Error::validation(
                    "expected_sha256 must be 64 hex characters",
                ));
            }
        }
        let entry = counts.entry(file.slot_key.as_str()).or_insert(0);
        *entry = entry
            .checked_add(1)
            .ok_or_else(|| Error::validation("file count overflow"))?;
    }
    for spec in slots {
        let n = counts.get(spec.key.as_str()).copied().unwrap_or(0);
        let min = usize::from(spec.min_files);
        let max = usize::from(spec.max_files);
        if n < min || n > max {
            return Err(Error::validation(format!(
                "slot '{}' expects {}..={} file(s), got {n}",
                spec.key, spec.min_files, spec.max_files
            )));
        }
    }
    Ok(())
}
