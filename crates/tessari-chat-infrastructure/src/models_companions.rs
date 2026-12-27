//! Companion weight files (vision projectors `mmproj`, draft layers, Strata sidecars)
//! that belong to a main model rather than being standalone models of their own.

use std::path::{Path, PathBuf};

use crate::engines::strata_models::is_strata_sidecar;

/// One companion file installed alongside a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompanionFile {
    /// Human-readable role label.
    pub role: &'static str,
    /// File name on disk.
    pub file_name: String,
    /// File size in bytes.
    pub size_bytes: u64,
}

/// True when a file name names a vision projector (`mmproj` anywhere in the name).
pub fn is_mmproj_file_name(file_name: &str) -> bool {
    file_name.to_ascii_lowercase().contains("mmproj")
}

fn is_mtp_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.starts_with("mtp-")
        || low.starts_with("mtp_")
        || (name.ends_with(".strata") && (name.contains("-MTP.") || low.contains("-mtp.strata")))
}

fn is_draft_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    is_mtp_name(name)
        || low == "mtp.safetensors"
        || low == "dflash2.safetensors"
        || low.starts_with("dflash-")
}

fn is_companion_weight_ext(file_name: &str) -> bool {
    Path::new(file_name).extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("gguf")
            || ext.eq_ignore_ascii_case("safetensors")
            || ext.eq_ignore_ascii_case("strata")
    })
}

/// True when a weight file is a companion of a model, never a standalone model row.
pub fn is_companion_weight_name(file_name: &str) -> bool {
    is_companion_weight_ext(file_name)
        && (is_mmproj_file_name(file_name)
            || is_draft_name(file_name)
            || is_strata_sidecar(file_name))
}

/// Short role label for a companion file name.
pub fn role_label_for_companion(file_name: &str) -> &'static str {
    let low = file_name.to_ascii_lowercase();
    if low.contains("mmproj") {
        "Image reader (mmproj)"
    } else if is_mtp_name(file_name) || low == "mtp.safetensors" {
        "Draft model (MTP)"
    } else if is_draft_name(file_name) {
        "Draft model"
    } else if low.contains("vision") {
        "Vision model"
    } else if low.contains("-ple-") {
        "Per-layer embeddings (PLE)"
    } else if low.ends_with("-loop.safetensors") {
        "Loop layer"
    } else {
        "Companion file"
    }
}

fn companion_from_path(path: &Path) -> Option<CompanionFile> {
    let file_name = path.file_name()?.to_string_lossy().into_owned();
    if !is_companion_weight_name(&file_name) {
        return None;
    }
    let size_bytes = path.metadata().map(|m| m.len()).unwrap_or(0);
    Some(CompanionFile {
        role: role_label_for_companion(&file_name),
        file_name,
        size_bytes,
    })
}

fn collect_companions_recursive(dir: &Path, depth: usize, out: &mut Vec<CompanionFile>) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_companions_recursive(&path, depth.saturating_sub(1), out);
        } else if let Some(comp) = companion_from_path(&path) {
            out.push(comp);
        }
    }
}

/// Lists companion files installed with `path` (for a model file: its sibling
/// companion files; for a grouped model folder: companion files inside it).
pub fn companions_for_entry(path: &Path) -> Vec<CompanionFile> {
    let mut out = Vec::new();
    if path.is_dir() {
        collect_companions_recursive(path, 4, &mut out);
    } else if let Some(parent) = path.parent() {
        if let Ok(entries) = std::fs::read_dir(parent) {
            for entry in entries.flatten() {
                let candidate = entry.path();
                if candidate != path {
                    if let Some(comp) = companion_from_path(&candidate) {
                        out.push(comp);
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    out
}

/// Finds a sibling `mmproj` GGUF file for a GGUF model file, when present.
pub fn companion_mmproj_for(model_path: &Path) -> Option<PathBuf> {
    let parent = model_path.parent()?;
    let entries = std::fs::read_dir(parent).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p != model_path
                && p.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(is_mmproj_file_name)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

/// True for internal Strata Metal runtime files (`metal/<build>/...` beside a
/// `profile.bin`), which are parts of a Strata install, never llama.cpp models.
pub fn is_strata_metal_runtime_file(path: &Path) -> bool {
    for ancestor in path.ancestors().take(5).skip(1) {
        if ancestor
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("metal"))
        {
            if let Ok(children) = std::fs::read_dir(ancestor) {
                if children
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .any(|d| d.join("profile.bin").is_file())
                {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
#[path = "models_companions_tests.rs"]
mod tests;
