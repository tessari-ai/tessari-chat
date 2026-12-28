//! Curated specialized model pack catalog for `qwen4_fast` and `Basalt` download tabs.

use std::path::Component;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnginePackFile {
    pub relative_path: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnginePackSpec {
    pub pack_id: String,
    pub title: String,
    pub repo_id: String,
    /// Relative folder under the effective models root where all files of this pack land.
    pub dest_subdir: String,
    pub files: Vec<EnginePackFile>,
    pub about: String,
}

impl EnginePackSpec {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size_bytes).sum()
    }

    /// Pack root directory string (for `qwen4_fast` `--models-dir`).
    pub fn pack_root_subdir(&self) -> &str {
        &self.dest_subdir
    }
}

pub fn qwen4_fast_packs() -> Vec<EnginePackSpec> {
    let files = [
        ("iq3_xxs/qwen4_iq.q4iq", 15_040_642_368_u64),
        ("iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", 11_520_258_240),
        ("iq3_xxs/dflash2_q4.q4iq", 421_546_496),
        ("iq3_xxs/expert_profile_q4ep.bin", 40_964),
        ("tokenizer-compat/chat_template.jinja", 11_897),
        ("tokenizer-compat/merges.txt", 3_600_846),
        ("tokenizer-compat/tokenizer.json", 13_305_274),
        ("tokenizer-compat/tokenizer_config.json", 8_645),
        ("tokenizer-compat/vocab.json", 6_970_804),
    ]
    .into_iter()
    .map(|(rel, size_bytes)| EnginePackFile {
        relative_path: rel.to_string(),
        size_bytes,
    })
    .collect();
    vec![EnginePackSpec {
        pack_id: "Qwen4-35B-A3B-iq3_xxs".to_string(),
        title: "Qwen4 35B A3B - iq3_xxs (qwen4_fast Metal pack)".to_string(),
        repo_id: "chenwainuo/Qwen4-35B-A3B-qwen4_fast".to_string(),
        dest_subdir: "qwen4-fast/Qwen4-35B-A3B-iq3_xxs".to_string(),
        files,
        about: "Full Metal iq3_xxs pack: q4iq trunk, n-gram PLE GGUF, DFlash2 drafter, expert profile and tokenizer-compat. Text-only on Metal, single request.".to_string(),
    }]
}

pub fn basalt_packs() -> Vec<EnginePackSpec> {
    [
        (
            "Qwen4-35B-A3B-NVFP4",
            "Qwen4 35B A3B NVFP4 (Basalt)",
            "Qwen4-35B-A3B-NVFP4.basalt",
            34_384_266_513_u64,
            "NVFP4 single-file Basalt pack (Windows/Linux Blackwell only). Includes vision tower, MTP and DFlash2.",
        ),
        (
            "Qwen4-35B-A3B-MXFP8",
            "Qwen4 35B A3B MXFP8 (Basalt)",
            "Qwen4-35B-A3B-MXFP8.basalt",
            61_871_688_510,
            "Higher-precision MXFP8 single-file Basalt pack (Windows/Linux Blackwell only).",
        ),
    ]
    .into_iter()
    .map(|(id, title, file_name, size, about)| EnginePackSpec {
        pack_id: id.to_string(),
        title: title.to_string(),
        repo_id: "jesdga/Qwen4-35B-A3B-Basalt".to_string(),
        dest_subdir: format!("basalt/{id}"),
        files: vec![EnginePackFile {
            relative_path: file_name.to_string(),
            size_bytes: size,
        }],
        about: about.to_string(),
    })
    .collect()
}

/// Basalt packs must never be downloaded on OSes where Basalt cannot run (avoids 34-62 GB dead weight).
pub fn pack_download_allowed(is_basalt: bool, os: &str) -> bool {
    if is_basalt {
        matches!(os, "windows" | "linux")
    } else {
        true
    }
}

/// True when a relative subpath has only normal non-empty components (no `..`, no root/prefix).
pub fn is_safe_relative_subpath(path: &str) -> bool {
    !path.trim().is_empty()
        && !path.starts_with('/')
        && !path.contains('\\')
        && std::path::Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

pub fn filter_pack_specs<'a>(items: &'a [EnginePackSpec], query: &str) -> Vec<&'a EnginePackSpec> {
    let needle = query.trim().to_ascii_lowercase();
    items
        .iter()
        .filter(|p| {
            needle.is_empty()
                || p.title.to_ascii_lowercase().contains(&needle)
                || p.pack_id.to_ascii_lowercase().contains(&needle)
                || p.about.to_ascii_lowercase().contains(&needle)
                || p.repo_id.to_ascii_lowercase().contains(&needle)
        })
        .collect()
}

/// Ordered per-file download steps `(repo_id, relative_file, dest_subdir)` for one pack.
pub fn pack_download_steps(pack: &EnginePackSpec) -> Vec<(String, String, String)> {
    pack.files
        .iter()
        .map(|f| {
            (
                pack.repo_id.clone(),
                f.relative_path.clone(),
                pack.dest_subdir.clone(),
            )
        })
        .collect()
}

pub mod pending;

#[cfg(test)]
mod pending_tests;
#[cfg(test)]
mod tests;
