//! Read-only, symlink-safe local media weight folder discovery (separate from chat model scanning).

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalCandidateKind {
    GgufWeights,
    SafetensorsWeights,
    LoraAdapter,
    OtherMediaWeight,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalModelCandidate {
    pub path: PathBuf,
    pub bytes: u64,
    pub kind: LocalCandidateKind,
    pub matched_family_id: Option<String>,
}

const KNOWN_MEDIA_PATTERNS: &[(&str, &str)] = &[
    ("qwen3-tts-12hz-1.7b-customvoice", "qwen3-tts-customvoice"),
    ("qwen3-tts-12hz-1.7b-base", "qwen3-tts-base"),
    ("qwen3-tts-12hz-1.7b-voicedesign", "qwen3-tts-voicedesign"),
    ("stable-audio-3-small-sfx", "stable-audio-sfx"),
    ("qwen-image", "qwen-image-2.1"),
    ("wan2.1", "wan-2.1"),
    ("wan-2.1", "wan-2.1"),
    ("chatterbox", "chatterbox"),
    ("ace-step", "ace-step"),
];

pub fn match_known_media_file(file_name: &str) -> Option<&'static str> {
    let low = file_name.to_ascii_lowercase();
    KNOWN_MEDIA_PATTERNS
        .iter()
        .find(|(pat, _)| low.contains(pat))
        .map(|(_, fid)| *fid)
}

fn is_weight_file_name(low_name: &str) -> bool {
    low_name.ends_with(".gguf") || low_name.ends_with(".safetensors")
}

fn classify_kind(low_name: &str) -> LocalCandidateKind {
    if low_name.contains("lora") {
        LocalCandidateKind::LoraAdapter
    } else if low_name.ends_with(".gguf") {
        LocalCandidateKind::GgufWeights
    } else {
        LocalCandidateKind::SafetensorsWeights
    }
}

fn walk_dir(
    dir: &Path,
    level: usize,
    max_depth: usize,
    out: &mut Vec<LocalModelCandidate>,
) -> Result<()> {
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(Error::validation(format!(
                "media discovery read_dir failed on {}: {e}",
                dir.display()
            )))
        }
    };
    for entry in rd {
        let entry =
            entry.map_err(|e| Error::validation(format!("media discovery entry error: {e}")))?;
        // DirEntry::file_type does not follow symlinks; skip all symlinks explicitly so neither files nor dirs are traversed outside root.
        let ft = entry
            .file_type()
            .map_err(|e| Error::validation(format!("file_type failed: {e}")))?;
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            if level < max_depth {
                walk_dir(&path, level.saturating_add(1), max_depth, out)?;
            }
            continue;
        }
        if !ft.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let low = name.to_ascii_lowercase();
        if !is_weight_file_name(&low) {
            continue;
        }
        let meta = entry.metadata().map_err(|e| {
            Error::validation(format!("metadata failed on {}: {e}", path.display()))
        })?;
        out.push(LocalModelCandidate {
            path,
            bytes: meta.len(),
            kind: classify_kind(&low),
            matched_family_id: match_known_media_file(&name).map(str::to_string),
        });
    }
    Ok(())
}

pub fn scan_media_weights_dir(root: &Path, max_depth: usize) -> Result<Vec<LocalModelCandidate>> {
    let mut out = Vec::new();
    walk_dir(root, 0, max_depth, &mut out)?;
    out.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    fn temp_root(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("w009-disc-{tag}-{}", uuid::Uuid::new_v4()))
    }

    #[test]
    fn known_media_patterns_match_and_chat_llm_names_do_not() {
        assert_eq!(
            match_known_media_file("qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"),
            Some("qwen3-tts-customvoice")
        );
        assert_eq!(
            match_known_media_file("stable-audio-3-small-sfx-q8_0.gguf"),
            Some("stable-audio-sfx")
        );
        assert_eq!(
            match_known_media_file("llama-3-8b-instruct-q4_k_m.gguf"),
            None
        );
        assert_eq!(
            match_known_media_file("Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
            None
        );
        assert_eq!(match_known_media_file("notes.txt"), None);
    }

    #[cfg(unix)]
    #[test]
    fn scanner_skips_symlinked_dirs_and_files_and_limits_depth(
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let root = temp_root("scan");
        let outside = temp_root("outside-secret");
        fs::create_dir_all(root.join("real/nested"))?;
        fs::create_dir_all(&outside)?;
        fs::write(
            root.join("real/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"),
            b"ggufdata",
        )?;
        fs::write(
            root.join("real/nested/stable-audio-3-small-sfx-q8_0.gguf"),
            b"sfx",
        )?;
        fs::write(
            outside.join("stable-audio-3-small-sfx-leaked.gguf"),
            b"secret",
        )?;
        symlink(&outside, root.join("linked_dir"))?;
        symlink(
            outside.join("stable-audio-3-small-sfx-leaked.gguf"),
            root.join("linked_file.gguf"),
        )?;

        let found = scan_media_weights_dir(&root, 3)?;
        assert_eq!(found.len(), 2, "expected only 2 real files, got {found:?}");
        assert!(found
            .iter()
            .all(|c| !c.path.to_string_lossy().contains("leaked")));

        let shallow = scan_media_weights_dir(&root, 1)?;
        assert_eq!(
            shallow.len(),
            1,
            "depth=1 includes root/real files only: {shallow:?}"
        );
        assert!(scan_media_weights_dir(&root.join("does-not-exist"), 3)?.is_empty());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
        Ok(())
    }
}
