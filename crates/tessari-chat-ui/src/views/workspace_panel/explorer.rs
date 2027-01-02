//! Workspace explorer path safety, listing and file kind classification.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileViewKind {
    Code,
    Image,
    Video,
    Audio,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplorerEntry {
    pub name: String,
    pub rel: String,
    pub is_dir: bool,
    pub selector: String,
}

/// Deterministic selector string shared by rendered rows and tests.
pub fn entry_selector(rel: &str) -> String {
    let mut clean = String::new();
    for ch in rel.chars() {
        if ch.is_ascii_alphanumeric() {
            clean.push(ch.to_ascii_lowercase());
        } else if !clean.ends_with('-') {
            clean.push('-');
        }
    }
    let trimmed = clean.trim_matches('-').to_string();
    format!("ws-entry-{trimmed}")
}

fn canonical_dir(root: &Path) -> Result<PathBuf, String> {
    let canon = root
        .canonicalize()
        .map_err(|e| format!("workspace root unavailable: {e}"))?;
    if canon.is_dir() {
        Ok(canon)
    } else {
        Err("workspace root is not a directory".to_string())
    }
}

/// Resolves a regular file strictly inside canonical root (rejects `..` and symlink escapes).
pub fn resolve_inside_root(root: &Path, target: &Path) -> Result<PathBuf, String> {
    let root_c = canonical_dir(root)?;
    let cand = if target.is_absolute() {
        target.to_path_buf()
    } else {
        root_c.join(target)
    };
    let canon = cand
        .canonicalize()
        .map_err(|e| format!("path unavailable: {e}"))?;
    if !canon.starts_with(&root_c) {
        return Err("path escapes workspace root".to_string());
    }
    if !canon.is_file() {
        return Err("target is not a regular file".to_string());
    }
    Ok(canon)
}

/// Lists bounded directory entries inside root (dirs first, `.git` skipped, max 200 entries).
pub fn list_dir_safe(root: &Path, rel_dir: &str) -> Result<Vec<ExplorerEntry>, String> {
    let root_c = canonical_dir(root)?;
    let dir_c = if rel_dir.trim().is_empty() {
        root_c.clone()
    } else {
        root_c
            .join(rel_dir)
            .canonicalize()
            .map_err(|e| format!("directory unavailable: {e}"))?
    };
    if !dir_c.starts_with(&root_c) || !dir_c.is_dir() {
        return Err("directory escapes workspace root".to_string());
    }
    let rd = std::fs::read_dir(&dir_c).map_err(|e| format!("cannot read directory: {e}"))?;
    let mut entries = Vec::new();
    for item in rd.take(512) {
        let Ok(de) = item else { continue };
        let name = de.file_name().to_string_lossy().to_string();
        if name == ".git" {
            continue;
        }
        let p = de.path();
        let is_dir = p.is_dir();
        let rel = p
            .strip_prefix(&root_c)
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| name.clone());
        let selector = entry_selector(&rel);
        entries.push(ExplorerEntry {
            name,
            rel,
            is_dir,
            selector,
        });
    }
    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    entries.truncate(200);
    Ok(entries)
}

pub fn kind_for_path(path: &Path) -> FileViewKind {
    let ext = path
        .extension()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "rs" | "py" | "md" | "txt" | "toml" | "json" | "js" | "ts" | "tsx" | "html" | "css"
        | "sh" | "c" | "cpp" | "h" | "go" | "yaml" | "yml" => FileViewKind::Code,
        "png" | "jpg" | "jpeg" | "webp" | "gif" => FileViewKind::Image,
        "mp4" | "mov" | "m4v" | "webm" => FileViewKind::Video,
        "mp3" | "wav" | "m4a" | "ogg" | "flac" => FileViewKind::Audio,
        _ => FileViewKind::Other,
    }
}
