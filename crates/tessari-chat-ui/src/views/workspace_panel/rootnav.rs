//! Pure root and relative-directory navigation helpers for workspace explorer.

use std::path::{Path, PathBuf};

use super::explorer::list_dir_safe;

fn valid_non_root_dir(p: &Path) -> bool {
    p.is_absolute() && p != Path::new("/") && p.is_dir()
}

fn canon_dir(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

fn non_root_str(s: &str) -> Option<PathBuf> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let p = PathBuf::from(t);
    if valid_non_root_dir(&p) {
        Some(canon_dir(&p))
    } else {
        None
    }
}

/// Resolves explorer base root: override (non-/) -> chat working_dir -> project default -> non-/ cwd -> home -> temp_dir.
pub(crate) fn resolve_explorer_base_root(
    root_override: Option<&Path>,
    chat_working_dir: Option<&str>,
    project_default_dir: Option<&str>,
    process_cwd: Option<&Path>,
    home_dir: Option<&Path>,
) -> PathBuf {
    if let Some(ov) = root_override {
        if valid_non_root_dir(ov) {
            return canon_dir(ov);
        }
    }
    for cand in [chat_working_dir, project_default_dir] {
        if let Some(s) = cand.and_then(non_root_str) {
            return s;
        }
    }
    if let Some(cwd) = process_cwd.filter(|p| valid_non_root_dir(p)) {
        return canon_dir(cwd);
    }
    if let Some(h) = home_dir.filter(|p| valid_non_root_dir(p)) {
        return canon_dir(h);
    }
    let tmp = std::env::temp_dir();
    if tmp != Path::new("/") && tmp.is_dir() {
        return canon_dir(&tmp);
    }
    canon_dir(&tmp)
}

/// Enters a folder given `list_dir_safe` relative path (enforces canonical containment and `is_dir`).
pub(crate) fn enter_folder_rel(base_root: &Path, candidate_rel: &str) -> Result<String, String> {
    if Path::new(candidate_rel).is_absolute() {
        return Err("directory escapes workspace root".to_string());
    }
    list_dir_safe(base_root, candidate_rel).map(|_| {
        Path::new(candidate_rel)
            .to_string_lossy()
            .replace('\\', "/")
            .trim_matches('/')
            .to_string()
    })
}

/// Moves one folder up within `base_root`, clamped at root relative `""`.
pub(crate) fn up_folder_rel(base_root: &Path, current_rel: &str) -> String {
    let next = Path::new(current_rel)
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default()
        .trim_matches('/')
        .to_string();
    if next.is_empty() {
        return String::new();
    }
    if list_dir_safe(base_root, &next).is_ok() {
        next
    } else {
        String::new()
    }
}
