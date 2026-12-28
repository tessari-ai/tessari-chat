//! Shared atomic `current` symlink publication and version-tag validation for managed engines.

use std::path::{Path, PathBuf};

pub(crate) fn valid_release_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag.len() <= 64
        && !tag.contains("..")
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

pub(crate) fn installed_version_symlink(current_dir: &Path) -> Option<String> {
    std::fs::read_link(current_dir)
        .ok()
        .and_then(|t| t.file_name().map(|s| s.to_string_lossy().into_owned()))
        .filter(|v| valid_release_tag(v))
}

/// Swaps `current_link` to point at `target_dir` atomically via a temp symlink + rename.
/// On failure removes the temp symlink and leaves the previous `current` untouched.
pub(crate) fn swap_current_symlink(
    target_dir: &Path,
    current_link: &Path,
    work_id: u64,
) -> Result<(), String> {
    let parent = current_link
        .parent()
        .ok_or_else(|| format!("current link {} has no parent", current_link.display()))?;
    let tmp = parent.join(format!(".current-next-{}-{work_id}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    create_dir_symlink(target_dir, &tmp)
        .map_err(|e| format!("create temp current symlink {}: {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, current_link) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("atomic current symlink swap: {e}"));
    }
    Ok(())
}

#[cfg(unix)]
fn create_dir_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(windows)]
fn create_dir_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_dir(target, link)
}

/// Moves `incoming_root` to `versions_dir/<version>` (backing up same-version dir into `backup_dir`).
/// Returns `(published_path, backup_path_for_restore_on_error)`.
pub(crate) fn stage_version_dir(
    incoming_root: &Path,
    versions_dir: &Path,
    version: &str,
    backup_dir: &Path,
) -> Result<(PathBuf, bool), String> {
    if !valid_release_tag(version) {
        return Err(format!("invalid release tag '{version}'"));
    }
    std::fs::create_dir_all(versions_dir)
        .map_err(|e| format!("create versions dir {}: {e}", versions_dir.display()))?;
    let dest = versions_dir.join(version);
    let had_existing = dest.exists();
    if had_existing {
        std::fs::rename(&dest, backup_dir)
            .map_err(|e| format!("backup previous version dir: {e}"))?;
    }
    if let Err(e) = std::fs::rename(incoming_root, &dest) {
        if had_existing {
            let _ = std::fs::rename(backup_dir, &dest);
        }
        return Err(format!("publish version dir {}: {e}", dest.display()));
    }
    Ok((dest, had_existing))
}

/// Restores a previous same-version directory when a post-publish step fails.
pub(crate) fn rollback_version_dir(dest: &Path, backup_dir: &Path, had_existing: bool) {
    if had_existing {
        let _ = std::fs::remove_dir_all(dest);
        let _ = std::fs::rename(backup_dir, dest);
    }
}
