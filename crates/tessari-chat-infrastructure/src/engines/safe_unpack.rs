//! Full-tree archive unpacking with zip-slip, symlink and hardlink refusal.

use std::path::{Component, Path, PathBuf};

const MAX_UNPACK_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[cfg(test)]
#[path = "safe_unpack_tests.rs"]
mod safe_unpack_tests;

fn safe_components(rel: &Path) -> bool {
    !rel.as_os_str().is_empty()
        && rel
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

/// Extracts a `.zip`, `.tar.gz` or `.tar` archive into `dest_dir` (created if missing)
/// rejecting absolute paths, `..` components, symlinks and hardlinks. Returns `dest_dir`.
pub fn unpack_full_archive(archive: &Path, dest_dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("create unpack dir {}: {e}", dest_dir.display()))?;
    let name = archive.to_string_lossy().to_ascii_lowercase();
    if name.ends_with(".zip") {
        unpack_zip(archive, dest_dir)?;
    } else {
        unpack_tar(
            archive,
            dest_dir,
            name.ends_with(".gz") || name.ends_with(".tgz"),
        )?;
    }
    Ok(dest_dir.to_path_buf())
}

fn unpack_zip(archive: &Path, dest_dir: &Path) -> Result<(), String> {
    let file =
        std::fs::File::open(archive).map_err(|e| format!("open zip {}: {e}", archive.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("read zip archive: {e}"))?;
    let mut total: u64 = 0;
    for idx in 0..zip.len() {
        let mut entry = zip
            .by_index(idx)
            .map_err(|e| format!("read zip entry {idx}: {e}"))?;
        if entry.is_symlink() {
            return Err(format!(
                "archive symlink entry not allowed: {}",
                entry.name()
            ));
        }
        let rel = entry
            .enclosed_name()
            .ok_or_else(|| format!("archive entry escapes destination: {}", entry.name()))?;
        if !safe_components(&rel) {
            return Err(format!(
                "unsafe archive entry path escapes destination: {}",
                entry.name()
            ));
        }
        let target = dest_dir.join(&rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&target)
                .map_err(|e| format!("create dir {}: {e}", target.display()))?;
            continue;
        }
        total = total
            .checked_add(entry.size())
            .ok_or_else(|| "archive size overflow".to_string())?;
        if total > MAX_UNPACK_BYTES {
            return Err("archive uncompressed size exceeds safety cap".to_string());
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        let mut out = std::fs::File::create(&target)
            .map_err(|e| format!("create {}: {e}", target.display()))?;
        std::io::copy(&mut entry, &mut out)
            .map_err(|e| format!("extract {}: {e}", target.display()))?;
        #[cfg(unix)]
        if let Some(mode) = entry.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                std::fs::set_permissions(&target, std::fs::Permissions::from_mode(mode & 0o777));
        }
    }
    Ok(())
}

fn unpack_tar(archive: &Path, dest_dir: &Path, gzipped: bool) -> Result<(), String> {
    let file =
        std::fs::File::open(archive).map_err(|e| format!("open tar {}: {e}", archive.display()))?;
    let reader: Box<dyn std::io::Read> = if gzipped {
        Box::new(flate2::read::GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut tar = tar::Archive::new(reader);
    let mut total: u64 = 0;
    let entries = tar
        .entries()
        .map_err(|e| format!("read tar entries: {e}"))?;
    for item in entries {
        let mut entry = item.map_err(|e| format!("read tar entry: {e}"))?;
        let etype = entry.header().entry_type();
        if etype.is_symlink() || etype.is_hard_link() {
            return Err("archive link or symlink entry not allowed".to_string());
        }
        if !etype.is_file() && !etype.is_dir() {
            return Err("archive special entry type not allowed".to_string());
        }
        let rel = entry
            .path()
            .map_err(|e| format!("tar entry path: {e}"))?
            .to_path_buf();
        if !safe_components(&rel) {
            return Err(format!(
                "archive entry escapes destination: {}",
                rel.display()
            ));
        }
        total = total
            .checked_add(entry.size())
            .ok_or_else(|| "archive size overflow".to_string())?;
        if total > MAX_UNPACK_BYTES {
            return Err("archive uncompressed size exceeds safety cap".to_string());
        }
        let target = dest_dir.join(&rel);
        if etype.is_dir() {
            std::fs::create_dir_all(&target)
                .map_err(|e| format!("create dir {}: {e}", target.display()))?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        entry
            .unpack(&target)
            .map_err(|e| format!("extract {}: {e}", target.display()))?;
    }
    Ok(())
}

/// Finds the directory inside `unpacked` that directly contains `marker_rel`
/// (either `unpacked` itself or a single top-level bundle directory).
pub fn locate_bundle_root(unpacked: &Path, marker_rel: &str) -> Result<PathBuf, String> {
    if unpacked.join(marker_rel).exists() {
        return Ok(unpacked.to_path_buf());
    }
    let mut matches = Vec::new();
    if let Ok(rd) = std::fs::read_dir(unpacked) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join(marker_rel).exists() {
                matches.push(p);
            }
        }
    }
    if matches.len() == 1 {
        Ok(matches.remove(0))
    } else {
        Err(format!(
            "bundle root containing {marker_rel} not found uniquely under {}",
            unpacked.display()
        ))
    }
}
