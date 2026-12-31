//! Pure path, protocol scheme, raw byte budget and frame lattice validators.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

pub(crate) fn reject_protocol_text(text: &str) -> Result<()> {
    let lower = text.to_ascii_lowercase();
    let bad = text.trim().is_empty()
        || lower.contains("://")
        || lower.starts_with("file:")
        || lower.starts_with("pipe:")
        || lower.starts_with("concat:")
        || lower.starts_with("data:")
        || lower.starts_with("fd:");
    if bad {
        return Err(Error::validation(
            "empty or non-file protocol scheme rejected",
        ));
    }
    Ok(())
}

fn canonical_allowed_roots(allowed_roots: &[PathBuf]) -> Result<Vec<PathBuf>> {
    if allowed_roots.is_empty() {
        return Err(Error::validation("allowed_roots must not be empty"));
    }
    allowed_roots
        .iter()
        .map(|r| {
            std::fs::canonicalize(r)
                .map_err(|e| Error::validation(format!("allowed root invalid: {e}")))
        })
        .collect()
}

fn under_any_root(canon_path: &Path, canon_roots: &[PathBuf]) -> bool {
    canon_roots.iter().any(|root| canon_path.starts_with(root))
}

/// Runs `validate_lattice_frames` (validate lattice frames) with typed inputs and `Result` error propagation.
pub fn validate_lattice_frames(frames: u32) -> Result<u32> {
    if frames == 0 || !(frames - 1).is_multiple_of(4) {
        return Err(Error::validation(format!(
            "frames {frames} must be positive 4k+1 lattice"
        )));
    }
    Ok(frames)
}

pub(crate) fn checked_raw_frame_bytes(width: u32, height: u32) -> Result<usize> {
    let w = usize::try_from(width).map_err(|_| Error::validation("width usize overflow"))?;
    let h = usize::try_from(height).map_err(|_| Error::validation("height usize overflow"))?;
    let px = w
        .checked_mul(h)
        .ok_or_else(|| Error::validation("frame pixel count overflow"))?;
    let bytes = px
        .checked_mul(3)
        .ok_or_else(|| Error::validation("rgb24 byte count overflow"))?;
    if bytes == 0 {
        return Err(Error::validation("width and height must be positive"));
    }
    Ok(bytes)
}

pub(crate) fn checked_raw_budget(
    width: u32,
    height: u32,
    frames: u32,
    max_bytes: usize,
) -> Result<usize> {
    let per = checked_raw_frame_bytes(width, height)?;
    let f = usize::try_from(frames).map_err(|_| Error::validation("frames usize overflow"))?;
    if f == 0 {
        return Err(Error::validation("frame count must be positive"));
    }
    let total = per
        .checked_mul(f)
        .ok_or_else(|| Error::validation("raw frame byte budget overflow"))?;
    if total > max_bytes {
        return Err(Error::validation(format!(
            "raw byte budget {total} exceeds cap {max_bytes}"
        )));
    }
    Ok(total)
}

/// Runs `validate_local_input_path` (validate local input path) with typed inputs and `Result` error propagation.
pub fn validate_local_input_path(path: &Path, allowed_roots: &[PathBuf]) -> Result<PathBuf> {
    let s = path
        .to_str()
        .ok_or_else(|| Error::validation("input path must be valid UTF-8"))?;
    reject_protocol_text(s)?;
    let roots = canonical_allowed_roots(allowed_roots)?;
    let canon = std::fs::canonicalize(path)?;
    if !std::fs::metadata(&canon)?.is_file() {
        return Err(Error::validation("input path is not a regular file"));
    }
    if !under_any_root(&canon, &roots) {
        return Err(Error::validation("input path escapes allowed_roots"));
    }
    Ok(canon)
}

pub(crate) fn validate_local_output_path(
    output: &Path,
    input: Option<&Path>,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf> {
    let s = output
        .to_str()
        .ok_or_else(|| Error::validation("output path must be valid UTF-8"))?;
    reject_protocol_text(s)?;
    let fname = output
        .file_name()
        .ok_or_else(|| Error::validation("output path must have a file name"))?;
    if fname == OsStr::new("..") || fname == OsStr::new(".") {
        return Err(Error::validation("invalid output file name"));
    }
    let parent = match output.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let roots = canonical_allowed_roots(allowed_roots)?;
    let canon_parent = std::fs::canonicalize(parent)?;
    if !under_any_root(&canon_parent, &roots) {
        return Err(Error::validation("output parent escapes allowed_roots"));
    }
    let candidate = canon_parent.join(fname);
    match std::fs::symlink_metadata(&candidate) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(Error::validation(
                    "output target must be regular non-symlink file",
                ));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(Error::Io(e)),
    }
    if let Some(inp) = input {
        let canon_in = std::fs::canonicalize(inp)?;
        if canon_in == candidate {
            return Err(Error::validation("output path collides with input path"));
        }
    }
    Ok(candidate)
}
