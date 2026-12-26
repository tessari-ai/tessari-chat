//! Generic file sandbox checks for declarative conditions (read-only, bounded).

use std::path::{Component, Path, PathBuf};

pub(crate) const MAX_FILE_READ_BYTES: u64 = 262_144;

pub(crate) fn path_is_sensitive(raw: &str) -> bool {
    let lower = raw.to_lowercase().replace('\\', "/");
    for part in lower.split('/') {
        if matches!(part, ".git" | ".ssh" | ".aws" | ".gnupg" | ".env") {
            return true;
        }
        if let Some((_, ext)) = part.rsplit_once('.') {
            if matches!(ext, "pem" | "key" | "p12" | "pfx") {
                return true;
            }
        }
    }
    false
}

fn allowed_roots(cwd: &Path, plugin_root: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for p in [
        cwd.to_path_buf(),
        plugin_root.to_path_buf(),
        cwd.join(".bgv"),
    ] {
        if let Ok(canon) = p.canonicalize() {
            if !roots.contains(&canon) {
                roots.push(canon);
            }
        }
    }
    roots
}

pub(crate) fn resolve_sandbox_path(
    raw: &str,
    cwd: &Path,
    plugin_root: &Path,
) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("file path is empty".to_string());
    }
    let joined = for_prefix(trimmed, "${CLAUDE_PLUGIN_ROOT}", plugin_root)
        .or_else(|| for_prefix(trimmed, "${PLUGIN_ROOT}", plugin_root))
        .unwrap_or_else(|| {
            let pb = PathBuf::from(trimmed);
            if pb.is_absolute() {
                pb
            } else {
                cwd.join(pb)
            }
        });
    if path_is_sensitive(&joined.to_string_lossy()) {
        return Err(format!(
            "secret-sensitive path refused: {}",
            joined.display()
        ));
    }
    if joined
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err("parent traversal '..' refused in file path".to_string());
    }
    let roots = allowed_roots(cwd, plugin_root);
    if roots.is_empty() {
        return Err("sandbox roots not accessible".to_string());
    }
    if let Ok(canon) = joined.canonicalize() {
        if !roots.iter().any(|r| canon.starts_with(r))
            || path_is_sensitive(&canon.to_string_lossy())
        {
            return Err("path escapes canonical sandbox roots".to_string());
        }
        return Ok(canon);
    }
    for anc in joined.ancestors().skip(1) {
        if let Ok(canon_anc) = anc.canonicalize() {
            if !canon_anc.is_dir() || !roots.iter().any(|r| canon_anc.starts_with(r)) {
                return Err("non-existing path ancestor escapes sandbox roots".to_string());
            }
            if let Ok(tail) = joined.strip_prefix(anc) {
                let out = canon_anc.join(tail);
                if path_is_sensitive(&out.to_string_lossy()) {
                    return Err("secret-sensitive path refused".to_string());
                }
                return Ok(out);
            }
        }
    }
    Err("no accessible ancestor directory in sandbox roots".to_string())
}

fn for_prefix(raw: &str, prefix: &str, base: &Path) -> Option<PathBuf> {
    let rest = raw.strip_prefix(prefix)?;
    let rel = rest.trim_start_matches('/');
    Some(if rel.is_empty() {
        base.to_path_buf()
    } else {
        base.join(rel)
    })
}

pub(crate) fn file_exists_checked(
    raw: &str,
    cwd: &Path,
    plugin_root: &Path,
) -> Result<bool, String> {
    let p = resolve_sandbox_path(raw, cwd, plugin_root)?;
    Ok(p.is_file())
}

pub(crate) fn file_contains_checked(
    raw: &str,
    pattern: &str,
    ignore_case: bool,
    regex: Option<&regex::Regex>,
    cwd: &Path,
    plugin_root: &Path,
) -> Result<bool, String> {
    let p = resolve_sandbox_path(raw, cwd, plugin_root)?;
    let meta = match std::fs::metadata(&p) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("metadata failed: {e}")),
    };
    if !meta.is_file() {
        return Err(format!("path is not a regular file: {}", p.display()));
    }
    use std::io::Read;
    let f = match std::fs::File::open(&p) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("open failed: {e}")),
    };
    let mut limited = f.take(MAX_FILE_READ_BYTES);
    let mut buf = Vec::new();
    limited
        .read_to_end(&mut buf)
        .map_err(|e| format!("read failed: {e}"))?;
    let text = String::from_utf8_lossy(&buf);
    if let Some(re) = regex {
        return Ok(re.is_match(&text));
    }
    if ignore_case {
        Ok(text.to_lowercase().contains(&pattern.to_lowercase()))
    } else {
        Ok(text.contains(pattern))
    }
}
