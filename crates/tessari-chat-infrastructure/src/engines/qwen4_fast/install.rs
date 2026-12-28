//! Managed qwen4_fast archive + serve.py + Python deps install.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::engines::managed_paths::{
    installed_version_symlink, rollback_version_dir, stage_version_dir, swap_current_symlink,
    valid_release_tag,
};
use crate::engines::safe_unpack::unpack_full_archive;
use crate::engines::strata_engine::{sha256_hex_bytes, StrataInstallIo};

use super::{
    ensure_q4fast_python_deps, parse_sha256sums, q4fast_archive_name, q4fast_current_dir,
    q4fast_managed_root, q4fast_serve_py,
};

const MAX_ARCHIVE_BYTES: u64 = 700 * 1024 * 1024;
const MAX_SUMS_BYTES: u64 = 64 * 1024;
const MAX_SERVE_PY_BYTES: u64 = 4 * 1024 * 1024;
const MAX_API_JSON_BYTES: u64 = 1024 * 1024;

static WORK_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q4FastInstallOutcome {
    pub version: String,
    pub root: PathBuf,
    pub python: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q4FastUpdateCheck {
    pub installed: bool,
    pub current_version: Option<String>,
    pub available_version: String,
}

pub async fn install_q4fast_with(
    engines_root: &Path,
    tag: &str,
    release_base: &str,
    raw_base: &str,
    os: &str,
    arch: &str,
    io: &dyn StrataInstallIo,
) -> Result<Q4FastInstallOutcome, String> {
    if !valid_release_tag(tag) {
        return Err(format!("invalid qwen4_fast release tag '{tag}'"));
    }
    let archive_name = q4fast_archive_name(os, arch)
        .ok_or_else(|| format!("qwen4_fast has no prebuilt release archive for {os}-{arch}"))?;
    let managed = q4fast_managed_root(engines_root);
    tokio::fs::create_dir_all(&managed)
        .await
        .map_err(|e| format!("create {}: {e}", managed.display()))?;
    let work_id = WORK_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work = managed.join(format!(".work-{}-{work_id}", std::process::id()));
    tokio::fs::create_dir_all(&work)
        .await
        .map_err(|e| format!("create work dir {}: {e}", work.display()))?;
    let ctx = InstallCtx {
        work: &work,
        engines_root,
        managed: &managed,
        tag,
        release_base,
        raw_base,
        os,
        archive_name,
        work_id,
    };
    let result = run_install_steps(&ctx, io).await;
    let _ = tokio::fs::remove_dir_all(&work).await;
    let (published_root, python) = result?;
    Ok(Q4FastInstallOutcome {
        version: tag.to_string(),
        root: published_root,
        python,
    })
}

struct InstallCtx<'a> {
    work: &'a Path,
    engines_root: &'a Path,
    managed: &'a Path,
    tag: &'a str,
    release_base: &'a str,
    raw_base: &'a str,
    os: &'a str,
    archive_name: &'a str,
    work_id: u64,
}

async fn run_install_steps(
    ctx: &InstallCtx<'_>,
    io: &dyn StrataInstallIo,
) -> Result<(PathBuf, PathBuf), String> {
    let (work, managed, tag, release_base, raw_base, archive_name, work_id) = (
        ctx.work,
        ctx.managed,
        ctx.tag,
        ctx.release_base,
        ctx.raw_base,
        ctx.archive_name,
        ctx.work_id,
    );
    let base = release_base.trim_end_matches('/');
    let sums_path = work.join("SHA256SUMS.txt");
    io.fetch_to_file(
        &format!("{base}/{tag}/SHA256SUMS.txt"),
        &sums_path,
        MAX_SUMS_BYTES,
        60,
    )
    .await?;
    let sums_text = tokio::fs::read_to_string(&sums_path)
        .await
        .map_err(|e| format!("read SHA256SUMS.txt: {e}"))?;
    let expected_sha = parse_sha256sums(&sums_text, archive_name)
        .ok_or_else(|| format!("SHA256SUMS.txt has no valid 64-hex entry for {archive_name}"))?;

    let archive_path = work.join(archive_name);
    io.fetch_to_file(
        &format!("{base}/{tag}/{archive_name}"),
        &archive_path,
        MAX_ARCHIVE_BYTES,
        600,
    )
    .await?;
    let archive_bytes = tokio::fs::read(&archive_path)
        .await
        .map_err(|e| format!("read downloaded archive: {e}"))?;
    let got_sha = sha256_hex_bytes(&archive_bytes);
    drop(archive_bytes);
    if got_sha != expected_sha {
        return Err(format!(
            "qwen4_fast archive SHA-256 checksum mismatch: got {got_sha}, expected {expected_sha}"
        ));
    }

    let incoming = work.join("incoming");
    let unpack_res = tokio::task::spawn_blocking({
        let archive_path = archive_path.clone();
        let incoming = incoming.clone();
        move || unpack_full_archive(&archive_path, &incoming)
    })
    .await
    .map_err(|e| format!("unpack task failed: {e}"))??;
    let native_bins: Vec<&str> = if ctx.os == "macos" {
        vec!["qwen4_fast_metal"]
    } else {
        vec!["qwen4_fast", "qwen4_fast_iq"]
    };

    // Also pull official tools/serve.py at the exact same tag and record its sha in a receipt.
    let serve_dl = work.join("serve.py.download");
    io.fetch_to_file(
        &format!("{}/{tag}/tools/serve.py", raw_base.trim_end_matches('/')),
        &serve_dl,
        MAX_SERVE_PY_BYTES,
        60,
    )
    .await?;
    let serve_bytes = tokio::fs::read(&serve_dl)
        .await
        .map_err(|e| format!("read serve.py: {e}"))?;
    if serve_bytes.is_empty() {
        return Err("downloaded serve.py is empty".to_string());
    }
    let serve_sha = sha256_hex_bytes(&serve_bytes);

    let stage = work.join("stage");
    tokio::fs::create_dir_all(stage.join("tools"))
        .await
        .map_err(|e| format!("create stage tools dir: {e}"))?;
    let mut copied_native = 0usize;
    for name in &native_bins {
        if let Some(found) = find_file_named(&unpack_res, name) {
            copy_exec(&found, &stage.join(name)).await?;
            copied_native += 1;
        }
    }
    if copied_native == 0 {
        return Err(format!(
            "archive does not contain qwen4_fast native binary for {}",
            ctx.os
        ));
    }
    tokio::fs::write(stage.join("tools/serve.py"), &serve_bytes)
        .await
        .map_err(|e| format!("write staged serve.py: {e}"))?;
    #[derive(serde::Serialize)]
    struct Receipt {
        tag: String,
        archive_name: String,
        archive_sha256: String,
        serve_py_sha256: String,
    }
    let receipt = Receipt {
        tag: tag.to_string(),
        archive_name: archive_name.to_string(),
        archive_sha256: got_sha,
        serve_py_sha256: serve_sha,
    };
    let receipt_json =
        serde_json::to_string_pretty(&receipt).map_err(|e| format!("serialize receipt: {e}"))?;
    tokio::fs::write(stage.join("install-receipt.json"), receipt_json)
        .await
        .map_err(|e| format!("write receipt: {e}"))?;

    let versions = managed.join("versions");
    let backup = work.join("previous-same-version");
    let (dest, had_old) = stage_version_dir(&stage, &versions, tag, &backup)?;
    let python = match ensure_q4fast_python_deps(ctx.engines_root, io).await {
        Ok(py) => py,
        Err(e) => {
            rollback_version_dir(&dest, &backup, had_old);
            return Err(e);
        }
    };
    let current = q4fast_current_dir(ctx.engines_root);
    if let Err(e) = swap_current_symlink(&dest, &current, work_id) {
        rollback_version_dir(&dest, &backup, had_old);
        return Err(e);
    }
    Ok((current, python))
}

async fn copy_exec(src: &Path, dest: &Path) -> Result<(), String> {
    tokio::fs::copy(src, dest)
        .await
        .map_err(|e| format!("copy {} to {}: {e}", src.display(), dest.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tokio::fs::set_permissions(dest, std::fs::Permissions::from_mode(0o755))
            .await
            .map_err(|e| format!("chmod +x {}: {e}", dest.display()))?;
    }
    Ok(())
}

fn find_file_named(dir: &Path, target_name: &str) -> Option<PathBuf> {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.file_name().map(|n| n == target_name).unwrap_or(false) {
                return Some(p);
            }
        }
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(found) = find_file_named(&p, target_name) {
                    return Some(found);
                }
            }
        }
    }
    None
}

pub fn installed_q4fast_version(engines_root: &Path) -> Option<String> {
    installed_version_symlink(&q4fast_current_dir(engines_root))
}

pub async fn check_q4fast_update_with(
    engines_root: &Path,
    api_url: &str,
    io: &dyn StrataInstallIo,
) -> Result<Q4FastUpdateCheck, String> {
    let current_version = installed_q4fast_version(engines_root);
    let installed = q4fast_serve_py(engines_root).is_file() || current_version.is_some();
    let work_id = WORK_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!(
        "q4fast-latest-{}-{work_id}.json",
        std::process::id()
    ));
    io.fetch_to_file(api_url, &tmp, MAX_API_JSON_BYTES, 60)
        .await?;
    let text_res = tokio::fs::read_to_string(&tmp).await;
    let _ = tokio::fs::remove_file(&tmp).await;
    let text = text_res.map_err(|e| format!("read latest release json: {e}"))?;
    #[derive(serde::Deserialize)]
    struct LatestRelease {
        tag_name: String,
    }
    let rel: LatestRelease =
        serde_json::from_str(&text).map_err(|e| format!("parse latest release json: {e}"))?;
    Ok(Q4FastUpdateCheck {
        installed,
        current_version,
        available_version: rel.tag_name,
    })
}
