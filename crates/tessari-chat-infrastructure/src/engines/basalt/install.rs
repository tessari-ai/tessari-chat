//! Basalt install: archive + release.json SHA/size check, safe unpack, uv sync, current symlink.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::engines::managed_paths::{
    installed_version_symlink, rollback_version_dir, stage_version_dir, swap_current_symlink,
    valid_release_tag,
};
use crate::engines::safe_unpack::{locate_bundle_root, unpack_full_archive};
use crate::engines::strata_engine::{sha256_hex_bytes, StrataInstallIo};

use super::{
    basalt_archive_name, basalt_current_dir, basalt_managed_root, basalt_pinned_sha256,
    basalt_supported_platform, parse_release_json_sha,
};

const MAX_RELEASE_JSON_BYTES: u64 = 128 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 600 * 1024 * 1024;

static WORK_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasaltInstallOutcome {
    pub version: String,
    pub root: PathBuf,
    pub doctor_note: String,
}

pub async fn install_basalt_with(
    engines_root: &Path,
    tag: &str,
    release_base: &str,
    os: &str,
    arch: &str,
    uv_bin: &Path,
    io: &dyn StrataInstallIo,
) -> Result<BasaltInstallOutcome, String> {
    if !basalt_supported_platform(os) {
        return Err(format!(
            "Basalt is not supported on {os} (macOS included): Basalt runs on NVIDIA Blackwell GPUs on Windows or Linux"
        ));
    }
    if !valid_release_tag(tag) {
        return Err(format!("invalid Basalt release tag '{tag}'"));
    }
    if uv_bin.as_os_str().is_empty() {
        return Err(
            "uv is required to set up Basalt's Python environment (install uv and reopen the app)"
                .to_string(),
        );
    }
    let archive_name = basalt_archive_name(tag, os, arch)
        .ok_or_else(|| format!("Basalt has no prebuilt release archive for {os}-{arch}"))?;

    let managed = basalt_managed_root(engines_root);
    tokio::fs::create_dir_all(&managed)
        .await
        .map_err(|e| format!("create {}: {e}", managed.display()))?;
    let work_id = WORK_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work = managed.join(format!(".work-{}-{work_id}", std::process::id()));
    tokio::fs::create_dir_all(&work)
        .await
        .map_err(|e| format!("create work dir {}: {e}", work.display()))?;
    let ctx = BasaltInstallCtx {
        work: &work,
        managed: &managed,
        tag,
        release_base,
        archive_name: &archive_name,
        uv_bin,
        work_id,
    };
    let result = run_steps(&ctx, io).await;
    let _ = tokio::fs::remove_dir_all(&work).await;
    result
}

struct BasaltInstallCtx<'a> {
    work: &'a Path,
    managed: &'a Path,
    tag: &'a str,
    release_base: &'a str,
    archive_name: &'a str,
    uv_bin: &'a Path,
    work_id: u64,
}

async fn run_steps(
    ctx: &BasaltInstallCtx<'_>,
    io: &dyn StrataInstallIo,
) -> Result<BasaltInstallOutcome, String> {
    let (work, managed, tag, release_base, archive_name, uv_bin, work_id) = (
        ctx.work,
        ctx.managed,
        ctx.tag,
        ctx.release_base,
        ctx.archive_name,
        ctx.uv_bin,
        ctx.work_id,
    );
    let base = release_base.trim_end_matches('/');
    let rel_json_path = work.join("release.json");
    io.fetch_to_file(
        &format!("{base}/{tag}/release.json"),
        &rel_json_path,
        MAX_RELEASE_JSON_BYTES,
        60,
    )
    .await?;
    let rel_text = tokio::fs::read_to_string(&rel_json_path)
        .await
        .map_err(|e| format!("read release.json: {e}"))?;
    let (manifest_sha, manifest_size) = parse_release_json_sha(&rel_text, archive_name)
        .ok_or_else(|| format!("release.json has no valid sha256/size entry for {archive_name}"))?;

    let archive_path = work.join(archive_name);
    io.fetch_to_file(
        &format!("{base}/{tag}/{archive_name}"),
        &archive_path,
        MAX_ARCHIVE_BYTES,
        900,
    )
    .await?;
    let archive_bytes = tokio::fs::read(&archive_path)
        .await
        .map_err(|e| format!("read downloaded Basalt archive: {e}"))?;
    let got_size = u64::try_from(archive_bytes.len()).unwrap_or(u64::MAX);
    if got_size != manifest_size {
        return Err(format!(
            "Basalt archive size mismatch: got {got_size} bytes, expected {manifest_size}"
        ));
    }
    let got_sha = sha256_hex_bytes(&archive_bytes);
    drop(archive_bytes);
    if let Some(pinned) = basalt_pinned_sha256(tag, archive_name) {
        if pinned != manifest_sha {
            return Err(format!(
                "Basalt release.json SHA-256 differs from pinned official digest for {archive_name}"
            ));
        }
    }
    if got_sha != manifest_sha {
        return Err(format!(
            "Basalt archive SHA-256 checksum mismatch: got {got_sha}, expected {manifest_sha}"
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
    let bundle = locate_bundle_root(&unpack_res, "pyproject.toml")?;
    let bin_name = if cfg!(windows) {
        "bin/basalt.exe"
    } else {
        "bin/basalt"
    };
    let bin_in_bundle = bundle.join(bin_name);
    if !bin_in_bundle.is_file() {
        return Err(format!(
            "Basalt archive missing executable {bin_name} under bundle root"
        ));
    }

    let versions = managed.join("versions");
    let backup = work.join("previous-same-version");
    let (dest, had_old) = stage_version_dir(&bundle, &versions, tag, &backup)?;
    let version_bin = dest.join(bin_name);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tokio::fs::set_permissions(&version_bin, std::fs::Permissions::from_mode(0o755))
            .await
            .map_err(|e| format!("chmod +x {}: {e}", version_bin.display()))?;
    }

    let mut env = std::collections::BTreeMap::new();
    if let Some(uv_parent) = uv_bin.parent() {
        let cur_path = std::env::var("PATH").unwrap_or_default();
        env.insert(
            "PATH".to_string(),
            format!(
                "{}{}{cur_path}",
                uv_parent.display(),
                if cfg!(windows) { ";" } else { ":" }
            ),
        );
    }
    let sync_args = vec![
        "sync".to_string(),
        "--directory".to_string(),
        dest.to_string_lossy().into_owned(),
    ];
    let sync = io.run_program(uv_bin, &sync_args, &env, 900).await?;
    if !sync.success {
        rollback_version_dir(&dest, &backup, had_old);
        return Err(format!(
            "uv sync failed for Basalt bundle: {}",
            sync.stderr_tail
        ));
    }

    let doctor_note = match io
        .run_program(&version_bin, &["doctor".to_string()], &env, 180)
        .await
    {
        Ok(out) if out.success => "doctor passed".to_string(),
        Ok(out) => format!("doctor reported issues: {}", out.stderr_tail),
        Err(e) => format!("doctor could not run: {e}"),
    };

    if let Err(e) = swap_current_symlink(&dest, &managed.join("current"), work_id) {
        rollback_version_dir(&dest, &backup, had_old);
        return Err(e);
    }
    Ok(BasaltInstallOutcome {
        version: tag.to_string(),
        root: managed.join("current"),
        doctor_note,
    })
}

pub fn installed_basalt_version(engines_root: &Path) -> Option<String> {
    installed_version_symlink(&basalt_current_dir(engines_root))
}
