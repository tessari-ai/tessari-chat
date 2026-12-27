//! Official standalone Strata Terminal install and update into our managed engines folder.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::install_io::StrataInstallIo;
use super::manifest::{managed_strata_cli, parse_install_manifest, platform_key, sha256_hex_bytes};

const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;

/// Outcome of a successful managed install or update.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedStrataInstallOutcome {
    pub version: String,
    pub cli: PathBuf,
    pub source_label: String,
}

/// Installs or updates the official Strata Terminal bundle into `<engines_root>/strata-engine`
/// following reviewed `install.sh` steps 1-5 with SHA-256 and signed-feed verification.
static WORK_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Installs or updates the official Strata Terminal bundle into `<engines_root>/strata-engine`
/// following reviewed `install.sh` steps 1-5 with SHA-256 and signed-feed verification.
pub async fn install_managed_strata_engine_with(
    engines_root: &Path,
    feed_base: &str,
    io: &dyn StrataInstallIo,
) -> Result<ManagedStrataInstallOutcome, String> {
    let managed_root = super::manifest::managed_strata_root(engines_root);
    let feed = feed_base.trim().trim_end_matches('/');
    if feed.is_empty() {
        return Err("Strata release feed URL is empty".to_string());
    }
    tokio::fs::create_dir_all(&managed_root)
        .await
        .map_err(|e| format!("create {}: {e}", managed_root.display()))?;
    let work_id = WORK_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let work = managed_root.join(format!(".work-{}-{work_id}", std::process::id()));
    tokio::fs::create_dir_all(&work)
        .await
        .map_err(|e| format!("create temp work dir {}: {e}", work.display()))?;
    let result = run_install_steps(&work, &managed_root, engines_root, work_id, feed, io).await;
    let _ = tokio::fs::remove_dir_all(&work).await;
    result
}

async fn run_install_steps(
    work: &Path,
    managed_root: &Path,
    engines_root: &Path,
    work_id: u64,
    feed: &str,
    io: &dyn StrataInstallIo,
) -> Result<ManagedStrataInstallOutcome, String> {
    let manifest_path = work.join("install-manifest.txt");
    io.fetch_to_file(
        &format!("{feed}/install-manifest.txt"),
        &manifest_path,
        MAX_MANIFEST_BYTES,
        60,
    )
    .await?;
    let manifest_text = tokio::fs::read_to_string(&manifest_path)
        .await
        .map_err(|e| format!("read install-manifest.txt: {e}"))?;
    let platform = platform_key(std::env::consts::OS, std::env::consts::ARCH)?;
    let pkg = parse_install_manifest(&manifest_text, platform)?;

    let archive_path = work.join("package.tar.gz");
    io.fetch_to_file(
        &format!("{feed}/{}", pkg.archive_name),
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
    if got_sha != pkg.sha256_hex {
        return Err(format!(
            "Strata archive SHA-256 checksum mismatch: got {got_sha}, expected {}",
            pkg.sha256_hex
        ));
    }

    let incoming = work.join("incoming");
    tokio::fs::create_dir_all(&incoming)
        .await
        .map_err(|e| format!("create unpack dir: {e}"))?;
    let tar_bin = if Path::new("/usr/bin/tar").is_file() {
        PathBuf::from("/usr/bin/tar")
    } else {
        PathBuf::from("tar")
    };
    let tar_args = vec![
        "-xzf".to_string(),
        archive_path.to_string_lossy().into_owned(),
        "-C".to_string(),
        incoming.to_string_lossy().into_owned(),
    ];
    let untar = io
        .run_program(&tar_bin, &tar_args, &BTreeMap::new(), 180)
        .await?;
    if !untar.success {
        return Err(format!(
            "unpacking Strata archive failed: {}",
            untar.stderr_tail
        ));
    }

    let unpacked_root = find_unpacked_root(&incoming).await?;
    let cli_in = unpacked_root.join("bin/strata");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tokio::fs::set_permissions(&cli_in, std::fs::Permissions::from_mode(0o755))
            .await
            .map_err(|e| format!("chmod +x bin/strata: {e}"))?;
    }

    let mut check_env = BTreeMap::new();
    check_env.insert(
        "STRATA_SETTINGS_FILE".to_string(),
        work.join("verify-settings.json")
            .to_string_lossy()
            .into_owned(),
    );
    check_env.insert(
        "STRATA_DATA_DIR".to_string(),
        work.join("verify-data").to_string_lossy().into_owned(),
    );
    let check_args = vec![
        "update".to_string(),
        "--check".to_string(),
        "--no-engine".to_string(),
        "--feed".to_string(),
        feed.to_string(),
    ];
    let verified = io.run_program(&cli_in, &check_args, &check_env, 90).await?;
    if !verified.success {
        return Err(format!(
            "Strata signed-feed verification failed: {}",
            verified.stderr_tail
        ));
    }

    let versions_dir = managed_root.join("versions");
    tokio::fs::create_dir_all(&versions_dir)
        .await
        .map_err(|e| format!("create versions dir: {e}"))?;
    let version_dest = versions_dir.join(&pkg.version);
    let backup = work.join("previous-same-version");
    let had_existing = tokio::fs::try_exists(&version_dest).await.unwrap_or(false);
    if had_existing {
        tokio::fs::rename(&version_dest, &backup)
            .await
            .map_err(|e| format!("stage previous version dir: {e}"))?;
    }
    if let Err(e) = tokio::fs::rename(&unpacked_root, &version_dest).await {
        if had_existing {
            let _ = tokio::fs::rename(&backup, &version_dest).await;
        }
        return Err(format!(
            "publish version dir {}: {e}",
            version_dest.display()
        ));
    }

    let current_link = managed_root.join("current");
    let tmp_link = managed_root.join(format!(".current-next-{work_id}"));
    if let Err(e) = create_symlink(&version_dest, &tmp_link) {
        if had_existing {
            let _ = tokio::fs::rename(&version_dest, &work.join("failed-version")).await;
            let _ = tokio::fs::rename(&backup, &version_dest).await;
        }
        return Err(format!("create current symlink temp: {e}"));
    }
    if let Err(e) = tokio::fs::rename(&tmp_link, &current_link).await {
        if had_existing {
            let _ = tokio::fs::rename(&version_dest, &work.join("failed-version")).await;
            let _ = tokio::fs::rename(&backup, &version_dest).await;
        }
        return Err(format!("atomic current symlink swap: {e}"));
    }

    let cli = managed_strata_cli(engines_root);
    Ok(ManagedStrataInstallOutcome {
        source_label: format!(
            "Managed Strata {} installed at {}",
            pkg.version,
            cli.display()
        ),
        version: pkg.version,
        cli,
    })
}

/// Version of the managed `current` symlink target (`versions/<version>`), if readable.
pub fn installed_managed_strata_version(engines_root: &Path) -> Option<String> {
    let current = super::manifest::managed_strata_root(engines_root).join("current");
    std::fs::read_link(&current)
        .ok()
        .and_then(|target| target.file_name().map(|s| s.to_string_lossy().into_owned()))
        .filter(|v| {
            !v.is_empty()
                && !v.contains("..")
                && v.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        })
}

/// Checks installed managed version and official manifest version without installing anything.
/// Returns `(managed_installed, current_version, available_version)`.
pub async fn check_managed_strata_update_with(
    engines_root: &Path,
    feed_base: &str,
    io: &dyn StrataInstallIo,
) -> Result<(bool, Option<String>, String), String> {
    if !managed_strata_cli(engines_root).is_file() {
        return Ok((false, None, String::new()));
    }
    let feed = feed_base.trim().trim_end_matches('/');
    if feed.is_empty() {
        return Err("Strata release feed URL is empty".to_string());
    }
    let work_id = WORK_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let manifest_path = std::env::temp_dir().join(format!(
        "strata-manifest-check-{}-{work_id}.txt",
        std::process::id()
    ));
    io.fetch_to_file(
        &format!("{feed}/install-manifest.txt"),
        &manifest_path,
        MAX_MANIFEST_BYTES,
        60,
    )
    .await?;
    let text_result = tokio::fs::read_to_string(&manifest_path).await;
    let _ = tokio::fs::remove_file(&manifest_path).await;
    let manifest_text = text_result.map_err(|e| format!("read install-manifest.txt: {e}"))?;
    let platform = platform_key(std::env::consts::OS, std::env::consts::ARCH)?;
    let pkg = parse_install_manifest(&manifest_text, platform)?;
    Ok((
        true,
        installed_managed_strata_version(engines_root),
        pkg.version,
    ))
}

async fn find_unpacked_root(incoming: &Path) -> Result<PathBuf, String> {
    if incoming.join("bin/strata").is_file() {
        return Ok(incoming.to_path_buf());
    }
    let mut rd = tokio::fs::read_dir(incoming)
        .await
        .map_err(|e| format!("read unpack dir: {e}"))?;
    while let Some(entry) = rd
        .next_entry()
        .await
        .map_err(|e| format!("read entry: {e}"))?
    {
        let p = entry.path();
        if p.join("bin/strata").is_file() {
            return Ok(p);
        }
    }
    Err("downloaded Strata archive has no bin/strata launcher".to_string())
}

fn create_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link)
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::symlink_dir(target, link)
    }
}
