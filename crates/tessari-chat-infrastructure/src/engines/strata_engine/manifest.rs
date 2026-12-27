//! Pure manifest and managed-path helpers for standalone Strata engine install.

use std::path::{Path, PathBuf};

/// Official Strata release feed base (same as `install.sh` `FEED` default).
pub const DEFAULT_STRATA_FEED: &str = "https://github.com/Niko1221/Strata/releases/latest/download";

/// One platform row from the official `install-manifest.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataTerminalPackage {
    pub version: String,
    pub archive_name: String,
    pub sha256_hex: String,
    pub size_bytes: u64,
}

/// Official platform key for manifest column 1 (`macos-arm64`, `linux-x86_64`, ...).
pub fn platform_key(os: &str, arch: &str) -> Result<&'static str, String> {
    let mac = os.eq_ignore_ascii_case("macos") || os.eq_ignore_ascii_case("darwin");
    let arm = arch.eq_ignore_ascii_case("arm64") || arch.eq_ignore_ascii_case("aarch64");
    if mac && arm {
        return Ok("macos-arm64");
    }
    if os.eq_ignore_ascii_case("linux") {
        if arch.eq_ignore_ascii_case("x86_64") || arch.eq_ignore_ascii_case("amd64") {
            return Ok("linux-x86_64");
        }
        if arm {
            return Ok("linux-aarch64");
        }
    }
    Err(format!("Strata Terminal has no package for {os}-{arch}"))
}

/// Parses the strict `install-manifest.txt` row for `platform` and validates checksum/archive name.
pub fn parse_install_manifest(text: &str, platform: &str) -> Result<StrataTerminalPackage, String> {
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 5 || fields[0] != platform {
            continue;
        }
        let version = fields[1];
        if version.is_empty()
            || version.contains("..")
            || !version
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        {
            return Err(format!(
                "invalid Strata version token '{version}' in manifest"
            ));
        }
        let archive_name = fields[2];
        if archive_name.is_empty()
            || archive_name.contains("..")
            || !archive_name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
            || !archive_name.ends_with(".tar.gz")
        {
            return Err(format!(
                "unsafe Strata archive name '{archive_name}' in manifest"
            ));
        }
        let sha256_hex = fields[3].to_ascii_lowercase();
        if sha256_hex.len() != 64 || !sha256_hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err("manifest SHA-256 must be 64 hex characters".to_string());
        }
        let size_bytes = fields[4]
            .parse::<u64>()
            .map_err(|_| format!("manifest size '{}' is not a u64", fields[4]))?;
        if size_bytes == 0 {
            return Err("manifest size must be positive".to_string());
        }
        return Ok(StrataTerminalPackage {
            version: version.to_string(),
            archive_name: archive_name.to_string(),
            sha256_hex,
            size_bytes,
        });
    }
    Err(format!(
        "install-manifest.txt has no row for platform '{platform}'"
    ))
}

/// Lowercase hex SHA-256 of byte slice (used to verify official archive against manifest).
pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Managed Strata engine root under our engines folder (`<engines_root>/strata-engine`).
pub fn managed_strata_root(engines_root: &Path) -> PathBuf {
    engines_root.join("strata-engine")
}

/// Managed `strata` CLI path via the `current` symlink (`.../current/bin/strata`).
pub fn managed_strata_cli(engines_root: &Path) -> PathBuf {
    managed_strata_root(engines_root)
        .join("current")
        .join("bin")
        .join("strata")
}
