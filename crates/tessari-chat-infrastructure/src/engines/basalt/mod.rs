//! Basalt engine platform support, config builder and managed install paths.

mod engine;
mod install;

pub use engine::BasaltEngine;
pub use install::{install_basalt_with, installed_basalt_version, BasaltInstallOutcome};

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

pub const BASALT_DEFAULT_TAG: &str = "v0.11.0";
pub const BASALT_RELEASES_BASE: &str = "https://github.com/jesdga95/basalt/releases/download";
pub const BASALT_LATEST_API: &str = "https://api.github.com/repos/jesdga95/basalt/releases/latest";
pub const BASALT_MODEL_ALIAS: &str = "qwen4-basalt";
pub const BASALT_MIN_CONTEXT: u64 = 8192;

/// Basalt runs on NVIDIA Blackwell GPUs on Windows and Linux only (no macOS build).
pub fn basalt_supported_platform(os: &str) -> bool {
    matches!(os, "windows" | "linux")
}

pub fn basalt_archive_name(tag: &str, os: &str, arch: &str) -> Option<String> {
    let arm = arch == "aarch64" || arch == "arm64";
    match (os, arch, arm) {
        ("windows", _, false) if arch == "x86_64" => Some(format!("basalt-{tag}-windows-x64.zip")),
        ("linux", _, false) if arch == "x86_64" => Some(format!("basalt-{tag}-linux-x64.tar.gz")),
        ("windows", "aarch64" | "arm64", _) => Some(format!("basalt-{tag}-windows-arm64.zip")),
        ("linux", "aarch64" | "arm64", _) => Some(format!("basalt-{tag}-linux-arm64.tar.gz")),
        _ => None,
    }
}

/// GitHub release asset `digest` values verified for the pinned default release v0.11.0.
pub fn basalt_pinned_sha256(tag: &str, asset_name: &str) -> Option<&'static str> {
    if tag != BASALT_DEFAULT_TAG {
        return None;
    }
    match asset_name {
        "basalt-v0.11.0-linux-x64.tar.gz" => {
            Some("393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc")
        }
        "basalt-v0.11.0-windows-x64.zip" => {
            Some("9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65")
        }
        "basalt-v0.11.0-windows-arm64.zip" => {
            Some("ea50cdd760b3433482ca5d22a0e5e05864d06523fc2e59cc18e4d6fd2f894dfc")
        }
        "basalt-v0.11.0-linux-arm64.tar.gz" => {
            Some("bb0a8b880d118b54238ae6a092bdcb74f05839545360c92849776731c3321bdb")
        }
        _ => None,
    }
}

/// Reads `assets` array from official Basalt `release.json` and returns `(sha256, size)` for `asset_name`.
pub fn parse_release_json_sha(text: &str, asset_name: &str) -> Option<(String, u64)> {
    #[derive(serde::Deserialize)]
    struct ReleaseJson {
        assets: Vec<ReleaseAsset>,
    }
    #[derive(serde::Deserialize)]
    struct ReleaseAsset {
        name: String,
        size: u64,
        sha256: String,
    }
    let doc: ReleaseJson = serde_json::from_str(text).ok()?;
    let found = doc.assets.into_iter().find(|a| a.name == asset_name)?;
    if found.sha256.len() != 64 || !found.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some((found.sha256.to_ascii_lowercase(), found.size))
}

pub fn build_basalt_config_json(
    model_path: &Path,
    alias: &str,
    port: u16,
    context_tokens: u64,
) -> Result<String, String> {
    if !model_path.is_absolute() {
        return Err(format!(
            "Basalt config model path must be absolute: {}",
            model_path.display()
        ));
    }
    if alias.trim().is_empty() {
        return Err("Basalt model alias must not be empty".to_string());
    }
    #[derive(serde::Serialize)]
    struct ServerCfg {
        host: &'static str,
        port: u16,
    }
    #[derive(serde::Serialize)]
    struct ModelCfg {
        model: String,
        alias: String,
        gpu: u32,
        kv: &'static str,
        #[serde(rename = "max-context")]
        max_context: u64,
    }
    #[derive(serde::Serialize)]
    struct FileCfg {
        version: u32,
        models: Vec<ModelCfg>,
        server: ServerCfg,
    }
    let cfg = FileCfg {
        version: 2,
        models: vec![ModelCfg {
            model: model_path.to_string_lossy().into_owned(),
            alias: alias.trim().to_string(),
            gpu: 0,
            kv: "int8",
            max_context: context_tokens.max(BASALT_MIN_CONTEXT),
        }],
        server: ServerCfg {
            host: "127.0.0.1",
            port,
        },
    };
    serde_json::to_string_pretty(&cfg).map_err(|e| format!("serialize Basalt config: {e}"))
}

/// Resolves `uv` from explicit PATH dirs first then user `.local/bin`, `.cargo/bin`, Homebrew.
pub fn resolve_uv_with(home: Option<&Path>, path_env: Option<&OsStr>) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "uv.exe" } else { "uv" };
    let mut dirs: Vec<PathBuf> = path_env
        .map(|p| std::env::split_paths(p).collect())
        .unwrap_or_default();
    if let Some(h) = home {
        dirs.push(h.join(".local/bin"));
        dirs.push(h.join(".cargo/bin"));
    }
    dirs.push(PathBuf::from("/opt/homebrew/bin"));
    dirs.push(PathBuf::from("/usr/local/bin"));
    for d in dirs {
        let cand = d.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn resolve_uv() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    resolve_uv_with(home.as_deref(), std::env::var_os("PATH").as_deref())
}

pub fn basalt_managed_root(engines_root: &Path) -> PathBuf {
    engines_root.join("basalt")
}

pub fn basalt_current_dir(engines_root: &Path) -> PathBuf {
    basalt_managed_root(engines_root).join("current")
}

pub fn basalt_binary(engines_root: &Path, os: &str) -> PathBuf {
    let current = basalt_current_dir(engines_root);
    if os == "windows" {
        current.join("bin/basalt.exe")
    } else {
        current.join("bin/basalt")
    }
}

pub fn is_basalt_pack_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("basalt"))
}

#[cfg(test)]
mod install_tests;
#[cfg(test)]
mod tests;
