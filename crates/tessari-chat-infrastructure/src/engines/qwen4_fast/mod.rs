//! qwen4_fast managed engine install, Metal serve.py sidecar and pack paths.

mod engine;
mod install;
mod python_env;

pub use engine::Qwen4FastEngine;
pub use install::{
    check_q4fast_update_with, install_q4fast_with, installed_q4fast_version, Q4FastInstallOutcome,
    Q4FastUpdateCheck,
};

pub use python_env::{ensure_q4fast_python_deps, Q4FAST_VENV_PROBE_CODE};

use std::path::{Path, PathBuf};

pub const Q4FAST_DEFAULT_TAG: &str = "v0.4.1";
pub const Q4FAST_RELEASES_BASE: &str = "https://github.com/chenwainuo/qwen4_fast/releases/download";
pub const Q4FAST_RAW_BASE: &str = "https://raw.githubusercontent.com/chenwainuo/qwen4_fast";
pub const Q4FAST_LATEST_API: &str =
    "https://api.github.com/repos/chenwainuo/qwen4_fast/releases/latest";
pub const Q4FAST_MODEL_ID: &str = "qwen4-fast";
/// Default context window (tokens) when caller does not pass one; matches serve.py Metal 64k tier.
pub const Q4FAST_DEFAULT_CONTEXT_TOKENS: u64 = 65_536;

pub fn q4fast_archive_name(os: &str, arch: &str) -> Option<&'static str> {
    let arm = arch == "aarch64" || arch == "arm64";
    match (os, arm) {
        ("macos", true) => Some("qwen4_fast-macos-arm64.tar.gz"),
        ("linux", false) if arch == "x86_64" => Some("qwen4_fast-linux-x86_64.tar.gz"),
        ("windows", false) if arch == "x86_64" => Some("qwen4_fast-windows-x86_64.zip"),
        _ => None,
    }
}

/// Parses sha256sum(1) text (`<64 hex>  <name>` or `<64 hex> *<name>`) for an exact asset name.
pub fn parse_sha256sums(text: &str, asset_name: &str) -> Option<String> {
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(hex), Some(name_raw)) = (fields.next(), fields.next()) else {
            continue;
        };
        let name = name_raw.strip_prefix('*').unwrap_or(name_raw);
        if name == asset_name && hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(hex.to_ascii_lowercase());
        }
    }
    None
}

/// Numeric semver-like comparison of `vX.Y.Z` tags (`latest` strictly newer than `current`).
pub fn release_tag_is_newer(current: &str, latest: &str) -> bool {
    fn nums(tag: &str) -> Vec<u64> {
        tag.trim_start_matches('v')
            .split('.')
            .map(|p| {
                p.chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
                    .parse::<u64>()
                    .unwrap_or(0)
            })
            .take(4)
            .collect()
    }
    let (mut a, mut b) = (nums(current), nums(latest));
    a.resize(4, 0);
    b.resize(4, 0);
    b > a
}

pub fn q4fast_track_for_os(os: &str) -> &'static str {
    if os == "macos" {
        "metal"
    } else {
        "auto"
    }
}

pub fn q4fast_serve_args(port: u16, models_dir: &Path, track: &str) -> Vec<String> {
    vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--models-dir".to_string(),
        models_dir.to_string_lossy().into_owned(),
        "--track".to_string(),
        track.to_string(),
        "--model-id".to_string(),
        Q4FAST_MODEL_ID.to_string(),
    ]
}

pub fn is_q4fast_pack_dir(path: &Path) -> bool {
    path.is_dir()
        && path.join("iq3_xxs/qwen4_iq.q4iq").is_file()
        && path.join("tokenizer-compat/tokenizer.json").is_file()
}

pub fn q4fast_managed_root(engines_root: &Path) -> PathBuf {
    engines_root.join("qwen4-fast")
}

pub fn q4fast_current_dir(engines_root: &Path) -> PathBuf {
    q4fast_managed_root(engines_root).join("current")
}

pub fn q4fast_serve_py(engines_root: &Path) -> PathBuf {
    q4fast_current_dir(engines_root).join("tools/serve.py")
}

pub fn q4fast_venv_dir(engines_root: &Path) -> PathBuf {
    engines_root.join("qwen4-fast-venv")
}

pub fn venv_python_path(venv_dir: &Path, os: &str) -> PathBuf {
    if os == "windows" {
        venv_dir.join("Scripts/python.exe")
    } else {
        venv_dir.join("bin/python3")
    }
}

/// Path of the native binary expected inside an installed `current` dir.
pub fn q4fast_binary_in(current_dir: &Path, os: &str) -> PathBuf {
    if os == "macos" {
        current_dir.join("qwen4_fast_metal")
    } else {
        current_dir.join("qwen4_fast")
    }
}

#[cfg(test)]
mod engine_tests;
#[cfg(test)]
mod install_tests;
#[cfg(test)]
mod tests;
