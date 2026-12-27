//! Managed-first standalone Strata CLI resolution with injected paths for hermetic tests.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use super::manifest::managed_strata_cli;

/// Default managed engines root when caller has no store `engines_root` (`<data root>/engines`).
pub fn default_managed_engines_root() -> PathBuf {
    tessari_chat_constants::models_dir::default_models_data_root().join("engines")
}

/// Resolution order: explicit `TESSARI_CHAT_STRATA` -> our managed `current/bin/strata` ->
/// desktop bundle (if still present) -> `~/.local/bin/strata` -> PATH -> Homebrew `/opt/homebrew/bin`.
pub fn resolve_strata_with(
    engines_root: &Path,
    home: Option<&Path>,
    path_env: Option<&OsStr>,
    env_override: Option<std::ffi::OsString>,
    bundled_app_cli: &Path,
) -> Option<PathBuf> {
    if let Some(custom) = env_override {
        let p = PathBuf::from(custom);
        if p.is_file() {
            return Some(p);
        }
    }
    let managed = managed_strata_cli(engines_root);
    if managed.is_file() {
        return Some(managed);
    }
    if bundled_app_cli.is_file() {
        return Some(bundled_app_cli.to_path_buf());
    }
    if let Some(h) = home {
        let terminal = h.join(".local/bin/strata");
        if terminal.is_file() {
            return Some(terminal);
        }
    }
    let mut dirs: Vec<PathBuf> = path_env
        .map(|p| std::env::split_paths(p).collect())
        .unwrap_or_default();
    dirs.push(PathBuf::from("/opt/homebrew/bin"));
    dirs.push(PathBuf::from("/usr/local/bin"));
    for dir in dirs {
        for name in strata_exe_names() {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn strata_exe_names() -> &'static [&'static str] {
    #[cfg(windows)]
    {
        &["strata.exe", "strata"]
    }
    #[cfg(not(windows))]
    {
        &["strata"]
    }
}
