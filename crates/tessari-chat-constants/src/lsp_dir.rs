//! Pure managed LSP server root and binary relative-path helpers shared by app, UI and infra.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::{DATA_ROOT_ENV, LSP_DIR};

/// Managed LSP root sitting beside `engines` inside the app data root (`<data root>/lsp`).
pub fn lsp_root_from_engines_root(engines_root: &Path) -> PathBuf {
    engines_root
        .parent()
        .map(|p| p.join(LSP_DIR))
        .unwrap_or_else(|| PathBuf::from(LSP_DIR))
}

/// Default managed LSP root (`TESSARI_CHAT_DATA_ROOT` override or default data root + `lsp`).
pub fn default_lsp_root() -> PathBuf {
    let data_root = std::env::var_os(DATA_ROOT_ENV)
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(crate::models_dir::default_models_data_root);
    data_root.join(LSP_DIR)
}

/// Relative path of a managed server binary under `lsp` root for a stable server id.
pub fn lsp_managed_binary_rel(server_id: &str) -> Option<PathBuf> {
    match server_id {
        "rust" => Some(PathBuf::from("rust-analyzer/rust-analyzer")),
        "typescript" => Some(PathBuf::from(
            "typescript/node_modules/.bin/typescript-language-server",
        )),
        "python" => Some(PathBuf::from("python/node_modules/.bin/pyright-langserver")),
        _ => None,
    }
}

/// Absolute managed binary path for `server_id` under `managed_root` (`None` for unknown id).
pub fn lsp_managed_binary_path(managed_root: &Path, server_id: &str) -> Option<PathBuf> {
    lsp_managed_binary_rel(server_id).map(|rel| managed_root.join(rel))
}

/// Augments `path_env` (or process `PATH` when `None`) with Node/Homebrew bin dirs for LSP child processes.
/// Existing `path_env` order is preserved (custom overrides win); `/usr/bin` and `/bin` are always present so
/// shell-script children still find core utilities even when given a bare or empty base PATH.
pub fn lsp_augmented_path(path_env: Option<OsString>) -> OsString {
    let base = path_env
        .or_else(|| std::env::var_os("PATH"))
        .unwrap_or_default();
    let mut parts: Vec<PathBuf> = Vec::new();
    for p in std::env::split_paths(&base) {
        if !p.as_os_str().is_empty() && !parts.contains(&p) {
            parts.push(p);
        }
    }
    let mut extras = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        extras.push(home.join(".local/bin"));
    }
    extras.push(PathBuf::from("/usr/bin"));
    extras.push(PathBuf::from("/bin"));
    for extra in extras {
        if !parts.contains(&extra) {
            parts.push(extra);
        }
    }
    std::env::join_paths(&parts).unwrap_or(base)
}

#[cfg(test)]
mod path_tests {
    use super::*;

    fn dirs(path: &OsString) -> Vec<PathBuf> {
        std::env::split_paths(path).collect()
    }

    #[test]
    fn test_lsp_augmented_path_gui_base_adds_homebrew_and_keeps_system_dirs() {
        let path = lsp_augmented_path(Some(OsString::from("/usr/bin:/bin:/usr/sbin:/sbin")));
        let list = dirs(&path);
        assert!(
            list.contains(&PathBuf::from("/opt/homebrew/bin")),
            "GUI PATH must include Homebrew node dir: {list:?}"
        );
        assert!(list.contains(&PathBuf::from("/usr/local/bin")));
        assert!(list.contains(&PathBuf::from("/usr/bin")));
        assert!(list.contains(&PathBuf::from("/bin")));
    }

    #[test]
    fn test_lsp_augmented_path_custom_dir_stays_first_and_dedupes() {
        let custom = "/tmp/tessari-test-custom-node-bin";
        let path = lsp_augmented_path(Some(OsString::from(format!(
            "{custom}:/opt/homebrew/bin:{custom}"
        ))));
        let list = dirs(&path);
        assert_eq!(list.first().map(PathBuf::as_path), Some(Path::new(custom)));
        let homebrew_count = list
            .iter()
            .filter(|p| p.as_path() == Path::new("/opt/homebrew/bin"))
            .count();
        assert_eq!(homebrew_count, 1, "homebrew dir must not duplicate");
        assert!(list.contains(&PathBuf::from("/usr/bin")));
    }

    #[test]
    fn test_lsp_augmented_path_empty_base_keeps_usr_bin_for_script_tools() {
        let path = lsp_augmented_path(Some(OsString::new()));
        let list = dirs(&path);
        assert!(list.contains(&PathBuf::from("/usr/bin")));
        assert!(list.contains(&PathBuf::from("/bin")));
        assert!(list.contains(&PathBuf::from("/opt/homebrew/bin")));
    }
}
