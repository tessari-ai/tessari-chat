//! Pure managed LSP server root and binary relative-path helpers shared by app, UI and infra.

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
