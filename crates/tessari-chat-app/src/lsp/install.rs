//! App bridge for user-click LSP server installation into app-managed folder.

use std::path::{Path, PathBuf};

use tessari_chat_infrastructure::lsp::{install_lsp_server_with, LspInstallDeps, LspServerKind};

use crate::StorageStore;

pub(crate) fn managed_lsp_servers_root(engines_root: &Path) -> PathBuf {
    tessari_chat_constants::lsp_dir::lsp_root_from_engines_root(engines_root)
}

/// Shared install + id validation helper (injectable `deps` for offline tests).
pub(crate) async fn install_lsp_server_for_root(
    managed_root: &Path,
    server_id: &str,
    deps: &LspInstallDeps,
) -> Result<String, String> {
    let kind = LspServerKind::from_id(server_id)
        .ok_or_else(|| format!("unknown LSP server kind '{server_id}'"))?;
    let path = install_lsp_server_with(kind, managed_root, deps)
        .await
        .map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().into_owned())
}

impl StorageStore {
    /// Explicit `Install` click install seam; `deps` injectable for offline tests.
    /// Runs on the shared tokio runtime via `bridge` so GPUI `cx.spawn` callers never
    /// poll `reqwest` timers or `tokio::process`/`tokio::fs` off reactor context.
    pub(crate) async fn install_lsp_server_with_deps(
        &self,
        server_id: &str,
        deps: LspInstallDeps,
    ) -> Result<String, String> {
        let managed_root = managed_lsp_servers_root(self.engines_root_path());
        let server_id = server_id.to_string();
        crate::runtime::bridge(async move {
            install_lsp_server_for_root(&managed_root, &server_id, &deps).await
        })
        .await
    }
}
