//! App bridge for user-click LSP server installation into app-managed folder.

use std::path::{Path, PathBuf};

use tessari_chat_infrastructure::lsp::{install_lsp_server_with, LspInstallDeps, LspServerKind};

pub(crate) fn managed_lsp_servers_root(engines_root: &Path) -> PathBuf {
    engines_root
        .parent()
        .map(|p| p.join("lsp-servers"))
        .unwrap_or_else(|| PathBuf::from("lsp-servers"))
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

pub(crate) async fn install_lsp_servers_at(
    engines_root: &Path,
    server_id: &str,
) -> Result<String, String> {
    install_lsp_server_for_root(
        &managed_lsp_servers_root(engines_root),
        server_id,
        &LspInstallDeps::real(),
    )
    .await
}
