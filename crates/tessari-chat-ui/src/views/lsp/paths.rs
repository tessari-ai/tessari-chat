//! Pure LSP install-folder and trusted-folder copy helpers for Settings -> LSP card.

use std::path::Path;

/// Visible caption naming the managed server install folder (`<app data root>/lsp`).
pub(super) fn lsp_install_folder_line(managed_root: &Path) -> String {
    format!(
        "Server install folder (app data root + lsp): {}",
        managed_root.display()
    )
}

/// Label for the LSP server install action button given busy and installed state.
pub(super) fn lsp_install_button_label(installing: bool, installed: bool) -> &'static str {
    if installing {
        "Installing..."
    } else if installed {
        "Reinstall"
    } else {
        "Install"
    }
}

/// Non-vague empty-state hint distinguishing project trust roots from install folder.
pub(super) fn trusted_roots_empty_text() -> &'static str {
    "No trusted project folders added yet - add a project folder here to allow post-edit checks inside it. Language servers themselves install into the LSP folder shown below."
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lsp_install_folder_line_names_data_root_lsp_path() {
        let root = Path::new("/tmp/tessari-data/lsp");
        let line = lsp_install_folder_line(root);
        assert!(
            line.contains("/tmp/tessari-data/lsp"),
            "install folder line must show the exact managed root path: {line}"
        );
        assert!(
            line.contains("lsp") && line.contains("data root"),
            "install folder line must explain root + lsp location: {line}"
        );
    }

    #[test]
    fn test_lsp_install_button_label_reflects_installing_and_installed_states() {
        assert_eq!(lsp_install_button_label(true, false), "Installing...");
        assert_eq!(lsp_install_button_label(false, false), "Install");
        assert_eq!(lsp_install_button_label(false, true), "Reinstall");
        assert_eq!(lsp_install_button_label(true, true), "Installing...");
    }

    #[test]
    fn test_trusted_roots_empty_text_explains_scope_not_bare_missing_message() {
        let text = trusted_roots_empty_text();
        assert_ne!(text, "No trusted folders added yet.");
        assert!(text.contains("project"), "mentions project folders: {text}");
        assert!(
            text.to_lowercase().contains("install"),
            "distinguishes from install folder: {text}"
        );
    }
}
