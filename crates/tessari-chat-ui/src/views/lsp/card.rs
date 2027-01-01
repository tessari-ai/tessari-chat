//! Settings -> LSP card for opt-in post-edit LSP diagnostics and user-click server install.

use std::ffi::OsString;
use std::path::PathBuf;

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::app_settings::LspDiagnosticsSettings;
use crate::theme::Theme;

use crate::views::chat_typography::settings_caption_px;
use crate::views::settings::{caption, section_card};
use crate::views::settings_plugins_widgets::plugin_button;
use crate::views::RootView;

use super::paths::{lsp_install_button_label, lsp_install_folder_line, trusted_roots_empty_text};

/// Catalog of installable server rows: `(kind_id, row_title, binary_name)`.
pub(super) fn lsp_server_catalog() -> [(&'static str, &'static str, &'static str); 3] {
    [
        ("rust", "Rust (rust-analyzer)", "rust-analyzer"),
        (
            "typescript",
            "TypeScript / JavaScript (typescript-language-server)",
            "typescript-language-server",
        ),
        ("python", "Python (pyright)", "pyright-langserver"),
    ]
}

/// Pure binary presence probe: explicit override -> `PATH` -> app-managed binary path.
pub(super) fn server_installed_display_in(
    override_path: &str,
    binary_name: &str,
    path_env: Option<OsString>,
    managed_binary: Option<&std::path::Path>,
) -> (bool, String) {
    let override_trimmed = override_path.trim();
    if !override_trimmed.is_empty() {
        let p = PathBuf::from(override_trimmed);
        if p.is_file() {
            return (true, p.to_string_lossy().into_owned());
        }
        return (
            false,
            format!("Configured path not found at {override_trimmed}"),
        );
    }
    if let Some(os) = path_env {
        for dir in std::env::split_paths(&os) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(binary_name);
            if candidate.is_file() {
                return (true, candidate.to_string_lossy().into_owned());
            }
        }
    }
    if let Some(managed) = managed_binary {
        if managed.is_file() {
            return (true, managed.to_string_lossy().into_owned());
        }
    }
    (
        false,
        "Binary not found on PATH or app LSP folder".to_string(),
    )
}

/// Pure append-if-missing of trusted root string.
pub(super) fn add_trusted_root(list: &[String], path: &str) -> Vec<String> {
    let mut out = list.to_vec();
    if !path.trim().is_empty() && !out.iter().any(|p| p == path) {
        out.push(path.to_string());
    }
    out
}

/// Pure removal by index of trusted root string.
pub(super) fn remove_trusted_root(list: &[String], idx: usize) -> Vec<String> {
    list.iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, s)| s.clone())
        .collect()
}

fn binary_override_field<'a>(s: &'a LspDiagnosticsSettings, id: &str) -> &'a str {
    match id {
        "rust" => &s.rust_analyzer_path,
        "typescript" => &s.ts_server_path,
        "python" => &s.pyright_path,
        _ => "",
    }
}

impl RootView {
    pub(crate) fn choose_lsp_trusted_folder(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose a trusted local project folder for LSP".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = match receiver.await {
                Ok(Ok(Some(mut paths))) => paths.pop(),
                _ => None,
            };
            if let Some(path) = picked {
                let _ = this.update(&mut *cx, |v, cx| {
                    let raw = path.to_string_lossy().into_owned();
                    let mut updated = v.state.app_settings.clone();
                    updated.lsp_diagnostics.trusted_roots =
                        add_trusted_root(&updated.lsp_diagnostics.trusted_roots, &raw);
                    v.dispatch(Message::AppSettingsChanged(updated), cx);
                });
            }
        })
        .detach();
    }

    pub(crate) fn start_lsp_install(&mut self, server_id: &'static str, cx: &mut Context<Self>) {
        if self.lsp_install_busy.is_some() {
            return;
        }
        self.lsp_install_busy = Some(server_id.to_string());
        self.lsp_install_notes
            .insert(server_id.to_string(), "Installing...".to_string());
        cx.notify();
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.install_lsp_server(server_id.to_string()).await;
            let _ = this.update(&mut *cx, |v, cx| {
                v.lsp_install_busy = None;
                v.apply_lsp_install_result(server_id, result, cx);
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn apply_lsp_install_result(
        &mut self,
        server_id: &str,
        result: Result<String, String>,
        cx: &mut Context<Self>,
    ) {
        match result {
            Ok(path) => {
                let mut updated = self.state.app_settings.clone();
                updated
                    .lsp_diagnostics
                    .set_binary_override(server_id, path.clone());
                self.state.app_settings = updated.clone();
                self.lsp_install_notes
                    .insert(server_id.to_string(), format!("Installed: {path}"));
                self.dispatch(Message::AppSettingsChanged(updated), cx);
            }
            Err(e) => {
                self.lsp_install_notes
                    .insert(server_id.to_string(), format!("Install failed: {e}"));
            }
        }
    }
}

pub(crate) fn lsp_diagnostics_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    let settings = &this.state.app_settings.lsp_diagnostics;
    let enabled = settings.enabled;
    let busy_id = this.lsp_install_busy.clone();

    let mut card = section_card("Post-edit LSP diagnostics", theme)
        .child(caption(
            "Opt-in: after a successful write/edit, checks the file in the local workspace root with an already-installed language server (rust-analyzer, typescript-language-server, pyright). Never runs on remote SSH chats and never downloads servers during edits. Folders must be explicitly trusted below.",
            theme,
        ))
        .child(
            h_flex()
                .w_full()
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    crate::views::switch_controls::ios_switch(
                        "lsp-diagnostics-toggle",
                        "lsp-diagnostics-toggle".to_string(),
                        "Toggle post-edit LSP diagnostics",
                        enabled,
                        true,
                        theme,
                    )
                    .on_click(cx.listener(|this, _e, _w, cx| {
                        let mut updated = this.state.app_settings.clone();
                        updated.lsp_diagnostics.enabled = !updated.lsp_diagnostics.enabled;
                        this.dispatch(Message::AppSettingsChanged(updated), cx);
                    })),
                )
                .child(
                    div()
                        .id("lsp-diagnostics-status")
                        .debug_selector(|| "lsp-diagnostics-status".to_string())
                        .text_size(px(settings_caption_px()))
                        .text_color(t.text_secondary)
                        .child(if enabled { "Enabled" } else { "Disabled" }),
                ),
        )
        .child(
            div()
                .text_size(px(settings_caption_px()))
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child("Trusted local folders (only files inside these folders are checked):"),
        );

    if settings.trusted_roots.is_empty() {
        card = card.child(caption(trusted_roots_empty_text(), theme));
    }
    for (idx, root) in settings.trusted_roots.iter().enumerate() {
        let sel = format!("lsp-trusted-remove-{idx}");
        card = card.child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(0.0))
                        .text_size(px(settings_caption_px()))
                        .text_color(t.text_primary)
                        .child(root.clone()),
                )
                .child(
                    plugin_button(&sel, "Remove", theme)
                        .accessibility_label(format!("Remove trusted folder {root}"))
                        .on_click(cx.listener(move |this, _e, _w, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.lsp_diagnostics.trusted_roots =
                                remove_trusted_root(&updated.lsp_diagnostics.trusted_roots, idx);
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        })),
                ),
        );
    }

    let managed_root = this
        .store
        .lsp_managed_root()
        .unwrap_or_else(tessari_chat_constants::lsp_dir::default_lsp_root);

    card = card
        .child(
            h_flex().child(
                plugin_button("lsp-trusted-add", "Add trusted folder...", theme)
                    .accessibility_label("Add trusted folder via native folder dialog")
                    .on_click(cx.listener(|this, _e, _w, cx| {
                        this.choose_lsp_trusted_folder(cx);
                    })),
            ),
        )
        .child(
            div()
                .text_size(px(settings_caption_px()))
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child("Language servers - click Install to download/install into the app folder:"),
        )
        .child(
            div()
                .id("lsp-install-folder")
                .debug_selector(|| "lsp-install-folder".to_string())
                .text_size(px(settings_caption_px()))
                .text_color(t.text_secondary)
                .child(lsp_install_folder_line(&managed_root)),
        );

    for (id, title, bin_name) in lsp_server_catalog() {
        let override_path = binary_override_field(settings, id);
        let managed_bin =
            tessari_chat_constants::lsp_dir::lsp_managed_binary_path(&managed_root, id);
        let (installed, detail) = server_installed_display_in(
            override_path,
            bin_name,
            Some(tessari_chat_constants::lsp_dir::lsp_augmented_path(
                std::env::var_os("PATH"),
            )),
            managed_bin.as_deref(),
        );
        let installing = busy_id.as_deref() == Some(id);
        let note_id = format!("lsp-install-note-{id}");
        let note_text = this
            .lsp_install_notes
            .get(id)
            .cloned()
            .unwrap_or_else(String::new);
        let status_line = if installed {
            format!("Status: Installed - {detail}")
        } else {
            format!("Status: Not installed ({detail})")
        };

        let mut row = v_flex()
            .w_full()
            .py(px(6.0))
            .gap(px(theme.space_1))
            .child(
                h_flex()
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(px(theme.space_2))
                    .child(
                        div()
                            .text_size(px(settings_caption_px()))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(t.text_primary)
                            .child(title),
                    )
                    .child(
                        plugin_button(
                            &format!("lsp-install-{id}"),
                            lsp_install_button_label(installing, installed),
                            theme,
                        )
                        .accessibility_label(format!("Install language server for {title}"))
                        .on_click(cx.listener(move |this, _e, _w, cx| {
                            this.start_lsp_install(id, cx);
                        })),
                    ),
            )
            .child(caption(status_line, theme));
        if !note_text.is_empty() {
            row = row.child(
                div()
                    .id(SharedString::from(note_id.clone()))
                    .debug_selector(move || note_id.clone())
                    .text_size(px(settings_caption_px()))
                    .text_color(t.text_secondary)
                    .child(note_text.clone()),
            );
        }
        card = card.child(row);
    }

    card
}

#[cfg(test)]
mod pure_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn set_binary_override_maps_each_slot_and_rejects_unknown() {
        let mut s = LspDiagnosticsSettings::default();
        assert!(s.set_binary_override("rust", "/a/ra".to_string()));
        assert!(s.set_binary_override("typescript", "/b/ts".to_string()));
        assert!(s.set_binary_override("python", "/c/py".to_string()));
        assert!(!s.set_binary_override("ruby", "/d/rb".to_string()));
        assert_eq!(s.rust_analyzer_path, "/a/ra");
        assert_eq!(s.ts_server_path, "/b/ts");
        assert_eq!(s.pyright_path, "/c/py");
    }

    #[test]
    fn trusted_root_add_dedupes_and_remove_by_index() {
        let base = vec!["/a".to_string()];
        let added = add_trusted_root(&base, "/b");
        assert_eq!(added, vec!["/a".to_string(), "/b".to_string()]);
        assert_eq!(add_trusted_root(&added, "/a"), added);
        assert_eq!(add_trusted_root(&added, "  "), added);
        assert_eq!(remove_trusted_root(&added, 0), vec!["/b".to_string()]);
        assert_eq!(remove_trusted_root(&added, 9), added);
    }

    #[test]
    fn server_installed_display_checks_override_then_injected_path() {
        let dir = std::env::temp_dir().join(format!("lsp-ui-probe-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bin_path = dir.join("fake-pyright-langserver");
        std::fs::write(&bin_path, "#!/bin/sh\n").expect("write fake bin");
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        let path_env = Some(OsString::from(&dir));

        let (ok1, p1) =
            server_installed_display_in("", "fake-pyright-langserver", path_env.clone(), None);
        assert!(ok1, "found binary on injected PATH");
        assert!(p1.ends_with("fake-pyright-langserver"));

        let explicit = bin_path.to_string_lossy().into_owned();
        let (ok2, _) = server_installed_display_in(
            &explicit,
            "other-name",
            Some(OsString::from("/nonexistent-dir-xyz")),
            None,
        );
        assert!(
            ok2,
            "explicit existing override path wins even when not on PATH"
        );

        let (ok3, missing) = server_installed_display_in(
            &dir.join("missing").to_string_lossy(),
            "fake-pyright-langserver",
            Some(OsString::new()),
            None,
        );
        assert!(!ok3, "nonexistent explicit override reports not found");
        assert!(missing.contains("not found") || missing.contains("Not found"));

        let (ok4, _) = server_installed_display_in(
            "",
            "definitely-missing-lsp-bin-xyz",
            Some(OsString::from("/nonexistent-dir-xyz")),
            None,
        );
        assert!(!ok4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lsp_status_detects_managed_root_binary_when_not_on_path() {
        let root = tessari_chat_constants::lsp_dir::lsp_root_from_engines_root(
            std::path::Path::new("/tmp/lsp-ui-c21/engines"),
        );
        assert_eq!(root, std::path::PathBuf::from("/tmp/lsp-ui-c21/lsp"));
        let dir = std::env::temp_dir().join(format!("lsp-ui-managed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let managed_root = dir.join("lsp");
        let managed_bin =
            tessari_chat_constants::lsp_dir::lsp_managed_binary_path(&managed_root, "python")
                .unwrap_or_default();
        std::fs::create_dir_all(managed_bin.parent().unwrap_or(&managed_root))
            .unwrap_or_else(|e| panic!("mkdir managed: {e}"));
        std::fs::write(&managed_bin, "#!/bin/sh\n").unwrap_or_else(|e| panic!("write bin: {e}"));

        let (ok, detail) = server_installed_display_in(
            "",
            "pyright-langserver",
            Some(OsString::from("/nonexistent-lsp-path-xyz")),
            Some(&managed_bin),
        );
        assert!(
            ok,
            "status must find server installed in app managed lsp root"
        );
        assert_eq!(detail, managed_bin.to_string_lossy().into_owned());

        let (bad_ov, _) = server_installed_display_in(
            &dir.join("missing-override").to_string_lossy(),
            "pyright-langserver",
            Some(OsString::new()),
            Some(&managed_bin),
        );
        assert!(
            !bad_ov,
            "explicit invalid override is not masked by managed binary"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
