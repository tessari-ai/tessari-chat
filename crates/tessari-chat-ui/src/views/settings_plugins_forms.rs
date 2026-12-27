//! `Add plugin` tab forms for the three install methods and home-folder drop hint.

use gpui::{div, px, Context, InteractiveElement, ParentElement, Styled};
use gpui_component::{h_flex, v_flex};

use crate::theme::Theme;
use crate::views::RootView;

use super::settings::{caption, section_card};
use super::settings_plugins_actions::{PluginActionRequest, PluginFolderChoice};
use super::settings_plugins_widgets::{
    plugin_button, plugin_input, plugin_primary_button, plugin_selected_folder_row,
};

/// Renders the `Add plugin` tab forms (drop hint plus the three shared source forms).
pub(crate) fn add_plugin_forms(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    v_flex()
        .w_full()
        .gap(px(theme.space_4))
        .child(
            div()
                .id("plugins-home-drop-hint")
                .debug_selector(|| "plugins-home-drop-hint".to_string())
                .text_sm()
                .text_color(t.text_primary)
                .child("Tip: you can also drop a plugin folder directly into the home plugins folder and click Scan on the Installed tab."),
        )
        .child(plugin_source_forms(this, theme, cx))
}

/// Shared three plugin source forms (copy folder, clone git, link folder) reused by Add and Marketplaces tabs.
/// Rendered inside one active tab branch at a time, so selectors never coexist across tabs.
pub(crate) fn plugin_source_forms(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    v_flex()
        .w_full()
        .gap(px(theme.space_4))
        .child(
            section_card("1. Install copy from folder", theme)
                .child(caption("Copies the chosen folder into the home plugins directory.", theme))
                .child(plugin_selected_folder_row(
                    "plugins-install-folder-selected",
                    this.plugin_install_folder_selected.as_deref(),
                    theme,
                ))
                .child(
                    h_flex()
                        .gap(px(theme.space_2))
                        .child(
                            plugin_button("plugins-install-folder-choose-btn", "Choose folder...", theme)
                                .on_click(cx.listener(|this, _e, _w, cx| {
                                    this.choose_plugin_folder(PluginFolderChoice::InstallCopy, cx);
                                })),
                        )
                        .child(
                            plugin_primary_button("plugins-install-folder-btn", "Install copy", theme)
                                .on_click(cx.listener(|this, _e, _w, cx| {
                                    this.confirm_chosen_plugin_folder(PluginFolderChoice::InstallCopy, cx);
                                })),
                        ),
                ),
        )
        .child(
            section_card("2. Clone from Git repository", theme)
                .child(caption("Clones into the home plugins folder; git pull updates are supported.", theme))
                .child(plugin_input("plugins-git-url-input", &this.plugin_git_url_input, theme))
                .child(plugin_input("plugins-git-ref-input", &this.plugin_git_ref_input, theme))
                .child(
                    plugin_primary_button("plugins-git-clone-btn", "Clone & install", theme)
                        .on_click(cx.listener(|this, _e, _w, cx| {
                            let url = this.plugin_git_url_input.read(cx).value().trim().to_string();
                            let rf = this.plugin_git_ref_input.read(cx).value().trim().to_string();
                            let reference = if rf.is_empty() { None } else { Some(rf) };
                            this.run_plugin_action(PluginActionRequest::InstallGit(url, reference), cx);
                        })),
                ),
        )
        .child(
            section_card("3. Link existing plugin folder (no copy)", theme)
                .child(caption("Links the chosen folder in place like a custom skill folder. Never modified by git pull.", theme))
                .child(plugin_selected_folder_row(
                    "plugins-external-folder-selected",
                    this.plugin_link_folder_selected.as_deref(),
                    theme,
                ))
                .child(
                    h_flex()
                        .gap(px(theme.space_2))
                        .child(
                            plugin_button("plugins-external-folder-choose-btn", "Choose folder...", theme)
                                .on_click(cx.listener(|this, _e, _w, cx| {
                                    this.choose_plugin_folder(PluginFolderChoice::LinkExternal, cx);
                                })),
                        )
                        .child(
                            plugin_primary_button("plugins-link-external-btn", "Link folder", theme)
                                .on_click(cx.listener(|this, _e, _w, cx| {
                                    this.confirm_chosen_plugin_folder(PluginFolderChoice::LinkExternal, cx);
                                })),
                        ),
                ),
        )
}
