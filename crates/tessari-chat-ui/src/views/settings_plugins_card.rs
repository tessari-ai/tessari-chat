//! Installed tab of Settings Plugins: list, actions, status and review banner per plugin.

use gpui::IntoElement;
use gpui::StatefulInteractiveElement;
use gpui::{div, px, Context, FontWeight, InteractiveElement, ParentElement, SharedString, Styled};
use gpui_component::{h_flex, v_flex};

use crate::plugin_state::PluginItem;
use crate::theme::Theme;
use crate::views::RootView;

use super::chat_typography::settings_caption_px;
use super::settings::{caption, section_card};
use super::settings_plugins_actions::PluginActionRequest;
use super::settings_plugins_widgets::plugin_button;

pub(crate) fn installed_tab(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    let count = this.plugin_items.len();
    let mut col = v_flex().w_full().gap(px(theme.space_3)).child(
        h_flex()
            .w_full()
            .justify_between()
            .items_center()
            .child(
                div()
                    .id("plugin-count-label")
                    .debug_selector(|| "plugin-count-label".to_string())
                    .text_sm()
                    .font_weight(FontWeight::BOLD)
                    .text_color(t.text_primary)
                    .child(format!("{count} plugin(s) registered")),
            )
            .child(
                plugin_button("plugins-refresh-btn", "Scan plugins folder", theme).on_click(
                    cx.listener(|this, _e, _w, cx| {
                        this.run_plugin_action(PluginActionRequest::Scan, cx);
                    }),
                ),
            ),
    );
    if this.plugin_items.is_empty() {
        return col.child(
            div()
                .id("plugin-empty-state")
                .debug_selector(|| "plugin-empty-state".to_string())
                .text_sm()
                .text_color(t.text_secondary)
                .child("No plugins registered yet. Drop a folder into the home plugins directory and click Scan, or use Add plugin."),
        );
    }
    for (idx, item) in this.plugin_items.iter().enumerate() {
        col = col.child(plugin_card(this, idx, item, theme, cx));
    }
    col
}

fn plugin_card(
    _this: &RootView,
    idx: usize,
    item: &PluginItem,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    let id = item.id.clone();
    let mut card = section_card(
        format!(
            "{}  {}",
            item.name,
            if item.version.is_empty() {
                String::new()
            } else {
                format!("v{}", item.version)
            }
        ),
        theme,
    )
    .child(
        h_flex()
            .gap(px(theme.space_2))
            .items_center()
            .child(
                div()
                    .id(SharedString::from(format!("plugin-badge-{idx}")))
                    .debug_selector(move || format!("plugin-badge-{idx}"))
                    .rounded(px(theme.radius_interactive))
                    .border_1()
                    .border_color(t.accent)
                    .px_2()
                    .py_0p5()
                    .text_size(px(settings_caption_px()))
                    .text_color(t.text_primary)
                    .child(format!("Plugin: {}", item.name)),
            )
            .child(caption(format!("Origin: {}", item.origin), theme)),
    )
    .child(
        div()
            .id(SharedString::from(format!("plugin-status-{idx}")))
            .debug_selector(move || format!("plugin-status-{idx}"))
            .text_sm()
            .font_weight(if item.enabled {
                FontWeight::BOLD
            } else {
                FontWeight::NORMAL
            })
            .text_color(t.text_primary)
            .child(if item.enabled {
                "Status: Enabled"
            } else {
                "Status: Disabled"
            }),
    )
    .child(
        div()
            .id(SharedString::from(format!("plugin-counts-{idx}")))
            .debug_selector(move || format!("plugin-counts-{idx}"))
            .text_size(px(settings_caption_px()))
            .text_color(t.text_secondary)
            .child(format!(
                "Skills: {}, Commands: {}, MCP: {}, Declarative hooks: {}, Command hooks: {}",
                item.skills_count,
                item.commands_count,
                item.mcp_servers_count,
                item.declarative_hooks_count,
                item.command_hooks_count
            )),
    )
    .child(caption(format!("Folder: {}", item.plugin_dir), theme))
    .child(
        div()
            .id(SharedString::from(format!("plugin-trust-status-{idx}")))
            .text_size(px(settings_caption_px()))
            .text_color(t.text_secondary)
            .child(if item.trust_command_hooks {
                "External command hooks trust: On (scripts can run)"
            } else {
                "External command hooks trust: Off (scripts skipped)"
            }),
    );

    if !item.skills_preview.is_empty()
        || !item.commands_preview.is_empty()
        || !item.mcp_names.is_empty()
    {
        card = card.child(
            v_flex()
                .gap(px(2.0))
                .children(item.skills_preview.iter().take(5).map(|s| {
                    caption(format!("Skill: {s} | Plugin: {}", item.name), theme).into_any_element()
                }))
                .children(item.commands_preview.iter().take(5).map(|c| {
                    caption(format!("Command: {c} | Plugin: {}", item.name), theme)
                        .into_any_element()
                }))
                .children(item.mcp_names.iter().take(5).map(|m| {
                    caption(format!("MCP: {m} | Plugin: {}", item.name), theme).into_any_element()
                })),
        );
    }

    if item.pending_capability_review {
        card = card.child(
            v_flex()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .id(SharedString::from(format!("plugin-review-warning-{idx}")))
                        .debug_selector(move || format!("plugin-review-warning-{idx}"))
                        .text_sm()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.error)
                        .child("Hooks or MCP definitions changed on update - review and apply before trusting or connecting them."),
                )
                .child(
                    plugin_button(&format!("plugin-apply-review-{idx}"), "Apply updated capabilities", theme)
                        .on_click({
                            let id = id.clone();
                            cx.listener(move |this, _e, _w, cx| {
                                this.run_plugin_action(PluginActionRequest::ApplyReview(id.clone()), cx);
                            })
                        }),
                ),
        );
    }

    let mut buttons = h_flex()
        .flex_wrap()
        .items_center()
        .gap(px(theme.space_2))
        .child(
            super::switch_controls::ios_switch(
                format!("plugin-toggle-{idx}"),
                format!("plugin-toggle-{idx}"),
                format!("Toggle plugin {} enabled", item.name),
                item.enabled,
                true,
                theme,
            )
            .on_click({
                let id = id.clone();
                let next = !item.enabled;
                cx.listener(move |this, _e, _w, cx| {
                    this.run_plugin_action(PluginActionRequest::SetEnabled(id.clone(), next), cx);
                })
            }),
        );
    buttons = buttons.child(
        plugin_button(&format!("plugin-open-{idx}"), "Open details", theme).on_click({
            let detail_id = id.clone();
            cx.listener(move |this, _e, _w, cx| {
                this.plugin_detail_id = Some(detail_id.clone());
                this.plugins_error = None;
                cx.notify();
            })
        }),
    );
    if item.is_git {
        buttons = buttons.child(
            plugin_button(&format!("plugin-update-{idx}"), "Update (git pull)", theme).on_click({
                let id = id.clone();
                cx.listener(move |this, _e, _w, cx| {
                    this.run_plugin_action(PluginActionRequest::UpdateGit(id.clone()), cx);
                })
            }),
        );
    }
    buttons = buttons
        .child(
            super::switch_controls::ios_switch(
                format!("plugin-trust-{idx}"),
                format!("plugin-trust-{idx}"),
                format!("Trust command hooks for {}", item.name),
                item.trust_command_hooks,
                true,
                theme,
            )
            .on_click({
                let id = id.clone();
                let next = !item.trust_command_hooks;
                cx.listener(move |this, _e, _w, cx| {
                    this.run_plugin_action(PluginActionRequest::SetTrust(id.clone(), next), cx);
                })
            }),
        )
        .child(
            plugin_button(
                &format!("plugin-remove-{idx}"),
                "Remove (keep files)",
                theme,
            )
            .on_click({
                let id = id.clone();
                cx.listener(move |this, _e, _w, cx| {
                    this.run_plugin_action(PluginActionRequest::Remove(id.clone()), cx);
                })
            }),
        );
    card = card.child(buttons);
    card = card.child(caption(
        "Command hooks run external scripts with your user permissions when trust is On.",
        theme,
    ));

    for w in item.warnings.iter().take(4) {
        card = card.child(caption(format!("Warning: {w}"), theme));
    }
    if let Some(err) = &item.last_error {
        card = card.child(
            div()
                .text_size(px(settings_caption_px()))
                .text_color(t.error)
                .child(format!("Plugin load error: {err}")),
        );
    }
    div().w_full().child(
        div()
            .id(SharedString::from(format!("plugin-card-{idx}")))
            .debug_selector(move || format!("plugin-card-{idx}"))
            .w_full()
            .child(card),
    )
}
