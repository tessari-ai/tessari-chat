//! Plugin detail drill-in screen: master switch plus per-skill, per-hook and per-MCP toggles.

use gpui::{div, px, Context, FontWeight, ParentElement, StatefulInteractiveElement, Styled};
use gpui_component::{h_flex, v_flex};

use crate::plugin_state::PluginItem;
use crate::theme::Theme;
use crate::views::RootView;

use super::settings::{caption, section_card};
use super::settings_plugins_actions::PluginActionRequest;
use super::settings_plugins_widgets::plugin_button;

fn status_line(text: String, enabled: bool, theme: &Theme) -> gpui::Div {
    div()
        .text_sm()
        .font_weight(if enabled {
            FontWeight::BOLD
        } else {
            FontWeight::NORMAL
        })
        .text_color(theme.colors.text_primary)
        .child(text)
}

/// Renders the drill-in view for one plugin identified by `item`.
pub(crate) fn plugin_detail_screen(
    item: &PluginItem,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    let mut root = v_flex().w_full().gap(px(theme.space_4));

    root = root
        .child(
            h_flex()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    plugin_button("plugin-detail-back", "Back to plugins", theme).on_click(
                        cx.listener(|this, _e, _w, cx| {
                            this.plugin_detail_id = None;
                            cx.notify();
                        }),
                    ),
                )
                .child(
                    super::switch_controls::ios_switch(
                        "plugin-detail-master-toggle",
                        "plugin-detail-master-toggle".to_string(),
                        format!("Enable plugin {}", item.name),
                        item.enabled,
                        true,
                        theme,
                    )
                    .on_click({
                        let id = item.id.clone();
                        let next = !item.enabled;
                        cx.listener(move |this, _e, _w, cx| {
                            this.run_plugin_action(
                                PluginActionRequest::SetEnabled(id.clone(), next),
                                cx,
                            );
                        })
                    }),
                ),
        )
        .child(
            v_flex()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .text_lg()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_primary)
                        .child(format!("Plugin: {}", item.name)),
                )
                .child(status_line(
                    if item.enabled {
                        "Plugin status: Enabled".to_string()
                    } else {
                        "Plugin status: Disabled (components inactive until enabled)".to_string()
                    },
                    item.enabled,
                    theme,
                ))
                .child(caption(
                    format!(
                        "Origin: {} | Version: {} | Folder: {}",
                        item.origin, item.version, item.plugin_dir
                    ),
                    theme,
                )),
        );

    let mut skills_card = section_card("Skills", theme);
    if item.skill_items.is_empty() {
        skills_card = skills_card.child(caption("This plugin declares no skills.", theme));
    }
    for (idx, s) in item.skill_items.iter().enumerate() {
        skills_card = skills_card.child(
            h_flex()
                .w_full()
                .justify_between()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w(px(0.0))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .child(s.name.clone()),
                        )
                        .child(caption(s.description.clone(), theme)),
                )
                .child(status_line(
                    if s.enabled {
                        "Enabled".to_string()
                    } else {
                        "Disabled".to_string()
                    },
                    s.enabled,
                    theme,
                ))
                .child(
                    super::switch_controls::ios_switch(
                        format!("plugin-detail-skill-toggle-{idx}"),
                        format!("plugin-detail-skill-toggle-{idx}"),
                        format!("Toggle skill {}", s.name),
                        s.enabled,
                        true,
                        theme,
                    )
                    .on_click({
                        let skill_name = s.name.clone();
                        let next = !s.enabled;
                        cx.listener(move |this, _e, _w, cx| {
                            this.detail_toggle_skill(skill_name.clone(), next, cx);
                        })
                    }),
                ),
        );
    }
    root = root.child(skills_card);

    let mut hooks_card = section_card("Hooks", theme)
        .child(caption(
            "Declarative rules (sandboxed, active when plugin is enabled):",
            theme,
        ))
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(
                    plugin_button(
                        "plugin-detail-disable-all-hooks",
                        "Disable all hooks",
                        theme,
                    )
                    .on_click({
                        let pid = item.id.clone();
                        cx.listener(move |this, _e, _w, cx| {
                            this.run_plugin_action(
                                PluginActionRequest::SetAllPluginHooks(pid.clone(), false),
                                cx,
                            );
                        })
                    }),
                )
                .child(
                    plugin_button("plugin-detail-enable-all-hooks", "Enable all hooks", theme)
                        .on_click({
                            let pid = item.id.clone();
                            cx.listener(move |this, _e, _w, cx| {
                                this.run_plugin_action(
                                    PluginActionRequest::SetAllPluginHooks(pid.clone(), true),
                                    cx,
                                );
                            })
                        }),
                ),
        );
    if item.hook_rule_items.is_empty() {
        hooks_card = hooks_card.child(caption("No declarative hook rules.", theme));
    }
    for (idx, h) in item.hook_rule_items.iter().enumerate() {
        hooks_card = hooks_card.child(
            h_flex()
                .w_full()
                .justify_between()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w(px(0.0))
                        .child(
                            div()
                                .text_sm()
                                .text_color(t.text_primary)
                                .child(h.label.clone()),
                        )
                        .child(caption(h.detail.clone(), theme)),
                )
                .child(status_line(
                    if h.enabled {
                        "Enabled".to_string()
                    } else {
                        "Disabled".to_string()
                    },
                    h.enabled,
                    theme,
                ))
                .child(
                    super::switch_controls::ios_switch(
                        format!("plugin-detail-hook-toggle-{idx}"),
                        format!("plugin-detail-hook-toggle-{idx}"),
                        format!("Toggle hook {}", h.label),
                        h.enabled,
                        true,
                        theme,
                    )
                    .on_click({
                        let pid = item.id.clone();
                        let key = h.key.clone();
                        let next = !h.enabled;
                        cx.listener(move |this, _e, _w, cx| {
                            this.run_plugin_action(
                                PluginActionRequest::ToggleHookItem(pid.clone(), key.clone(), next),
                                cx,
                            );
                        })
                    }),
                ),
        );
    }
    hooks_card = hooks_card.child(caption(
        "External command hooks (run scripts only when trusted):",
        theme,
    ));
    if item.command_hook_items.is_empty() {
        hooks_card = hooks_card.child(caption("No external command hooks declared.", theme));
    }
    for (idx, h) in item.command_hook_items.iter().enumerate() {
        let status_text = if !h.enabled {
            "Disabled".to_string()
        } else if !item.trust_command_hooks {
            "Enabled setting, but scripts skipped: trust Off".to_string()
        } else {
            "Enabled and trusted".to_string()
        };
        hooks_card = hooks_card.child(
            h_flex()
                .w_full()
                .justify_between()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w(px(0.0))
                        .child(
                            div()
                                .text_sm()
                                .text_color(t.text_primary)
                                .child(h.label.clone()),
                        )
                        .child(caption(h.detail.clone(), theme)),
                )
                .child(status_line(
                    status_text,
                    h.enabled && item.trust_command_hooks,
                    theme,
                ))
                .child(
                    super::switch_controls::ios_switch(
                        format!("plugin-detail-cmd-toggle-{idx}"),
                        format!("plugin-detail-cmd-toggle-{idx}"),
                        format!("Toggle command hook {}", h.label),
                        h.enabled,
                        true,
                        theme,
                    )
                    .on_click({
                        let pid = item.id.clone();
                        let key = h.key.clone();
                        let next = !h.enabled;
                        cx.listener(move |this, _e, _w, cx| {
                            this.run_plugin_action(
                                PluginActionRequest::ToggleCommandItem(
                                    pid.clone(),
                                    key.clone(),
                                    next,
                                ),
                                cx,
                            );
                        })
                    }),
                ),
        );
    }
    root = root.child(hooks_card);

    let mut mcp_card = section_card("MCP servers", theme);
    if item.mcp_items.is_empty() {
        mcp_card = mcp_card.child(caption("This plugin declares no MCP servers.", theme));
    }
    for (idx, m) in item.mcp_items.iter().enumerate() {
        mcp_card = mcp_card.child(
            h_flex()
                .w_full()
                .justify_between()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    div()
                        .text_sm()
                        .text_color(t.text_primary)
                        .child(m.name.clone()),
                )
                .child(status_line(
                    if m.enabled {
                        "Enabled setting".to_string()
                    } else {
                        "Disabled".to_string()
                    },
                    m.enabled,
                    theme,
                ))
                .child(
                    super::switch_controls::ios_switch(
                        format!("plugin-detail-mcp-toggle-{idx}"),
                        format!("plugin-detail-mcp-toggle-{idx}"),
                        format!("Toggle MCP server {}", m.name),
                        m.enabled,
                        true,
                        theme,
                    )
                    .on_click({
                        let pid = item.id.clone();
                        let key = m.key.clone();
                        let next = !m.enabled;
                        cx.listener(move |this, _e, _w, cx| {
                            this.run_plugin_action(
                                PluginActionRequest::ToggleMcpItem(pid.clone(), key.clone(), next),
                                cx,
                            );
                        })
                    }),
                ),
        );
    }
    root = root.child(mcp_card);
    root
}
