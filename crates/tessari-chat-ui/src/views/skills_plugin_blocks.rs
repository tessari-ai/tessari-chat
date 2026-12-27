//! Plugin blocks shown on Skills -> `Plugin skills` tab.

use std::collections::BTreeMap;

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, ParentElement, StatefulInteractiveElement,
    Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::SkillItem;
use crate::theme::Theme;
use crate::views::RootView;

/// Groups plugin skills by plugin namespace and renders one block per plugin.
pub(super) fn plugin_blocks_view(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    let mut groups: BTreeMap<String, Vec<SkillItem>> = BTreeMap::new();
    for s in this.state.skills.iter().filter(|s| s.source == "plugin") {
        if let Some((plugin_name, _)) = s.name.split_once(':') {
            groups
                .entry(plugin_name.to_string())
                .or_default()
                .push(s.clone());
        }
    }
    for p in &this.plugin_items {
        groups.entry(p.name.clone()).or_default();
    }

    let mut col = v_flex()
        .w_full()
        .gap(px(theme.space_3))
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Components contributed by active plugins (`<plugin>:<name>`). Disable a plugin in Settings -> Plugins to remove its components."),
        );
    if groups.is_empty() {
        return col.child(
            div()
                .id("plugin-skills-empty")
                .debug_selector(|| "plugin-skills-empty".to_string())
                .text_sm()
                .text_color(t.text_secondary)
                .child("No plugin skills or plugins active right now."),
        );
    }

    for (plugin_name, skills) in groups {
        let slug: String = plugin_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let mut card = v_flex()
            .w_full()
            .gap(px(theme.space_2))
            .p(px(theme.space_3))
            .rounded(px(theme.radius_card))
            .bg(t.surface_raised)
            .border_1()
            .border_color(t.border);
        let mut header = h_flex().w_full().justify_between().items_center().child(
            div()
                .text_sm()
                .font_weight(FontWeight::BOLD)
                .text_color(t.text_primary)
                .child(format!("Plugin: {plugin_name}")),
        );
        let commands: Vec<String> = this
            .plugin_commands
            .iter()
            .filter(|c| c.plugin_name == plugin_name)
            .map(|c| format!("/{}", c.name))
            .collect();
        let mcp_names: Vec<String> = this
            .plugin_items
            .iter()
            .filter(|p| p.name == plugin_name)
            .flat_map(|p| p.mcp_names.iter().cloned())
            .collect();
        if !commands.is_empty() || !mcp_names.is_empty() {
            header = header.child(div().text_xs().text_color(t.text_secondary).child(format!(
                "{} command(s), {} MCP server(s)",
                commands.len(),
                mcp_names.len()
            )));
        }
        card = card.child(header);

        for s in &skills {
            let status = if s.enabled { "Enabled" } else { "Disabled" };
            card = card.child(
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
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(t.text_secondary)
                                    .child(s.description.clone()),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(t.text_primary)
                            .child(format!("Plugin: {plugin_name} | {status}")),
                    )
                    .child(
                        crate::views::switch_controls::ios_switch(
                            format!("plugin-skill-toggle-{}", s.id),
                            format!("plugin-skill-toggle-{}", s.id),
                            format!("Toggle skill {}", s.name),
                            s.enabled,
                            true,
                            theme,
                        )
                        .on_click(cx.listener({
                            let sid = s.id.clone();
                            let next = !s.enabled;
                            move |this, _e, _w, cx| {
                                this.toggle_skill(sid.clone(), next, cx);
                            }
                        })),
                    ),
            );
        }
        col = col.child(
            div()
                .id(format!("plugin-block-{slug}"))
                .debug_selector(move || format!("plugin-block-{slug}"))
                .w_full()
                .child(card),
        );
    }
    col
}
