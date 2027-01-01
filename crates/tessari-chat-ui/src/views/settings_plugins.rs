//! Settings `Plugins` screen: Server-style tabs, management cards and marketplaces.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::plugin_state::PluginsTab;
use crate::theme::Theme;
use crate::views::RootView;

use super::chat_typography::settings_caption_px;
use super::settings::{caption, section_card};
use super::settings_plugins_actions::PluginActionRequest;
use super::settings_plugins_widgets::{plugin_button, plugin_input};

/// Renders the `Plugins` settings screen.
pub(crate) fn plugins_screen(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    if let Some(did) = this.plugin_detail_id.as_deref() {
        if let Some(item) = this.plugin_items.iter().find(|p| p.id == did) {
            return super::settings_plugin_detail::plugin_detail_screen(item, theme, cx);
        }
    }
    let t = theme.colors;
    let mut outer =
        v_flex()
            .w_full()
            .gap(px(theme.space_4))
            .child(
                h_flex()
                    .gap(px(theme.space_2))
                    .children(PluginsTab::all().into_iter().map(|tab| {
                        let slug = tab.slug();
                        let sel = format!("plugins-tab-{slug}");
                        let sel_for_closure = sel.clone();
                        super::page_tabs::page_tab_button(
                            &sel,
                            tab.label(),
                            this.plugins_tab == tab,
                            theme,
                        )
                        .debug_selector(move || sel_for_closure)
                        .on_click(cx.listener(move |this, _e, _w, cx| {
                            this.plugins_tab = tab;
                            this.plugins_error = None;
                            cx.notify();
                        }))
                    })),
            );
    let hooks_enabled = this.plugins_hooks_enabled;
    let status_label = if hooks_enabled {
        "Hooks enabled"
    } else {
        "Hooks disabled - skills and commands stay active"
    };
    outer = outer.child(
        section_card("Plugin hooks", theme).child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .gap(px(theme.space_3))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w(px(0.0))
                        .gap(px(3.0))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::BOLD)
                                .text_color(t.text_primary)
                                .child(status_label),
                        )
                        .child(caption(
                            "Declarative and trusted-command hooks run only for enabled plugins."
                                .to_string(),
                            theme,
                        )),
                )
                .child(
                    super::switch_controls::ios_switch(
                        "plugins-hooks-master-toggle",
                        "plugins-hooks-master-toggle".to_string(),
                        "Global plugin hooks switch",
                        hooks_enabled,
                        true,
                        theme,
                    )
                    .on_click(cx.listener(move |this, _e, _w, cx| {
                        let next = !this.plugins_hooks_enabled;
                        this.run_plugin_action(PluginActionRequest::ToggleAllHooks(next), cx);
                    })),
                ),
        ),
    );
    if let Some(err) = &this.plugins_error {
        outer = outer.child(
            div()
                .id("plugins-error-banner")
                .debug_selector(|| "plugins-error-banner".to_string())
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.error)
                .bg(t.surface_overlay)
                .p_3()
                .text_sm()
                .font_weight(FontWeight::BOLD)
                .text_color(t.text_primary)
                .child(format!("Error: {err}")),
        );
    }
    if let Some(note) = &this.plugins_notice {
        outer = outer.child(
            div()
                .id("plugins-notice")
                .debug_selector(|| "plugins-notice".to_string())
                .text_size(px(settings_caption_px()))
                .text_color(t.text_secondary)
                .child(note.clone()),
        );
    }
    let content: gpui::AnyElement = match this.plugins_tab {
        PluginsTab::Installed => {
            super::settings_plugins_card::installed_tab(this, theme, cx).into_any_element()
        }
        PluginsTab::Marketplaces => marketplaces_tab(this, theme, cx).into_any_element(),
        PluginsTab::AddPlugin => {
            super::settings_plugins_forms::add_plugin_forms(this, theme, cx).into_any_element()
        }
    };
    outer.child(content)
}

fn marketplaces_tab(_this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> gpui::Div {
    let t = theme.colors;
    let mut col = section_card("Marketplaces", theme)
        .child(caption(
            "Add a marketplace from a local folder, marketplace.json file or git URL.",
            theme,
        ))
        .child(plugin_input(
            "plugins-marketplace-input",
            &_this.plugin_marketplace_input,
            theme,
        ))
        .child(
            plugin_button("plugins-add-marketplace-btn", "Add marketplace", theme).on_click(
                cx.listener(|this, _e, _w, cx| {
                    let src = this
                        .plugin_marketplace_input
                        .read(cx)
                        .value()
                        .trim()
                        .to_string();
                    this.run_plugin_action(PluginActionRequest::AddMarketplace(src), cx);
                }),
            ),
        );
    if _this.plugin_marketplaces.is_empty() {
        col = col.child(
            div()
                .id("marketplace-empty-state")
                .debug_selector(|| "marketplace-empty-state".to_string())
                .text_sm()
                .text_color(t.text_secondary)
                .child("No marketplaces added yet."),
        );
    }
    let mut cards = v_flex().w_full().gap(px(theme.space_3));
    for (midx, m) in _this.plugin_marketplaces.iter().enumerate() {
        let mut card = section_card(m.name.clone(), theme)
            .child(caption(format!("Root: {}", m.local_root), theme))
            .child(
                h_flex()
                    .gap(px(theme.space_2))
                    .child(
                        plugin_button(
                            &format!("market-update-{midx}"),
                            "Update marketplace",
                            theme,
                        )
                        .on_click({
                            let name = m.name.clone();
                            cx.listener(move |this, _e, _w, cx| {
                                this.run_plugin_action(
                                    PluginActionRequest::UpdateMarketplace(name.clone()),
                                    cx,
                                );
                            })
                        }),
                    )
                    .child(
                        plugin_button(
                            &format!("market-remove-{midx}"),
                            "Remove marketplace",
                            theme,
                        )
                        .on_click({
                            let name = m.name.clone();
                            cx.listener(move |this, _e, _w, cx| {
                                this.run_plugin_action(
                                    PluginActionRequest::RemoveMarketplace(name.clone()),
                                    cx,
                                );
                            })
                        }),
                    ),
            );
        for (eidx, e) in m.entries.iter().enumerate() {
            let mut row = h_flex()
                .w_full()
                .justify_between()
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    v_flex()
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .child(format!("{} ({})", e.name, e.source_label)),
                        )
                        .child(caption(e.description.clone(), theme)),
                );
            if e.supported {
                row = row.child(
                    plugin_button(&format!("market-install-{midx}-{eidx}"), "Install", theme)
                        .on_click({
                            let mn = m.name.clone();
                            let en = e.name.clone();
                            cx.listener(move |this, _e, _w, cx| {
                                this.run_plugin_action(
                                    PluginActionRequest::InstallMarketplaceEntry(
                                        mn.clone(),
                                        en.clone(),
                                    ),
                                    cx,
                                );
                            })
                        }),
                );
            } else {
                row = row.child(
                    div()
                        .id(SharedString::from(format!(
                            "market-unsupported-{midx}-{eidx}"
                        )))
                        .debug_selector(move || format!("market-unsupported-{midx}-{eidx}"))
                        .text_size(px(settings_caption_px()))
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_secondary)
                        .child(format!(
                            "Unsupported: {}",
                            e.unsupported_reason
                                .clone()
                                .unwrap_or_else(|| "unsupported source".to_string())
                        )),
                );
            }
            card = card.child(row);
        }
        cards = cards.child(
            div()
                .id(SharedString::from(format!("market-card-{midx}")))
                .debug_selector(move || format!("market-card-{midx}"))
                .child(card),
        );
    }
    v_flex()
        .w_full()
        .gap(px(theme.space_4))
        .child(col)
        .children((!_this.plugin_marketplaces.is_empty()).then_some(cards))
        .child(super::settings_plugins_forms::plugin_source_forms(
            _this, theme, cx,
        ))
}
