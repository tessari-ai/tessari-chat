//! Settings -> MCP `Servers` / `Market` tab bar, marketplace catalog cards and input entities.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::{Input, InputContentType};
use gpui_component::Disableable;
use gpui_component::{h_flex, v_flex};
use tessari_chat_types::McpAuthMode;

use crate::app::Message;
use crate::mcp_market::{
    filter_mcp_catalog, McpMarketMsg, McpPageTab, MCP_CATALOG, MCP_MARKET_INTRO_TEXT,
    MCP_MARKET_NO_RESULTS_TEXT, MCP_PATH_ARG_KEY,
};
use crate::mcp_state::McpPageMsg;
use crate::theme::Theme;
use crate::views::chat_typography::settings_caption_px;

use super::server_view::input_box;
use super::RootView;

fn label_text(text: String, theme: &Theme) -> gpui::Div {
    div()
        .w_full()
        .min_w(px(0.0))
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.colors.text_primary)
        .child(text)
}

fn caption(text: String, theme: &Theme) -> gpui::Div {
    div()
        .w_full()
        .min_w(px(0.0))
        .text_size(px(settings_caption_px()))
        .text_color(theme.colors.text_secondary)
        .child(text)
}

fn field_wrap(theme: &Theme, input: impl IntoElement) -> gpui::Div {
    let fs = crate::views::glass::field_style(theme, false);
    div()
        .w_full()
        .min_w(px(0.0))
        .rounded(px(fs.radius))
        .border_1()
        .border_color(fs.rim)
        .bg(fs.bg)
        .px_2()
        .py_1()
        .child(input)
}

pub(super) fn mcp_tab_bar(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> gpui::Div {
    h_flex()
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_2))
        .items_center()
        .child(tab_item("Servers", McpPageTab::Servers, this, theme, cx))
        .child(tab_item("Market", McpPageTab::Market, this, theme, cx))
}

fn tab_item(
    label: &str,
    tab: McpPageTab,
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let selected = this.state.mcp.market.tab == tab;
    super::page_tabs::page_tab_button(&format!("mcp-tab-{label}"), label, selected, theme)
        .debug_selector(move || format!("mcp-tab-{label}"))
        .on_click(cx.listener(move |this, _e, _w, cx| {
            this.dispatch(
                Message::McpPage(McpPageMsg::Market(McpMarketMsg::TabSelected(tab))),
                cx,
            );
        }))
}

fn selector_wrap(id: String, child: impl IntoElement) -> gpui::Stateful<gpui::Div> {
    div()
        .id(SharedString::from(id.clone()))
        .debug_selector(|| id.clone())
        .child(child)
}

fn market_card(
    this: &RootView,
    entry: &crate::mcp_market::McpCatalogEntry,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let busy = this.state.mcp.busy;
    let added_row = this
        .state
        .mcp
        .servers
        .iter()
        .find(|r| r.name == entry.name)
        .cloned();
    let auth_label = match entry.auth_mode {
        McpAuthMode::OAuth => "OAuth",
        _ if !entry.env_secrets.is_empty() => "API key required",
        _ => "None",
    };

    let mut c = v_flex()
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_2))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_raised)
        .p_4()
        .child(label_text(entry.title.to_string(), theme))
        .child(caption(
            format!(
                "{} | publisher: {} | transport: {} | Auth: {auth_label}",
                entry.name,
                entry.publisher,
                entry.transport.as_str()
            ),
            theme,
        ))
        .child(caption(entry.description.to_string(), theme));
    if let Some(note) = entry.requirement_note {
        c = c.child(caption(note.to_string(), theme));
    }
    c = c.child(caption(format!("Source: {}", entry.source_url), theme));

    if let Some(label) = entry.path_arg_label {
        if let Some(entity) = this
            .mcp_market_inputs
            .field_entity(entry.id, MCP_PATH_ARG_KEY)
        {
            let wrap = v_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(label_text(format!("{label} (required)"), theme))
                .child(input_box(&entity, theme));
            c = c.child(
                div()
                    .id(SharedString::from(format!("mcp-market-path-{}", entry.id)))
                    .debug_selector(|| format!("mcp-market-path-{}", entry.id))
                    .child(wrap),
            );
        }
    }

    for s in entry.env_secrets {
        if let Some(entity) = this.mcp_market_inputs.field_entity(entry.id, s.key) {
            let secret_input = Input::new(&entity)
                .appearance(false)
                .text_color(theme.colors.text_primary)
                .content_type(InputContentType::Password)
                .mask_toggle();
            let wrap = v_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(label_text(format!("{} (required)", s.label), theme))
                .child(
                    field_wrap(theme, secret_input).id(SharedString::from(format!(
                        "mcp-market-secret-wrap-{}",
                        s.key
                    ))),
                )
                .child(caption(
                    "Secret is stored locally and never shown in plain text.".to_string(),
                    theme,
                ));
            c = c.child(
                div()
                    .id(SharedString::from(format!(
                        "mcp-market-secret-{}-{}",
                        entry.id, s.key
                    )))
                    .debug_selector(|| format!("mcp-market-secret-{}-{}", entry.id, s.key))
                    .child(wrap),
            );
        }
    }

    if let Some(row) = &added_row {
        if row.status_label == "Needs auth"
            || row.status_line.contains("401")
            || row.status_line.contains("403")
        {
            c = c.child(
                div()
                    .id(SharedString::from(format!("mcp-market-auth-hint-{}", entry.id)))
                    .debug_selector(|| format!("mcp-market-auth-hint-{}", entry.id))
                    .text_xs()
                    .text_color(theme.colors.text_secondary)
                    .child("Authorization needed or rejected (401/403): click Sign in (OAuth) for OAuth servers or Edit on Servers to update API key / header values.".to_string()),
            );
        }
    }

    if let Some(row) = added_row {
        let mut row_btns = h_flex()
            .w_full()
            .min_w(px(0.0))
            .gap(px(theme.space_2))
            .items_center()
            .child(
                div()
                    .id(SharedString::from(format!("mcp-market-added-{}", entry.id)))
                    .debug_selector(|| format!("mcp-market-added-{}", entry.id))
                    .text_xs()
                    .text_color(theme.colors.text_primary)
                    .child(format!("Added ({})", row.status_line)),
            )
            .child(selector_wrap(format!("mcp-market-enable-{}", entry.id), {
                let enable_id = row.id.clone();
                let is_on = row.enabled;
                super::switch_controls::ios_switch(
                    format!("mcp-market-enable-btn-{}", entry.id),
                    format!("mcp-market-enable-btn-{}", entry.id),
                    format!("Enable MCP server {}", entry.name),
                    is_on,
                    !busy,
                    theme,
                )
                .on_click(cx.listener(move |this, _e, _w, cx| {
                    if !busy {
                        if is_on {
                            this.set_mcp_enabled(enable_id.clone(), false, cx);
                        } else {
                            this.connect_mcp(enable_id.clone(), cx);
                        }
                    }
                }))
            }));
        if row.auth_mode == McpAuthMode::OAuth {
            let oid = row.id.clone();
            row_btns = row_btns.child(selector_wrap(
                format!("mcp-market-oauth-{}", entry.id),
                Button::new(SharedString::from(format!(
                    "mcp-market-oauth-btn-{}",
                    entry.id
                )))
                .label("Sign in (OAuth)")
                .disabled(busy)
                .on_click(cx.listener(move |this, _e, _w, cx| {
                    this.sign_in_mcp_oauth(oid.clone(), cx);
                })),
            ));
        }
        c = c.child(row_btns);
    } else {
        let entry_adding = this.state.mcp.market.is_adding(entry.id);
        let eid = entry.id.to_string();
        let label = crate::mcp_market::market_add_button_label(entry_adding);
        c = c.child(selector_wrap(
            format!("mcp-market-add-{}", entry.id),
            Button::new(SharedString::from(format!(
                "mcp-market-add-btn-{}",
                entry.id
            )))
            .label(label)
            .primary()
            .disabled(entry_adding)
            .on_click(cx.listener(move |this, _e, _w, cx| {
                if !entry_adding {
                    this.add_market_entry(&eid.clone(), cx);
                }
            })),
        ));
    }
    c
}

pub(super) fn mcp_market_panel(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let query = this.state.mcp.market.query.clone();
    let visible = filter_mcp_catalog(MCP_CATALOG, &query);
    let mut col = v_flex()
        .id("mcp-market-panel")
        .debug_selector(|| "mcp-market-panel".to_string())
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_4))
        .child(
            v_flex()
                .w_full()
                .min_w(px(0.0))
                .gap(px(theme.space_3))
                .rounded(px(theme.radius_card))
                .border_1()
                .border_color(theme.colors.border)
                .bg(theme.colors.surface_raised)
                .p_4()
                .child(label_text("MCP Market".to_string(), theme))
                .child(caption(MCP_MARKET_INTRO_TEXT.to_string(), theme))
                .child(label_text("Search popular MCP servers".to_string(), theme))
                .child(input_box(&this.mcp_market_inputs.search, theme))
                .child(caption(
                    format!("Showing {} of {}", visible.len(), MCP_CATALOG.len()),
                    theme,
                )),
        );

    if let Some(err) = &this.state.mcp.market.error {
        col = col.child(
            div()
                .id("mcp-market-error")
                .debug_selector(|| "mcp-market-error".to_string())
                .w_full()
                .min_w(px(0.0))
                .text_xs()
                .text_color(theme.colors.error)
                .child(format!("! {err}")),
        );
    }
    if let Some(notice) = &this.state.mcp.market.notice {
        col = col.child(
            div()
                .id("mcp-market-notice")
                .debug_selector(|| "mcp-market-notice".to_string())
                .w_full()
                .min_w(px(0.0))
                .text_xs()
                .text_color(theme.colors.text_primary)
                .child(notice.clone()),
        );
    }

    if visible.is_empty() {
        col = col.child(
            v_flex()
                .w_full()
                .min_w(px(0.0))
                .gap(px(theme.space_3))
                .rounded(px(theme.radius_card))
                .border_1()
                .border_color(theme.colors.border)
                .bg(theme.colors.surface_raised)
                .p_4()
                .child(
                    div()
                        .id("mcp-market-no-results")
                        .debug_selector(|| "mcp-market-no-results".to_string())
                        .w_full()
                        .min_w(px(0.0))
                        .text_sm()
                        .text_color(theme.colors.text_primary)
                        .child(MCP_MARKET_NO_RESULTS_TEXT),
                )
                .child(selector_wrap(
                    "mcp-market-clear-search".to_string(),
                    Button::new("mcp-market-clear-search-btn")
                        .label("Clear search")
                        .on_click(cx.listener(|this, _e, _w, cx| {
                            this.dispatch(
                                Message::McpPage(McpPageMsg::Market(McpMarketMsg::QueryChanged(
                                    String::new(),
                                ))),
                                cx,
                            );
                        })),
                )),
        );
    } else {
        for entry in visible {
            let id = format!("mcp-market-card-{}", entry.id);
            col = col.child(
                div()
                    .id(SharedString::from(id.clone()))
                    .debug_selector(|| id.clone())
                    .w_full()
                    .child(market_card(this, entry, theme, cx)),
            );
        }
    }
    col.into_any_element()
}
