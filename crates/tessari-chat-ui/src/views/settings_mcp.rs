//! Settings -> MCP management screen (list, cards, JSON import, form mount).

use gpui::{
    div, px, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled,
};
use gpui_component::input::Textarea;
use gpui_component::{h_flex, v_flex};
use tessari_chat_types::McpAuthMode;

use crate::app::Message;
use crate::mcp_state::{
    status_marker, McpPageMsg, McpServerRowData, McpTestTarget, MCP_EMPTY_STATE_TEXT,
};
use crate::theme::Theme;

use super::chat_typography::settings_caption_px;
use super::glass::{field_style, ButtonVariant};
use super::settings::section_card;
use super::settings_mcp_form::mcp_form_card;
use super::settings_rows::{settings_action_button, SettingsActionSpec};
use super::RootView;

fn card(theme: &Theme, title: &str) -> gpui::Div {
    section_card(title, theme)
        .min_w(px(0.0))
        .gap(px(theme.space_3))
}

fn caption(text: String, theme: &Theme) -> gpui::Div {
    div()
        .w_full()
        .min_w(px(0.0))
        .text_size(px(settings_caption_px()))
        .text_color(theme.colors.text_secondary)
        .child(text)
}

fn server_card(
    this: &RootView,
    row: &McpServerRowData,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let id = row.id.clone();
    let enabled_for_button = row.enabled;
    let status_text = format!("{} {}", status_marker(&row.status_label), row.status_line);
    let target_text = match row.transport {
        tessari_chat_types::McpTransport::Stdio => {
            format!("stdio: {}", row.command.clone().unwrap_or_default())
        }
        tessari_chat_types::McpTransport::Http => {
            format!("http: {}", row.url.clone().unwrap_or_default())
        }
    };

    let mut c = card(theme, &row.name)
        .child(
            div()
                .id(SharedString::from(format!("mcp-row-{}", row.id)))
                .debug_selector(|| format!("mcp-row-{}", row.id.clone()))
                .w_full()
                .min_w(px(0.0))
                .text_size(px(settings_caption_px()))
                .text_color(theme.colors.text_secondary)
                .child(format!(
                    "id: {} | transport: {}",
                    row.id,
                    row.transport.as_str()
                )),
        )
        .child(
            div()
                .id(SharedString::from(format!("mcp-status-{}", row.id)))
                .debug_selector(|| format!("mcp-status-{}", row.id.clone()))
                .w_full()
                .min_w(px(0.0))
                .text_sm()
                .text_color(theme.colors.text_primary)
                .child(status_text),
        )
        .child(caption(target_text, theme))
        .child(caption(
            format!(
                "env keys: {} | header keys: {} | protocol: {}",
                row.env.len(),
                row.headers.len(),
                row.protocol
            ),
            theme,
        ));

    let auth_kind = if row.auth_mode == McpAuthMode::OAuth {
        "OAuth"
    } else if row.transport == tessari_chat_types::McpTransport::Http {
        if row.headers.is_empty() {
            "None"
        } else {
            "Custom headers"
        }
    } else {
        "Env values masked in list"
    };
    c = c.child(caption(format!("Auth: {auth_kind}"), theme));
    if row.status_label == "Needs auth"
        || row.status_line.contains("401")
        || row.status_line.contains("403")
    {
        c = c.child(
            div()
                .id(SharedString::from(format!("mcp-auth-hint-{}", row.id)))
                .debug_selector(|| format!("mcp-auth-hint-{}", row.id))
                .w_full()
                .min_w(px(0.0))
                .text_size(px(settings_caption_px()))
                .text_color(theme.colors.text_secondary)
                .child("Authorization needed or rejected (401/403): click Sign in (OAuth) below for OAuth servers, or Edit to update API key / header values.".to_string()),
        );
    }

    let mut actions = h_flex()
        .w_full()
        .min_w(px(0.0))
        .flex_wrap()
        .gap(px(theme.space_2))
        .items_center()
        .child(settings_action_button(
            SettingsActionSpec {
                id: format!("mcp-test-{}", row.id).into(),
                selector: format!("mcp-test-{}", row.id).into(),
                label: "Test".into(),
                variant: ButtonVariant::Secondary,
                enabled: !this.state.mcp.busy,
            },
            theme,
            cx,
            {
                let id_t = id.clone();
                move |this, cx| this.test_mcp(McpTestTarget::Id(id_t.clone()), cx)
            },
        ))
        .child(
            crate::views::switch_controls::ios_switch(
                format!("mcp-toggle-{}", row.id),
                format!("mcp-toggle-{}", row.id),
                format!("Toggle MCP server {}", row.name),
                row.enabled,
                !this.state.mcp.busy,
                theme,
            )
            .on_click({
                let mcp_busy = this.state.mcp.busy;
                cx.listener(move |this, _e, _w, cx| {
                    if !mcp_busy {
                        this.set_mcp_enabled(id.clone(), !enabled_for_button, cx);
                    }
                })
            }),
        )
        .child(settings_action_button(
            SettingsActionSpec {
                id: format!("mcp-edit-{}", row.id).into(),
                selector: format!("mcp-edit-{}", row.id).into(),
                label: "Edit".into(),
                variant: ButtonVariant::Secondary,
                enabled: true,
            },
            theme,
            cx,
            {
                let r_edit = row.clone();
                move |this, cx| {
                    this.dispatch(
                        Message::McpPage(McpPageMsg::EditStarted(Box::new(r_edit.clone()))),
                        cx,
                    );
                }
            },
        ))
        .child(settings_action_button(
            SettingsActionSpec {
                id: format!("mcp-delete-{}", row.id).into(),
                selector: format!("mcp-delete-{}", row.id).into(),
                label: "Delete".into(),
                variant: ButtonVariant::Secondary,
                enabled: !this.state.mcp.busy,
            },
            theme,
            cx,
            {
                let id_d = row.id.clone();
                move |this, cx| this.request_mcp_delete(id_d.clone(), cx)
            },
        ));

    if row.auth_mode == McpAuthMode::OAuth {
        actions = actions.child(settings_action_button(
            SettingsActionSpec {
                id: format!("mcp-oauth-{}", row.id).into(),
                selector: format!("mcp-oauth-{}", row.id).into(),
                label: "Sign in (OAuth)".into(),
                variant: ButtonVariant::Secondary,
                enabled: !this.state.mcp.busy,
            },
            theme,
            cx,
            {
                let id_o = row.id.clone();
                move |this, cx| this.sign_in_mcp_oauth(id_o.clone(), cx)
            },
        ));
    }
    c = c.child(actions);

    if this.state.mcp.pending_delete.as_deref() == Some(row.id.as_str()) {
        c = c.child(
            h_flex()
                .id("mcp-delete-confirm")
                .debug_selector(|| "mcp-delete-confirm".to_string())
                .w_full()
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(0.0))
                        .text_size(px(settings_caption_px()))
                        .text_color(theme.colors.text_primary)
                        .child(format!(
                            "Confirm delete? Server '{}' and its saved config will be removed.",
                            row.name
                        )),
                )
                .child(settings_action_button(
                    SettingsActionSpec {
                        id: "mcp-delete-confirm-btn".into(),
                        selector: "mcp-delete-confirm-btn".into(),
                        label: "Confirm".into(),
                        variant: ButtonVariant::Primary,
                        enabled: !this.state.mcp.busy,
                    },
                    theme,
                    cx,
                    |this, cx| this.confirm_mcp_delete(cx),
                ))
                .child(settings_action_button(
                    SettingsActionSpec {
                        id: "mcp-delete-cancel-btn".into(),
                        selector: "mcp-delete-cancel-btn".into(),
                        label: "Cancel".into(),
                        variant: ButtonVariant::Secondary,
                        enabled: true,
                    },
                    theme,
                    cx,
                    |this, cx| this.cancel_mcp_delete(cx),
                )),
        );
    }
    c = c.child(super::settings_mcp_tools_panel::mcp_tools_section(
        this, row, theme, cx,
    ));
    c
}

pub(super) fn mcp_screen(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let body = match this.state.mcp.market.tab {
        crate::mcp_market::McpPageTab::Servers => mcp_servers_panel(this, theme, cx),
        crate::mcp_market::McpPageTab::Market => {
            super::settings_mcp_market::mcp_market_panel(this, theme, cx)
        }
    };
    v_flex()
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_3))
        .child(super::settings_mcp_market::mcp_tab_bar(this, theme, cx))
        .child(body)
        .into_any_element()
}

fn mcp_servers_panel(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let busy = this.state.mcp.busy;
    let mut col = v_flex()
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_4))
        .child(
            card(theme, "MCP servers")
                .child(caption(
                    "Manage stdio and Streamable HTTP MCP servers. Configs live in the local database; secrets are masked and never rendered.".to_string(),
                    theme,
                ))
                .child(
                    h_flex()
                        .w_full()
                        .flex_wrap()
                        .gap(px(theme.space_2))
                        .child(settings_action_button(
                            SettingsActionSpec {
                                id: "mcp-add-server-btn".into(),
                                selector: "mcp-add-server-btn".into(),
                                label: "Add server".into(),
                                variant: ButtonVariant::Primary,
                                enabled: true,
                            },
                            theme,
                            cx,
                            |this, cx| this.dispatch(Message::McpPage(McpPageMsg::AddNew), cx),
                        ))
                        .child(settings_action_button(
                            SettingsActionSpec {
                                id: "mcp-healthcheck-all-btn".into(),
                                selector: "mcp-healthcheck-all-btn".into(),
                                label: (if busy { "Testing..." } else { "Healthcheck all" }).into(),
                                variant: ButtonVariant::Secondary,
                                enabled: !busy,
                            },
                            theme,
                            cx,
                            |this, cx| this.test_mcp(McpTestTarget::All, cx),
                        )),
                ),
        );

    if let Some(err) = &this.state.mcp.error {
        col = col.child(
            div()
                .id("mcp-page-error")
                .w_full()
                .min_w(px(0.0))
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(theme.colors.error)
                .bg(theme.colors.surface_overlay)
                .px_3()
                .py_2()
                .text_size(px(settings_caption_px()))
                .text_color(theme.colors.text_primary)
                .child(format!("! {err}")),
        );
    }

    if !this.state.mcp.loaded_once && this.state.mcp.loading {
        col = col.child(
            card(theme, "Loading").child(caption("Loading MCP servers...".to_string(), theme)),
        );
    } else if this.state.mcp.servers.is_empty() {
        col = col.child(
            card(theme, "No MCP servers").child(
                div()
                    .id("mcp-empty-state")
                    .debug_selector(|| "mcp-empty-state".to_string())
                    .w_full()
                    .min_w(px(0.0))
                    .text_sm()
                    .text_color(theme.colors.text_primary)
                    .child(MCP_EMPTY_STATE_TEXT),
            ),
        );
    } else {
        for row in &this.state.mcp.servers {
            col = col.child(server_card(this, row, theme, cx));
        }
    }

    col = col.child(
        card(theme, "Import JSON")
            .child(caption(
                "Paste mcpServers, VS Code servers or OpenCode mcp JSON. Import is atomic and never deletes servers missing from the paste.".to_string(),
                theme,
            ))
            .child(
                div()
                    .w_full()
                    .rounded(px(theme.radius_interactive))
                    .border_1()
                    .border_color(field_style(theme, false).rim)
                    .bg(field_style(theme, false).bg)
                    .p_2()
                    .child(
                        Textarea::new(&this.mcp_inputs.import_json)
                            .appearance(false)
                            .text_color(theme.colors.text_primary)
                            .h(px(120.0)),
                    ),
            )
            .child(settings_action_button(
                SettingsActionSpec {
                    id: "mcp-import-json-btn".into(),
                    selector: "mcp-import-json-btn".into(),
                    label: (if busy { "Importing..." } else { "Import JSON" }).into(),
                    variant: ButtonVariant::Secondary,
                    enabled: !busy,
                },
                theme,
                cx,
                |this, cx| this.import_mcp_json_text(cx),
            )),
    );

    if let Some(err) = &this.state.mcp.import_error {
        col = col.child(
            div()
                .id("mcp-import-error")
                .debug_selector(|| "mcp-import-error".to_string())
                .w_full()
                .min_w(px(0.0))
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(theme.colors.error)
                .bg(theme.colors.surface_overlay)
                .px_3()
                .py_2()
                .text_size(px(settings_caption_px()))
                .text_color(theme.colors.text_primary)
                .child(format!("! {err}")),
        );
    }

    if this.state.mcp.form_open {
        col = col.child(mcp_form_card(this, theme, cx));
    }
    col.into_any_element()
}
