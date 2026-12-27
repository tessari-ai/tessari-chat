//! MCP add/edit form fields, input entities and nonblocking input sync.

use gpui::{
    div, px, AppContext, Context, Entity, FontWeight, InteractiveElement, IntoElement,
    ParentElement, Role, SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::{InputEvent, InputState, Textarea, TextareaState};
use gpui_component::Disableable;
use gpui_component::{h_flex, v_flex};
use tessari_chat_types::{McpAuthMode, McpTransport};

use crate::app::Message;
use crate::mcp_state::{McpFormField, McpPageMsg};
use crate::theme::Theme;

use super::server_view::input_box;
use super::RootView;

pub(crate) struct McpFormInputs {
    pub name: Entity<InputState>,
    pub command: Entity<InputState>,
    pub args: Entity<TextareaState>,
    pub env: Entity<TextareaState>,
    pub url: Entity<InputState>,
    pub headers: Entity<TextareaState>,
    pub client_id: Entity<InputState>,
    pub client_secret: Entity<InputState>,
    pub scope: Entity<InputState>,
    pub callback_port: Entity<InputState>,
    pub timeout_ms: Entity<InputState>,
    pub import_json: Entity<TextareaState>,
}

fn sub_input(
    field: McpFormField,
    placeholder: &str,
    window: &mut Window,
    cx: &mut Context<RootView>,
) -> Entity<InputState> {
    let entity = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder.to_string()));
    cx.subscribe(&entity, move |this, e, event: &InputEvent, cx| {
        if matches!(event, InputEvent::Change) {
            let text = e.read(cx).value().to_string();
            this.dispatch(
                Message::McpPage(McpPageMsg::FormFieldEdited(field, text)),
                cx,
            );
        }
    })
    .detach();
    entity
}

fn sub_textarea(
    field: McpFormField,
    placeholder: &str,
    window: &mut Window,
    cx: &mut Context<RootView>,
) -> Entity<TextareaState> {
    let entity = cx.new(|cx| TextareaState::new(window, cx).placeholder(placeholder.to_string()));
    cx.subscribe(&entity, move |this, e, event: &InputEvent, cx| {
        if matches!(event, InputEvent::Change) {
            let text = e.read(cx).value().to_string();
            this.dispatch(
                Message::McpPage(McpPageMsg::FormFieldEdited(field, text)),
                cx,
            );
        }
    })
    .detach();
    entity
}

impl McpFormInputs {
    pub fn new(window: &mut Window, cx: &mut Context<RootView>) -> Self {
        Self {
            name: sub_input(McpFormField::Name, "my-mcp-server", window, cx),
            command: sub_input(McpFormField::Command, "npx", window, cx),
            args: sub_textarea(
                McpFormField::Args,
                "-y\n@modelcontextprotocol/server-filesystem",
                window,
                cx,
            ),
            env: sub_textarea(McpFormField::Env, "API_KEY=", window, cx),
            url: sub_input(McpFormField::Url, "https://example.com/mcp", window, cx),
            headers: sub_textarea(
                McpFormField::Headers,
                "Authorization: Bearer ...",
                window,
                cx,
            ),
            client_id: sub_input(McpFormField::ClientId, "optional-client-id", window, cx),
            client_secret: sub_input(McpFormField::ClientSecret, "**** (unchanged)", window, cx),
            scope: sub_input(McpFormField::Scope, "tools.read", window, cx),
            callback_port: sub_input(McpFormField::CallbackPort, "ephemeral", window, cx),
            timeout_ms: sub_input(McpFormField::TimeoutMs, "60000", window, cx),
            import_json: sub_textarea(
                McpFormField::ImportJson,
                "{\"mcpServers\":{\"my-server\":{\"command\":\"npx\"}}}",
                window,
                cx,
            ),
        }
    }
}

fn sync_input(
    entity: &Entity<InputState>,
    want: &str,
    window: &mut Window,
    cx: &mut Context<RootView>,
) {
    if entity.read(cx).value().as_ref() != want {
        entity.update(cx, |i, cx| i.set_value(want.to_string(), window, cx));
    }
}

fn sync_textarea(
    entity: &Entity<TextareaState>,
    want: &str,
    window: &mut Window,
    cx: &mut Context<RootView>,
) {
    if entity.read(cx).value().as_ref() != want {
        entity.update(cx, |i, cx| i.set_value(want.to_string(), window, cx));
    }
}

pub(super) fn sync_mcp_inputs(
    this: &mut RootView,
    window: &mut Window,
    cx: &mut Context<RootView>,
) {
    let f = this.state.mcp.form.clone();
    let import_text = this.state.mcp.import_text.clone();
    let mi = &this.mcp_inputs;
    sync_input(&mi.name, &f.name, window, cx);
    sync_input(&mi.command, &f.command, window, cx);
    sync_textarea(&mi.args, &f.args_text, window, cx);
    sync_textarea(&mi.env, &f.env_text, window, cx);
    sync_input(&mi.url, &f.url, window, cx);
    sync_textarea(&mi.headers, &f.headers_text, window, cx);
    sync_input(&mi.client_id, &f.client_id, window, cx);
    sync_input(&mi.client_secret, &f.client_secret, window, cx);
    sync_input(&mi.scope, &f.scope, window, cx);
    sync_input(&mi.callback_port, &f.callback_port, window, cx);
    sync_input(&mi.timeout_ms, &f.timeout_ms, window, cx);
    sync_textarea(&mi.import_json, &import_text, window, cx);
    super::settings_mcp_kv::sync_kv_rows(this, window, cx);
}

fn field_label(label: &str, theme: &Theme) -> gpui::Div {
    div()
        .text_sm()
        .font_weight(FontWeight::NORMAL)
        .text_color(theme.colors.text_primary)
        .child(label.to_string())
}

fn help_text(text: &str, theme: &Theme) -> gpui::Div {
    div()
        .w_full()
        .min_w(px(0.0))
        .text_xs()
        .text_color(theme.colors.text_secondary)
        .child(text.to_string())
}

fn text_field(entity: &Entity<InputState>, label: &str, theme: &Theme) -> gpui::Div {
    v_flex()
        .w_full()
        .gap(px(theme.space_1))
        .child(field_label(label, theme))
        .child(input_box(entity, theme))
}

fn area_field(entity: &Entity<TextareaState>, label: &str, h: f32, theme: &Theme) -> gpui::Div {
    v_flex()
        .w_full()
        .gap(px(theme.space_1))
        .child(field_label(label, theme))
        .child(
            div()
                .w_full()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(theme.colors.border)
                .bg(theme.colors.surface_base)
                .p_2()
                .child(
                    Textarea::new(entity)
                        .appearance(false)
                        .text_color(theme.colors.text_primary)
                        .h(px(h)),
                ),
        )
}

fn choice_row<T: Copy + PartialEq>(
    items: &[(T, &str)],
    current: T,
    prefix: &str,
    theme: &Theme,
    on_pick: fn(T) -> McpPageMsg,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    h_flex()
        .gap(px(theme.space_2))
        .items_center()
        .children(items.iter().map(|(value, label)| {
            let selected = *value == current;
            let msg = on_pick(*value);
            div()
                .id(SharedString::from(format!("{prefix}-{label}")))
                .role(Role::Button)
                .aria_label((*label).to_string())
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1()
                .text_xs()
                .bg(if selected { t.accent } else { t.surface_raised })
                .text_color(if selected {
                    t.text_on_accent
                } else {
                    t.text_primary
                })
                .child((*label).to_string())
                .on_click(cx.listener(move |this, _e, _w, cx| {
                    this.dispatch(Message::McpPage(msg.clone()), cx);
                }))
        }))
}

fn transport_msg(t: McpTransport) -> McpPageMsg {
    McpPageMsg::TransportChanged(t)
}

fn auth_msg(a: McpAuthMode) -> McpPageMsg {
    McpPageMsg::AuthModeChanged(a)
}

fn protocol_msg(p: &str) -> McpPageMsg {
    McpPageMsg::ProtocolChanged(p.to_string())
}

pub(super) fn mcp_form_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let f = &this.state.mcp.form;
    let busy = this.state.mcp.busy;
    let editing = f.editing_id.is_some();
    let mut card = v_flex()
        .w_full()
        .min_w(px(0.0))
        .gap(px(theme.space_3))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_4()
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child(if editing {
                    "Edit MCP server"
                } else {
                    "Add MCP server"
                }),
        )
        .child(text_field(&this.mcp_inputs.name, "Name (required)", theme))
        .child(
            v_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(field_label("Transport", theme))
                .child(choice_row(
                    &[(McpTransport::Stdio, "stdio"), (McpTransport::Http, "HTTP")],
                    f.transport,
                    "mcp-transport",
                    theme,
                    transport_msg,
                    cx,
                )),
        );

    if f.transport == McpTransport::Stdio {
        card = card
            .child(text_field(&this.mcp_inputs.command, "Command (required)", theme))
            .child(area_field(&this.mcp_inputs.args, "Arguments (one per line)", 72.0, theme))
            .child(
                v_flex()
                    .w_full()
                    .gap(px(theme.space_1))
                    .child(super::settings_mcp_kv::env_fields_view(this, theme, cx))
                    .child(help_text(
                        "Secret values are masked in lists. On edit, values load empty: leave blank or **** to keep the saved value, or type a new value to replace it.",
                        theme,
                    )),
            );
    } else {
        card = card
            .child(text_field(&this.mcp_inputs.url, "URL (required)", theme))
            .child(
                v_flex()
                    .w_full()
                    .gap(px(theme.space_1))
                    .child(super::settings_mcp_kv::headers_fields_view(this, theme, cx))
                    .child(help_text(
                        "Header secrets load empty on edit; leave blank or **** to keep the saved value.",
                        theme,
                    )),
            );
    }

    card = card
        .child(
            v_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(field_label("Auth mode", theme))
                .child(choice_row(
                    &[(McpAuthMode::None, "None"), (McpAuthMode::OAuth, "OAuth")],
                    f.auth_mode,
                    "mcp-auth",
                    theme,
                    auth_msg,
                    cx,
                )),
        )
        .child(help_text(
            "OAuth uses HTTP transport (PKCE S256 + loopback callback). Static Authorization header can be set in Headers with Auth mode None.",
            theme,
        ));

    if f.auth_mode == McpAuthMode::OAuth {
        card = card
            .child(text_field(
                &this.mcp_inputs.client_id,
                "Client ID (optional)",
                theme,
            ))
            .child(text_field(
                &this.mcp_inputs.client_secret,
                "Client secret (leave empty to keep saved)",
                theme,
            ))
            .child(text_field(
                &this.mcp_inputs.scope,
                "Scope (optional)",
                theme,
            ))
            .child(text_field(
                &this.mcp_inputs.callback_port,
                "Callback port (optional 1-65535)",
                theme,
            ));
    }

    card = card
        .child(
            v_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(field_label("Protocol", theme))
                .child(choice_row(
                    &[
                        ("auto", "auto"),
                        ("legacy", "legacy"),
                        ("2026-07-28", "2026-07-28"),
                    ],
                    f.protocol.as_str(),
                    "mcp-protocol",
                    theme,
                    protocol_msg,
                    cx,
                )),
        )
        .child(text_field(
            &this.mcp_inputs.timeout_ms,
            "Tool timeout ms (optional)",
            theme,
        ))
        .child(
            v_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(field_label("Enabled (auto-connect)", theme))
                .child(
                    crate::views::switch_controls::ios_switch(
                        "mcp-enabled-toggle",
                        "mcp-enabled-toggle".to_string(),
                        "Enabled (auto-connect)",
                        f.enabled,
                        true,
                        theme,
                    )
                    .on_click(cx.listener(|this, _e, _w, cx| {
                        this.dispatch(Message::McpPage(McpPageMsg::EnabledDraftToggled), cx);
                    })),
                ),
        );

    if let Some(err) = &this.state.mcp.form_error {
        card = card.child(
            div()
                .id("mcp-form-error")
                .debug_selector(|| "mcp-form-error".to_string())
                .w_full()
                .min_w(px(0.0))
                .text_xs()
                .text_color(t.error)
                .child(format!("! {err}")),
        );
    }

    card.child(
        h_flex()
            .w_full()
            .gap(px(theme.space_2))
            .items_center()
            .child(
                Button::new("mcp-save-btn")
                    .primary()
                    .label(if busy {
                        "Saving..."
                    } else if editing {
                        "Save changes"
                    } else {
                        "Create server"
                    })
                    .disabled(busy)
                    .on_click(cx.listener(|this, _e, _w, cx| {
                        this.submit_mcp_form(cx);
                    })),
            )
            .child(
                Button::new("mcp-cancel-btn")
                    .ghost()
                    .label("Cancel")
                    .on_click(cx.listener(|this, _e, _w, cx| {
                        this.dispatch(Message::McpPage(McpPageMsg::FormCancelled), cx);
                    })),
            ),
    )
    .into_any_element()
}
