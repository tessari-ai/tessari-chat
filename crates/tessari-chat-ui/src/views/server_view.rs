//! Server page shell, Overview tab and `Connect an app` dialog.

use gpui::{
    div, px, Context, Entity, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::input::{Input, InputState};
use gpui_component::{h_flex, v_flex};

use crate::server_state::ServerTab;
use crate::theme::Theme;

use super::RootView;

pub(super) fn card(theme: &Theme, id: &'static str) -> gpui::Stateful<gpui::Div> {
    v_flex()
        .id(id)
        .w_full()
        .gap(px(theme.space_3))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_raised)
        .p_4()
}

pub(super) fn card_title(text: &'static str, theme: &Theme) -> gpui::Div {
    div()
        .text_sm()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme.colors.text_primary)
        .child(text)
}

pub(super) fn caption(text: impl Into<SharedString>, theme: &Theme) -> gpui::Div {
    div()
        .text_xs()
        .text_color(theme.colors.text_secondary)
        .child(text.into())
}

pub(super) fn mono_text(text: impl Into<SharedString>, theme: &Theme) -> gpui::Div {
    div()
        .text_sm()
        .font_family("monospace")
        .text_color(theme.colors.text_primary)
        .child(text.into())
}

pub(super) fn text_button(
    id: &str,
    label: &str,
    primary: bool,
    theme: &Theme,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    div()
        .id(SharedString::from(id.to_string()))
        .role(Role::Button)
        .aria_label(label.to_string())
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_3()
        .py_2()
        .text_sm()
        .font_weight(if primary {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::NORMAL
        })
        .bg(if primary { t.accent } else { t.surface_base })
        .border_1()
        .border_color(if primary { t.accent } else { t.border })
        .text_color(if primary {
            t.text_on_accent
        } else {
            t.text_primary
        })
        .child(label.to_string())
}

pub(super) fn input_box(entity: &Entity<InputState>, theme: &Theme) -> gpui::Div {
    div()
        .w_full()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_base)
        .px_2()
        .py_1()
        .child(
            Input::new(entity)
                .appearance(false)
                .text_color(theme.colors.text_primary),
        )
}

pub(super) fn server_panel(
    this: &mut RootView,
    theme: &Theme,
    window: &mut Window,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    super::server_actions::sync_server_inputs(this, window, cx);

    let t = theme.colors;
    let mut header = v_flex()
        .px_6()
        .pt_6()
        .pb(px(theme.space_4))
        .gap(px(theme.space_3))
        .w_full()
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_lg()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child("Server"),
                )
                .child(
                    text_button("server-connect-app-btn", "Connect an app", false, theme).on_click(
                        cx.listener(|this, _e, _w, cx| {
                            this.dispatch(crate::app::Message::SetServerConnectModal(true), cx);
                        }),
                    ),
                ),
        );

    header = header.child(
        h_flex()
            .debug_selector(|| "server-tab-strip".to_string())
            .gap(px(theme.space_2))
            .children(ServerTab::all().into_iter().map(|tab| {
                let selected = this.state.server.tab == tab;
                super::page_tabs::page_tab_button(
                    &format!("server-tab-{}", tab.label()),
                    tab.label(),
                    selected,
                    theme,
                )
                .on_click(cx.listener(move |this, _e, _w, cx| {
                    this.dispatch(crate::app::Message::SelectServerTab(tab), cx);
                }))
            })),
    );

    if let Some(err) = &this.state.server.error {
        header = header.child(
            h_flex()
                .id("server-error-banner")
                .w_full()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    div()
                        .flex_1()
                        .text_xs()
                        .text_color(t.error)
                        .child(format!("Error: {err}")),
                )
                .child(
                    text_button("server-dismiss-error", "Dismiss", false, theme).on_click(
                        cx.listener(|this, _e, _w, cx| {
                            this.dispatch(crate::app::Message::ServerActionError(None), cx);
                        }),
                    ),
                ),
        );
    } else if let Some(note) = &this.state.server.notice {
        header = header.child(div().text_xs().text_color(t.success).child(note.clone()));
    }

    let content: gpui::AnyElement = match this.state.server.tab {
        ServerTab::Overview => overview_tab(this, theme, cx).into_any_element(),
        ServerTab::Activity => {
            super::server_activity::activity_tab(this, theme, cx).into_any_element()
        }
        ServerTab::Configuration => {
            super::server_config::config_tab(this, theme, cx).into_any_element()
        }
        ServerTab::AgentsTools => {
            super::server_config::agents_tools_tab(this, theme, cx).into_any_element()
        }
    };

    let mut page = v_flex()
        .id("server-root")
        .relative()
        .flex_1()
        .min_w_0()
        .min_h_0()
        .h_full()
        .bg(t.surface_base)
        .child(header)
        .child(content);

    if this.state.server.connect_modal_open {
        page = page.child(super::server_connect::connect_modal(this, theme, cx));
    }
    if let Some(modal) = super::server_tools_view::tool_modals(this, theme, cx) {
        page = page.child(modal);
    }
    page.into_any_element()
}

fn overview_tab(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> impl IntoElement {
    let t = theme.colors;
    let st = &this.state.server.snapshot.status;
    let settings = &this.state.server.snapshot.settings;
    let model_text = st
        .model_id
        .clone()
        .unwrap_or_else(|| "No model loaded".to_string());
    let status_text = if !st.running {
        "\u{25cb} Stopped".to_string()
    } else if st.model_ready {
        "\u{25cf} API listening \u{00b7} Model ready".to_string()
    } else {
        "\u{25cb} API listening \u{00b7} Model not ready".to_string()
    };
    let base_url = if st.running {
        st.base_url.clone()
    } else {
        settings.base_url_for_port(settings.port)
    };

    let status_card = card(theme, "server-status-card")
        .child(card_title("Local model server", theme))
        .child(
            div()
                .text_sm()
                .text_color(if st.model_ready && st.running {
                    t.success
                } else {
                    t.text_primary
                })
                .child(status_text),
        )
        .child(caption(
            format!(
                "Engine: {} \u{00b7} Model: {}",
                this.state.engine_label.as_deref().unwrap_or("local engine"),
                model_text
            ),
            theme,
        ))
        .child(
            h_flex()
                .gap(px(theme.space_3))
                .items_center()
                .child(
                    text_button(
                        "server-toggle-btn",
                        if st.running {
                            "Stop server"
                        } else if this.state.server.busy {
                            "Starting..."
                        } else {
                            "Start server"
                        },
                        !st.running,
                        theme,
                    )
                    .on_click(cx.listener(|this, _e, _w, cx| {
                        super::server_actions::toggle_server_running(this, cx);
                    })),
                )
                .child(caption(
                    if this.state.server.busy {
                        "Working..."
                    } else {
                        "Serves the model currently loaded in Tessari Chat"
                    },
                    theme,
                )),
        );

    let key_status = if settings.api_key.is_empty() {
        "No key on loopback".to_string()
    } else {
        "Key set".to_string()
    };

    let conn_rows = card(theme, "server-connections-card")
        .child(card_title("Connections", theme))
        .child(copy_row(
            "API base URL",
            &base_url,
            "server-copy-base-url",
            theme,
            cx,
        ))
        .child(copy_row(
            "Model ID",
            &model_text,
            "server-copy-model-id",
            theme,
            cx,
        ))
        .child(switch_row(
            "Local network",
            "Share on local network (requires an API key)",
            settings.share_lan || this.state.server.draft_share_lan,
            "server-lan-toggle",
            "server-lan",
            theme,
            cx,
        ))
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .gap(px(theme.space_3))
                .child(
                    v_flex()
                        .gap(px(2.0))
                        .child(div().text_sm().text_color(t.text_primary).child("API key"))
                        .child(caption(key_status, theme)),
                )
                .child(caption("Set or generate a key under Configuration", theme)),
        );

    div()
        .id("server-overview-scroll")
        .debug_selector(|| "server-overview-content".to_string())
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .px_6()
        .pb_6()
        .child(
            v_flex()
                .w_full()
                .gap(px(theme.space_4))
                .child(status_card)
                .child(conn_rows),
        )
}

pub(super) fn switch_row(
    title: &str,
    sub: &str,
    on: bool,
    btn_id: &str,
    kind: &'static str,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    h_flex()
        .w_full()
        .items_center()
        .justify_between()
        .gap(px(theme.space_3))
        .child(
            v_flex()
                .gap(px(2.0))
                .child(
                    div()
                        .text_sm()
                        .text_color(t.text_primary)
                        .child(title.to_string()),
                )
                .child(caption(sub.to_string(), theme)),
        )
        .child(
            crate::views::switch_controls::ios_switch(
                btn_id.to_string(),
                btn_id.to_string(),
                format!("{title}: {}", if on { "On" } else { "Off" }),
                on,
                true,
                theme,
            )
            .on_click(cx.listener(move |this, _e, _w, cx| match kind {
                "lan" | "server-lan" => {
                    this.dispatch(crate::app::Message::ServerLanDraftToggled, cx);
                }
                "autostart" => {
                    this.dispatch(crate::app::Message::ServerAutoStartDraftToggled, cx);
                }
                _ => {}
            })),
        )
}

fn copy_row(
    label: &str,
    value: &str,
    btn_id: &str,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let value_owned = value.to_string();
    h_flex()
        .w_full()
        .items_center()
        .justify_between()
        .gap(px(theme.space_3))
        .child(
            v_flex()
                .min_w_0()
                .gap(px(2.0))
                .child(caption(label.to_string(), theme))
                .child(mono_text(value.to_string(), theme)),
        )
        .child(
            text_button(btn_id, "Copy", false, theme).on_click(cx.listener(
                move |_this, _e, _w, cx| {
                    cx.write_to_clipboard(gpui::ClipboardItem::new_string(value_owned.clone()));
                },
            )),
        )
}
