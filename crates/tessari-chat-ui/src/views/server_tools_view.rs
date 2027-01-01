//! Agents & tools catalog grid plus Review and Guide modals.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::server_integrations_state::IntegrationToolDto;
use crate::theme::Theme;

use super::server_view::{caption, card, card_title, input_box, mono_text, text_button};
use super::RootView;

pub(super) fn agents_tools_tab(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let tools = this.state.server.filtered_integrations();

    let mut rows_col = v_flex().gap(px(theme.space_3)).w_full();
    if tools.is_empty() {
        let msg = if this.state.server.integrations.is_empty() {
            "Loading integrations catalog..."
        } else {
            "No tools match this search"
        };
        rows_col = rows_col.child(div().id("server-tools-empty").child(caption(msg, theme)));
    } else {
        for chunk in tools.chunks(3) {
            let mut row = h_flex().w_full().items_stretch().gap(px(theme.space_3));
            for tool in chunk {
                row = row.child(tool_card(tool, this, theme, cx));
            }
            let missing = 3usize.saturating_sub(chunk.len());
            for _ in 0..missing {
                row = row.child(div().flex_1());
            }
            rows_col = rows_col.child(row);
        }
    }

    div()
        .id("server-agents-scroll")
        .debug_selector(|| "server-agents-content".to_string())
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .px_6()
        .pb_6()
        .child(
            v_flex()
                .w_full()
                .gap(px(theme.space_3))
                .child(caption(
                    "One-click setup is verified for Claude Code and Codex CLI. Other cards open honest manual setup guides.",
                    theme,
                ))
                .child(
                    v_flex()
                        .w_full()
                        .gap(px(theme.space_1))
                        .child(div().text_xs().text_color(t.text_secondary).child("Find a tool..."))
                        .child(input_box(&this.server_tool_search_input, theme)),
                )
                .child(rows_col),
        )
        .into_any_element()
}

fn tool_card(
    tool: &IntegrationToolDto,
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let id_for_click = tool.id.clone();
    let btn_label = if tool.configurable {
        if tool.connected {
            "Review / Manage ->"
        } else {
            "Configure & review ->"
        }
    } else {
        "Guide"
    };
    let context_text = format!("Min context: {}", tool.min_context);
    let warn = this.state.server.context_warning(tool.min_context);

    card(theme, "server-tool-card")
        .id(SharedString::from(format!("server-tool-{}", tool.id)))
        .flex_1()
        .min_w_0()
        .child(
            h_flex()
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .text_xl()
                        .text_color(t.text_secondary)
                        .child("\u{25a3}"),
                )
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child(tool.name.clone()),
                ),
        )
        .child(caption(tool.tagline.clone(), theme))
        .child(caption(
            format!(
                "{} \u{00b7} {}",
                if tool.detected {
                    "Detected on PATH"
                } else {
                    "Not detected on PATH"
                },
                if tool.configurable {
                    if tool.connected {
                        "Connected"
                    } else {
                        "Not connected"
                    }
                } else {
                    "Manual setup guide"
                }
            ),
            theme,
        ))
        .child(
            div()
                .text_xs()
                .text_color(if warn { t.warning } else { t.text_secondary })
                .child(if warn {
                    format!("{context_text} (current window below this)")
                } else {
                    context_text
                }),
        )
        .child(
            text_button(
                &format!("server-tool-{}-action", tool.id),
                btn_label,
                tool.configurable && !tool.connected,
                theme,
            )
            .aria_label(format!("{btn_label} {}", tool.name))
            .on_click(cx.listener(move |this, _e, _w, cx| {
                this.dispatch(
                    crate::app::Message::ServerToolCardClicked(id_for_click.clone()),
                    cx,
                );
            })),
        )
        .into_any_element()
}

pub(super) fn tool_modals(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    if let Some(id) = &this.state.server.review_tool_id {
        let tool = this
            .state
            .server
            .integrations
            .iter()
            .find(|t| &t.id == id)?;
        return Some(review_modal(this, tool, theme, cx));
    }
    if let Some(id) = &this.state.server.guide_tool_id {
        let tool = this
            .state
            .server
            .integrations
            .iter()
            .find(|t| &t.id == id)?;
        return Some(guide_modal(tool, theme, cx));
    }
    None
}

fn modal_backdrop(child: gpui::Stateful<gpui::Div>) -> gpui::AnyElement {
    div()
        .id("server-tool-modal-backdrop")
        .absolute()
        .inset_0()
        .bg(gpui::rgba(0x00000088))
        .flex()
        .items_center()
        .justify_center()
        .child(child)
        .into_any_element()
}

fn review_modal(
    this: &RootView,
    tool: &IntegrationToolDto,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let st = &this.state.server.snapshot.status;
    let settings = &this.state.server.snapshot.settings;
    let port = if st.running { st.port } else { settings.port };
    let bare = settings.bare_url_for_port(port);
    let base = settings.base_url_for_port(port);
    let endpoint = if tool.endpoint_with_prefix {
        base.clone()
    } else {
        bare.clone()
    };

    let mut card_el = card(theme, "server-review-modal")
        .w(px(680.0))
        .role(Role::Dialog)
        .aria_label(format!("Connect {} review", tool.name))
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .child(card_title("Connect \u{2014} review configuration", theme))
                .child(crate::views::glass::modal_close_button(
                    "server-review-close",
                    "server-review-close",
                    "Close",
                    theme,
                    cx,
                    |this, cx| {
                        this.dispatch(crate::app::Message::ServerCloseToolModals, cx);
                    },
                )),
        )
        .child(caption(
            format!("{} \u{00b7} {} tool", tool.name, tool.kind),
            theme,
        ))
        .child(
            card(theme, "server-review-engine")
                .child(caption("Inference engine", theme))
                .child(div().text_sm().text_color(t.text_primary).child(format!(
                    "{} \u{00b7} {}",
                    this.state.engine_label.as_deref().unwrap_or("local engine"),
                    if st.model_ready {
                        "loaded in tessari-chat"
                    } else {
                        "no model loaded yet"
                    }
                ))),
        )
        .child(
            card(theme, "server-review-model")
                .child(caption("Model", theme))
                .child(
                    div().text_sm().text_color(t.text_primary).child(
                        st.model_id
                            .clone()
                            .unwrap_or_else(|| "No model loaded".to_string()),
                    ),
                )
                .child(caption(
                    this.state
                        .server
                        .snapshot
                        .context_window
                        .map(|cw| format!("Context window: {cw} tokens"))
                        .unwrap_or_else(|| "Context window: unknown".to_string()),
                    theme,
                )),
        );

    let steps = if tool.id == "codex" {
        v_flex()
            .gap(px(theme.space_1))
            .child(card_title("What happens next", theme))
            .child(caption(
                "1. Start the local server first and confirm its port is listening.",
                theme,
            ))
            .child(caption(
                "2. Write a separate profile tessari-chat.config.toml in your Codex home. Your base config.toml is never modified.",
                theme,
            ))
            .child(caption(
                "3. Run: codex --profile tessari-chat (requires Codex 0.134.0+).",
                theme,
            ))
            .child(caption(
                "If an API key is set on Tessari Chat, export TESSARI_CHAT_API_KEY in your terminal before running Codex (Codex reads the variable; key is never written into the file).",
                theme,
            ))
    } else {
        v_flex()
            .gap(px(theme.space_1))
            .child(card_title("What happens next", theme))
            .child(caption(
                "1. Start the local server first and confirm its port is listening.",
                theme,
            ))
            .child(caption(
                "2. Write settings.json env keys (with a sidecar backup written first) under your Claude config directory.",
                theme,
            ))
            .child(caption(
                "3. Disconnect restores only values still equal to ours and removes keys we created.",
                theme,
            ))
            .child(caption(
                "Restart open Claude Code sessions after connecting so they read the new settings.",
                theme,
            ))
    };

    card_el = card_el.child(steps).child(
        v_flex()
            .gap(px(theme.space_1))
            .child(mono_text(format!("Endpoint: {endpoint}"), theme))
            .child(caption(
                format!(
                    "{} \u{00b7} {}",
                    if settings.share_lan {
                        "Local network"
                    } else {
                        "This device only"
                    },
                    if settings.api_key.is_empty() {
                        "No API key on loopback"
                    } else {
                        "API key set"
                    }
                ),
                theme,
            )),
    );

    if this.state.server.context_warning(tool.min_context) {
        card_el = card_el.child(div().text_xs().text_color(t.warning).child(format!(
            "Context warning: current model window is below {} tokens recommended for {}.",
            tool.min_context, tool.name
        )));
    }
    if tool.id == "claude-code" && !st.model_ready {
        card_el = card_el.child(caption(
            "No model loaded \u{00b7} Claude Code allows configuring the endpoint without a model; model keys stay unchanged until a model is loaded.",
            theme,
        ));
    }

    if let Some(err) = &this.state.server.review_error {
        card_el = card_el.child(
            div()
                .id("server-review-error")
                .text_xs()
                .text_color(t.error)
                .child(format!("Cannot configure: {err}")),
        );
    }
    if let Some(conflict) = &this.state.server.review_conflict {
        card_el = card_el.child(
            v_flex()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .id("server-review-conflict")
                        .text_xs()
                        .text_color(t.warning)
                        .child(format!("Config conflict: {conflict}")),
                )
                .child(
                    text_button(
                        "server-review-override-btn",
                        "Override & connect",
                        false,
                        theme,
                    )
                    .on_click(cx.listener(|this, _e, _w, cx| {
                        super::server_actions::connect_reviewed_tool(this, true, cx);
                    })),
                ),
        );
    }

    let mut bottom = h_flex().items_center().gap(px(theme.space_3)).child(
        text_button("server-review-back-btn", "Back", false, theme).on_click(cx.listener(
            |this, _e, _w, cx| {
                this.dispatch(crate::app::Message::ServerCloseToolModals, cx);
            },
        )),
    );
    if tool.connected {
        let tid = tool.id.clone();
        bottom = bottom.child(
            text_button("server-review-disconnect-btn", "Disconnect", false, theme).on_click(
                cx.listener(move |this, _e, _w, cx| {
                    super::server_actions::disconnect_reviewed_tool(this, tid.clone(), cx);
                }),
            ),
        );
    }
    bottom = bottom.child(
        text_button(
            "server-review-configure-btn",
            if this.state.server.busy {
                "Connecting..."
            } else {
                "Configure & start ->"
            },
            true,
            theme,
        )
        .on_click(cx.listener(|this, _e, _w, cx| {
            super::server_actions::connect_reviewed_tool(this, false, cx);
        })),
    );

    modal_backdrop(card_el.child(bottom))
}

fn guide_modal(
    tool: &IntegrationToolDto,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let snippet_copy = tool.guide_snippet.clone();
    let docs_url = tool.docs_url.clone();

    let mut steps_el = v_flex().gap(px(theme.space_1));
    for (i, step) in tool.steps.iter().enumerate() {
        steps_el = steps_el.child(caption(format!("{}. {step}", i + 1), theme));
    }

    let card_el = card(theme, "server-guide-modal")
        .w(px(680.0))
        .role(Role::Dialog)
        .aria_label(format!("{} setup guide", tool.name))
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .child(card_title("Manual setup guide", theme))
                .child(crate::views::glass::modal_close_button(
                    "server-guide-close",
                    "server-guide-close",
                    "Close",
                    theme,
                    cx,
                    |this, cx| {
                        this.dispatch(crate::app::Message::ServerCloseToolModals, cx);
                    },
                )),
        )
        .child(caption(
            format!(
                "{} \u{00b7} configured manually (no automatic file writes)",
                tool.name
            ),
            theme,
        ))
        .child(steps_el)
        .child(
            div()
                .id("server-guide-snippet")
                .w_full()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.border)
                .bg(t.surface_base)
                .p_3()
                .child(mono_text(tool.guide_snippet.clone(), theme)),
        )
        .child(
            h_flex()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    text_button("server-guide-copy-btn", "Copy settings", true, theme).on_click(
                        cx.listener(move |_this, _e, _w, cx| {
                            cx.write_to_clipboard(gpui::ClipboardItem::new_string(
                                snippet_copy.clone(),
                            ));
                        }),
                    ),
                )
                .child(
                    text_button("server-guide-docs-btn", "Open docs", false, theme).on_click(
                        cx.listener(move |_this, _e, _w, _cx| {
                            if docs_url.starts_with("https://") {
                                let _ = std::process::Command::new("open").arg(&docs_url).spawn();
                            }
                        }),
                    ),
                )
                .child(caption(tool.docs_url.clone(), theme)),
        );

    modal_backdrop(card_el)
}
