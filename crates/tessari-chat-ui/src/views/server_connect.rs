//! `Connect an app` dialog with Chat Completions / Responses / Anthropic curl snippets.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::server_state::ConnectTab;
use crate::theme::Theme;

use super::server_view::{caption, card, card_title, mono_text, text_button};
use super::RootView;

pub(super) fn connect_modal(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let st = &this.state.server.snapshot.status;
    let settings = &this.state.server.snapshot.settings;
    let port = if st.running { st.port } else { settings.port };
    let bare = settings.bare_url_for_port(port);
    let base = settings.base_url_for_port(port);
    let model = st
        .model_id
        .clone()
        .unwrap_or_else(|| "<model-id>".to_string());
    let key_state = if settings.api_key.is_empty() {
        "none required on loopback"
    } else {
        "configured (use your key)"
    };
    let snippet = this.state.server.active_snippet().to_string();
    let snippet_to_copy = snippet.clone();

    let mut dialog = card(theme, "server-connect-modal")
        .w(px(680.0))
        .role(Role::Dialog)
        .aria_label("Connect Tessari Chat to an app")
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .child(card_title("Connect Tessari Chat to an app", theme))
                .child(crate::views::glass::modal_close_button(
                    "server-connect-close",
                    "server-connect-close",
                    "Close connect dialog",
                    theme,
                    cx,
                    |this, cx| {
                        this.dispatch(crate::app::Message::SetServerConnectModal(false), cx);
                    },
                )),
        );

    let tabs = h_flex()
        .gap(px(theme.space_2))
        .children(ConnectTab::all().into_iter().map(|tab| {
            let selected = this.state.server.connect_tab == tab;
            div()
                .id(SharedString::from(format!(
                    "server-connect-tab-{}",
                    tab.label()
                )))
                .role(Role::Button)
                .aria_label(tab.label())
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1()
                .text_xs()
                .font_weight(if selected {
                    FontWeight::BOLD
                } else {
                    FontWeight::NORMAL
                })
                .bg(if selected { t.accent } else { t.surface_base })
                .text_color(if selected {
                    t.text_on_accent
                } else {
                    t.text_primary
                })
                .child(tab.label())
                .on_click(cx.listener(move |this, _e, _w, cx| {
                    this.dispatch(crate::app::Message::ServerConnectTabChanged(tab), cx);
                }))
        }));
    dialog = dialog.child(tabs);

    let steps = match this.state.server.connect_tab {
        ConnectTab::Anthropic => v_flex()
            .gap(px(theme.space_2))
            .child(caption("1. Choose an Anthropic-compatible provider in your tool.", theme))
            .child(caption(
                format!("2. ANTHROPIC_BASE_URL (bare, no /v1): {bare} \u{00b7} curl uses {base}/messages"),
                theme,
            ))
            .child(caption(format!("3. Model: {model}. API key: {key_state}."), theme)),
        _ => v_flex()
            .gap(px(theme.space_2))
            .child(caption("1. Choose an OpenAI-compatible provider in your tool.", theme))
            .child(caption(format!("2. Base URL: {base}"), theme))
            .child(caption(format!("3. Model: {model}. API key: {key_state}."), theme)),
    };

    dialog = dialog.child(steps).child(
        div()
            .id("server-curl-box")
            .w_full()
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_base)
            .p_3()
            .child(mono_text(snippet, theme)),
    );

    dialog = dialog
        .child(
            h_flex()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    text_button("server-copy-snippet", "Copy snippet", true, theme).on_click(
                        cx.listener(move |_this, _e, _w, cx| {
                            cx.write_to_clipboard(gpui::ClipboardItem::new_string(
                                snippet_to_copy.clone(),
                            ));
                        }),
                    ),
                )
                .child(caption(format!("Model list: {base}/models"), theme)),
        )
        .child(caption(
            "Network access depends on the host listen address and your firewall.",
            theme,
        ))
        .child(caption(
            "From Docker on macOS use host.docker.internal instead of 127.0.0.1.",
            theme,
        ));

    div()
        .id("server-connect-backdrop")
        .absolute()
        .inset_0()
        .bg(gpui::rgba(0x00000088))
        .flex()
        .items_center()
        .justify_center()
        .child(dialog)
        .into_any_element()
}
