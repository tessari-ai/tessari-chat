//! Composer slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

/// The effort menu: model header, reasoning-effort items with a check mark,
/// collapsible token-limit section over the context presets.
pub(crate) fn effort_menu(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    const EFFORTS: [(&str, crate::app::ComposerEffort); 5] = [
        ("Off", crate::app::ComposerEffort::Off),
        ("Low", crate::app::ComposerEffort::Low),
        ("Medium", crate::app::ComposerEffort::Medium),
        ("High", crate::app::ComposerEffort::High),
        ("X-High", crate::app::ComposerEffort::XHigh),
    ];
    // Once the engine taught us its supported levels, offer exactly those
    // (plus Off, which never leaves the client).
    let efforts: Vec<(&str, crate::app::ComposerEffort)> =
        EFFORTS
            .into_iter()
            .filter(|(_, effort)| {
                effort.wire_value() == "off"
                    || this.state.supported_efforts.as_ref().is_none_or(|levels| {
                        levels.iter().any(|level| level == effort.wire_value())
                    })
            })
            .collect();
    const CONTEXT_PRESETS: [u32; 8] = [16, 32, 64, 128, 256, 384, 512, 1024];
    let model_label = this
        .state
        .engine_label
        .clone()
        .unwrap_or_else(|| "No model loaded".to_string());
    let mut card = v_flex()
        .id("effort-menu")
        .debug_selector(|| "effort-menu".to_string())
        .absolute()
        .bottom(px(84.0))
        .left(px(12.0))
        .w(px(280.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_1()
        .gap(px(2.0))
        .child(
            h_flex()
                .items_center()
                .gap(px(theme.space_2))
                .px_2p5()
                .py_2()
                .child(
                    div()
                        .text_xl()
                        .flex_none()
                        .text_color(t.text_secondary)
                        .child("\u{25a3}"),
                )
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child(model_label),
                ),
        )
        .child(
            div()
                .px_2p5()
                .py_1()
                .text_xs()
                .text_color(t.text_secondary)
                .child("REASONING EFFORT"),
        )
        .children(efforts.into_iter().map(|(label, effort)| {
            let selected = this.state.effort == effort;
            let check = selected.then(|| {
                div()
                    .flex_none()
                    .text_sm()
                    .text_color(t.text_primary)
                    .child("\u{2713}")
            });
            h_flex()
                .id(gpui::SharedString::from(format!("effort-{label}")))
                .role(gpui::Role::Button)
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1p5()
                .items_center()
                .justify_between()
                .text_sm()
                .bg(if selected {
                    t.surface_hover
                } else {
                    gpui::transparent_black()
                })
                .text_color(t.text_primary)
                .child(label)
                .children(check)
                .on_mouse_down(
                    gpui::MouseButton::Left,
                    cx.listener(move |this, _event, _window, cx| {
                        this.dispatch(Message::SetEffort(effort), cx);
                        cx.stop_propagation();
                    }),
                )
        }))
        .child(
            h_flex()
                .id("token-limit-toggle")
                .role(gpui::Role::Button)
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1p5()
                .items_center()
                .gap(px(theme.space_1))
                .text_xs()
                .text_color(t.text_secondary)
                .child(if this.token_limit_open {
                    "\u{25be}"
                } else {
                    "\u{25b8}"
                })
                .child("TOKEN LIMIT")
                .on_mouse_down(
                    gpui::MouseButton::Left,
                    cx.listener(|this, _event, _window, cx| {
                        this.token_limit_open = !this.token_limit_open;
                        cx.stop_propagation();
                        cx.notify();
                    }),
                ),
        );
    if this.token_limit_open {
        card = card.child(
            h_flex()
                .flex_wrap()
                .gap(px(theme.space_1))
                .px_2p5()
                .pb_2()
                .children(CONTEXT_PRESETS.into_iter().map(|k| {
                    let selected = !this.state.context_custom_mode && this.context_k == k;
                    let label = crate::views::stats::context_label(k);
                    div()
                        .id(gpui::SharedString::from(format!("menu-toklimit-{k}")))
                        .role(gpui::Role::Button)
                        .cursor_pointer()
                        .rounded(px(theme.radius_interactive))
                        .px_2()
                        .py_1()
                        .text_xs()
                        .bg(if selected { t.accent } else { t.surface_hover })
                        .text_color(if selected {
                            t.text_on_accent
                        } else {
                            t.text_secondary
                        })
                        .child(label)
                        .on_mouse_down(
                            gpui::MouseButton::Left,
                            cx.listener(move |this, _event, window, cx| {
                                this.context_k = k;
                                this.state.context_custom_mode = false;
                                this.context_custom
                                    .update(cx, |input, cx| input.set_value("", window, cx));
                                RootView::persist_launch_settings(this, cx);
                                cx.stop_propagation();
                                cx.notify();
                            }),
                        )
                })),
        );
    }
    crate::views::chat_chrome::popup_surface(card, theme)
}

/// The mode menu: titled rows with an icon, a subtitle and a shortcut-style
/// number; Auto reads/edits/runs, Chat only talks, Ask first confirms,
/// Read only never writes.
pub(crate) fn mode_menu(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    const MODES: [(&str, &str, &str, crate::app::ComposerMode); 4] = [
        (
            "\u{270e}",
            "Chat only",
            "Just talk — cannot read your files or run commands",
            crate::app::ComposerMode::ChatOnly,
        ),
        (
            "?",
            "Ask first",
            "Asks your permission before running commands or editing files",
            crate::app::ComposerMode::AskFirst,
        ),
        (
            "\u{2315}",
            "Read only",
            "Reads files and plans steps without changing anything",
            crate::app::ComposerMode::ReadOnly,
        ),
        (
            "\u{3df}",
            "Auto",
            "Reads, edits files, and runs commands automatically",
            crate::app::ComposerMode::Auto,
        ),
    ];
    let card =
        v_flex()
            .id("mode-menu")
            .debug_selector(|| "mode-menu".to_string())
            .absolute()
            .bottom(px(84.0))
            .left(px(12.0))
            .w(px(340.0))
            .rounded(px(theme.radius_card))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_raised)
            .p_1()
            .gap(px(2.0))
            .children(MODES.into_iter().map(|(icon, title, subtitle, mode)| {
                let selected = this.state.mode == mode;
                h_flex()
                    .id(gpui::SharedString::from(format!("mode-{title}")))
                    .role(gpui::Role::Button)
                    .cursor_pointer()
                    .rounded(px(theme.radius_interactive))
                    .px_2p5()
                    .py_2()
                    .items_center()
                    .gap(px(theme.space_2))
                    .bg(if selected {
                        t.surface_hover
                    } else {
                        gpui::transparent_black()
                    })
                    .child(
                        div()
                            .w(px(24.0))
                            .flex_none()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xl()
                            .text_color(if selected { t.accent } else { t.text_secondary })
                            .child(icon),
                    )
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .gap(px(1.0))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(t.text_primary)
                                    .child(title),
                            )
                            .child(div().text_xs().text_color(t.text_secondary).child(subtitle)),
                    )
                    .child(
                        h_flex()
                            .flex_none()
                            .items_center()
                            .gap(px(theme.space_2))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(t.text_secondary)
                                    .child(match mode {
                                        crate::app::ComposerMode::ChatOnly => "1",
                                        crate::app::ComposerMode::AskFirst => "2",
                                        crate::app::ComposerMode::ReadOnly => "3",
                                        crate::app::ComposerMode::Auto => "4",
                                    }),
                            )
                            .children(selected.then(|| {
                                div().text_sm().text_color(t.text_primary).child("\u{2713}")
                            })),
                    )
                    .on_mouse_down(
                        gpui::MouseButton::Left,
                        cx.listener(move |this, _event, _window, cx| {
                            this.dispatch(Message::SetMode(mode), cx);
                            cx.stop_propagation();
                        }),
                    )
            }));
    crate::views::chat_chrome::popup_surface(card, theme)
}

pub(crate) fn composer_placeholder_text(model_loaded: bool) -> &'static str {
    if model_loaded {
        "Message the agent..."
    } else {
        "Load a model to start chatting\u{2026}"
    }
}

pub(crate) fn scroll_to_bottom_button(
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    div()
        .id("scroll-to-bottom-btn")
        .debug_selector(|| "scroll-to-bottom-btn".to_string())
        .role(gpui::Role::Button)
        .aria_label("Scroll to bottom")
        .cursor_pointer()
        .absolute()
        .bottom(px(14.0))
        .right(px(16.0))
        .w(px(34.0))
        .h(px(34.0))
        .rounded(px(17.0))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .flex()
        .items_center()
        .justify_center()
        .text_base()
        .text_color(t.text_primary)
        .child("\u{2193}")
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.jump_to_bottom(cx);
        }))
        .into_any_element()
}
