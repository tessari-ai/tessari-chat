//! Settings view: a left rail of settings screens with the content on the
//! right. Screens: Context (compaction policy), System prompt, Defaults.
//! Every change updates the AppSettings row and persists it (the KV write is
//! local and cheap).

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::input::Textarea;
use gpui_component::{h_flex, v_flex};

use crate::app::{ComposerEffort, ComposerMode, Message, SettingsScreen};
use crate::app_settings::ContextFillAction;
use crate::theme::Theme;
use crate::views::LoadPreset;

use super::RootView;

/// Settings screens shown in the left rail in display order.
pub(crate) fn settings_nav_items() -> Vec<(SettingsScreen, &'static str)> {
    vec![
        (SettingsScreen::Context, "Context"),
        (SettingsScreen::SystemPrompt, "System prompt"),
        (SettingsScreen::Defaults, "Defaults"),
        (SettingsScreen::Models, "Models"),
        (SettingsScreen::Mcp, "MCP"),
        (SettingsScreen::Lsp, "LSP"),
        (SettingsScreen::Downloads, "Downloads"),
        (SettingsScreen::Ssh, "SSH"),
        (SettingsScreen::Appearance, "Appearance"),
        (SettingsScreen::Plugins, "Plugins"),
    ]
}

/// Top description shown above the opened settings screen's content.
pub(crate) fn settings_screen_description(screen: SettingsScreen) -> &'static str {
    match screen {
        SettingsScreen::Context => {
            "Choose when and how Tessari Chat reacts as a chat approaches its context window limit."
        }
        SettingsScreen::SystemPrompt => {
            "Set the base system prompt sent at the start of every chat."
        }
        SettingsScreen::Defaults => {
            "Pick default reasoning effort, access mode and model load preset for new sessions."
        }
        SettingsScreen::Models => "Choose the folder used to download and store local models.",
        SettingsScreen::Downloads => {
            "Manage active model downloads and review or remove download history stored in the app database."
        }
        SettingsScreen::Mcp => {
            "Add, test, enable and organize MCP servers and marketplace connectors."
        }
        SettingsScreen::Lsp => {
            "Toggle post-edit LSP diagnostics, trusted local folders and install language servers."
        }
        SettingsScreen::Ssh => "Manage remote SSH hosts and connection profiles for remote chats.",
        SettingsScreen::Appearance => {
            "Customize chat appearance, starting with conversation text size."
        }
        SettingsScreen::Plugins => {
            "Install, enable and inspect plugins, their skills, commands, MCP servers and hooks."
        }
    }
}

pub(super) fn settings_panel(
    this: &mut RootView,
    window: &mut gpui::Window,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let screen = this.state.settings_screen;
    let content: gpui::AnyElement = match screen {
        SettingsScreen::Context => context_screen(this, theme, cx).into_any_element(),
        SettingsScreen::SystemPrompt => system_prompt_screen(this, theme).into_any_element(),
        SettingsScreen::Defaults => defaults_screen(this, theme, cx).into_any_element(),
        SettingsScreen::Mcp => super::settings_mcp::mcp_screen(this, theme, cx),
        SettingsScreen::Lsp => super::lsp::lsp_diagnostics_card(this, theme, cx).into_any_element(),
        SettingsScreen::Models => {
            super::settings_models_dir::models_dir_screen(this, window, theme, cx)
                .into_any_element()
        }
        SettingsScreen::Downloads => {
            super::settings_downloads::downloads_screen(this, theme, cx).into_any_element()
        }
        SettingsScreen::Ssh => super::settings_ssh::ssh_screen(this, window, theme, cx),
        SettingsScreen::Appearance => {
            super::settings_appearance::appearance_screen(this, theme, cx).into_any_element()
        }
        SettingsScreen::Plugins => {
            super::settings_plugins::plugins_screen(this, theme, cx).into_any_element()
        }
    };
    h_flex()
        .id("settings-panel")
        .flex_1()
        .min_w_0()
        .min_h_0()
        .h_full()
        .child(
            v_flex()
                .w(px(200.0))
                .flex_none()
                .h_full()
                .border_r_1()
                .border_color(t.border)
                .p_3()
                .gap(px(2.0))
                .child(
                    div()
                        .px_2()
                        .py_2()
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child("Settings"),
                )
                .children(settings_nav_items().into_iter().map(|(target, label)| {
                    let selected = screen == target;
                    div()
                        .id(SharedString::from(format!("settings-nav-{label}")))
                        .debug_selector(move || format!("settings-nav-{label}"))
                        .role(Role::Button)
                        .cursor_pointer()
                        .rounded(px(theme.radius_interactive))
                        .px_2p5()
                        .py_1p5()
                        .bg(if selected {
                            t.surface_hover
                        } else {
                            gpui::transparent_black()
                        })
                        .child(
                            div()
                                .id(SharedString::from(format!("settings-nav-label-id-{label}")))
                                .debug_selector(move || format!("settings-nav-label-{label}"))
                                .text_sm()
                                .font_weight(if selected {
                                    FontWeight::BOLD
                                } else {
                                    FontWeight::NORMAL
                                })
                                .text_color(t.text_primary)
                                .child(label),
                        )
                        .on_click(cx.listener(move |this, _event, _window, cx| {
                            this.dispatch(Message::SetSettingsScreen(target), cx);
                        }))
                })),
        )
        .child(
            div()
                .id("settings-scroll")
                .flex_1()
                .min_w_0()
                .h_full()
                .overflow_y_scroll()
                .track_scroll(&this.settings_scroll)
                .debug_selector(|| "settings-scroll".to_string())
                .p_6()
                .child(
                    v_flex()
                        .w_full()
                        .gap(px(theme.space_4))
                        .child(
                            div()
                                .id("settings-screen-description")
                                .debug_selector(|| "settings-screen-description".to_string())
                                .text_sm()
                                .text_color(t.text_secondary)
                                .child(settings_screen_description(screen)),
                        )
                        .child(content),
                ),
        )
}

pub(super) fn section_card(title: impl Into<SharedString>, theme: &Theme) -> gpui::Div {
    let t = theme.colors;
    let cs = crate::views::glass::glass_card_style(theme, true);
    v_flex()
        .w_full()
        .gap(px(theme.space_3))
        .rounded(px(cs.radius))
        .border_1()
        .border_color(cs.rim)
        .bg(cs.bg)
        .p_4()
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child(title.into().to_string()),
        )
}

pub(super) fn caption(text: impl Into<SharedString>, theme: &Theme) -> impl IntoElement {
    div()
        .text_xs()
        .text_color(theme.colors.text_secondary)
        .child(text.into().to_string())
}

/// Context compaction policy (W-X5 feeds on these values).
fn context_screen(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> impl IntoElement {
    let t = theme.colors;
    let settings = &this.state.app_settings.context;
    let mut card = section_card("Context window", theme)
        .child(
            v_flex()
                .gap(px(2.0))
                .child(caption(
                    "Act when this much context remains (percent)",
                    theme,
                ))
                .child(h_flex().gap(px(theme.space_2)).items_center().children(
                    [10_u8, 20, 30, 50].into_iter().map(|value| {
                        let selected = settings.compact_threshold_pct == value;
                        div()
                            .id(SharedString::from(format!("ctx-threshold-{value}")))
                            .role(Role::Button)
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
                            .child(format!("{value}%"))
                            .on_click(cx.listener(move |this, _event, _window, cx| {
                                let mut updated = this.state.app_settings.clone();
                                updated.context.compact_threshold_pct = value;
                                this.dispatch(Message::AppSettingsChanged(updated), cx);
                            }))
                    }),
                )),
        )
        .child(v_flex().gap(px(2.0)).child(caption("Then", theme)).child(
            h_flex().gap(px(theme.space_2)).items_center().children(
                ContextFillAction::all().into_iter().map(|action| {
                    let selected = settings.action == action;
                    div()
                        .id(SharedString::from(format!("ctx-action-{}", action.label())))
                        .role(Role::Button)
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
                        .child(action.label())
                        .on_click(cx.listener(move |this, _event, _window, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.context.action = action;
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        }))
                }),
            ),
        ));
    if settings.action == ContextFillAction::CompactHistory {
        card = card.child(
            v_flex()
                .gap(px(2.0))
                .child(caption("Always keep the last N messages", theme))
                .child(h_flex().gap(px(theme.space_2)).items_center().children(
                    [10_u16, 20, 50, 100].into_iter().map(|value| {
                        let selected = settings.keep_recent_messages == value;
                        div()
                            .id(SharedString::from(format!("ctx-keep-{value}")))
                            .role(Role::Button)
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
                            .child(value.to_string())
                            .on_click(cx.listener(move |this, _event, _window, cx| {
                                let mut updated = this.state.app_settings.clone();
                                updated.context.keep_recent_messages = value;
                                this.dispatch(Message::AppSettingsChanged(updated), cx);
                            }))
                    }),
                )),
        );
    }
    card.child(
        div()
            .text_xs()
            .text_color(t.text_secondary)
            .child(
                "Percent left = remaining context (20% left acts at 80% full). Compact checks between tool steps and after a reply: compaction summarizes older messages and keeps recent ones; expansion offers a doubled window on the notice; notify-only only shows a notice.",
            ),
    )
}

/// The default system prompt (leads every chat's history, never persisted
/// into the conversation).
fn system_prompt_screen(this: &RootView, theme: &Theme) -> impl IntoElement {
    let t = theme.colors;
    section_card("System prompt", theme)
        .child(caption(
            "Sent as the first system message of every chat (empty = none). Stored in the app settings, not in your conversations.",
            theme,
        ))
        .child(
            Textarea::new(&this.settings_prompt_input)
                .appearance(false)
                .text_color(t.text_primary)
                .h(px(160.0)),
        )
}

/// Default composer and load choices (applied on launch).
fn defaults_screen(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> impl IntoElement {
    let t = theme.colors;
    let defaults = &this.state.app_settings.defaults;
    let defaults_card = section_card("Defaults", theme)
        .child(
            v_flex().gap(px(2.0)).child(caption("Reasoning effort", theme)).child(
                h_flex()
                    .gap(px(theme.space_2))
                    .items_center()
                    .children(
                        [
                            (ComposerEffort::Off, "Off"),
                            (ComposerEffort::Low, "Low"),
                            (ComposerEffort::Medium, "Medium"),
                            (ComposerEffort::High, "High"),
                            (ComposerEffort::XHigh, "X-High"),
                        ]
                        .into_iter()
                        .map(|(effort, label)| {
                            let selected = defaults.effort == effort;
                            div()
                                .id(SharedString::from(format!("default-effort-{label}")))
                                .role(Role::Button)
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
                                .child(label)
                                .on_click(cx.listener(move |this, _event, _window, cx| {
                                    let mut updated = this.state.app_settings.clone();
                                    updated.defaults.effort = effort;
                                    this.dispatch(Message::AppSettingsChanged(updated), cx);
                                }))
                        }),
                    ),
            ),
        )
        .child(
            v_flex().gap(px(2.0)).child(caption("Access mode", theme)).child(
                h_flex()
                    .gap(px(theme.space_2))
                    .items_center()
                    .children(
                        [
                            (ComposerMode::ChatOnly, "Chat only"),
                            (ComposerMode::AskFirst, "Ask first"),
                            (ComposerMode::ReadOnly, "Read only"),
                            (ComposerMode::Auto, "Auto"),
                        ]
                        .into_iter()
                        .map(|(mode, label)| {
                            let selected = defaults.mode == mode;
                            div()
                                .id(SharedString::from(format!("default-mode-{label}")))
                                .role(Role::Button)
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
                                .child(label)
                                .on_click(cx.listener(move |this, _event, _window, cx| {
                                    let mut updated = this.state.app_settings.clone();
                                    updated.defaults.mode = mode;
                                    this.dispatch(Message::AppSettingsChanged(updated), cx);
                                }))
                        }),
                    ),
            ),
        )
        .child(
            v_flex().gap(px(2.0)).child(caption("Load preset", theme)).child(
                h_flex()
                    .gap(px(theme.space_2))
                    .items_center()
                    .children(
                        [
                            (LoadPreset::Balanced, "Balanced"),
                            (LoadPreset::FullPerformance, "Full performance"),
                            (LoadPreset::LeaveRoom, "Leave room"),
                        ]
                        .into_iter()
                        .map(|(preset, label)| {
                            let selected = defaults.preset == preset;
                            div()
                                .id(SharedString::from(format!("default-preset-{label}")))
                                .role(Role::Button)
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
                                .child(label)
                                .on_click(cx.listener(move |this, _event, _window, cx| {
                                    let mut updated = this.state.app_settings.clone();
                                    updated.defaults.preset = preset;
                                    this.dispatch(Message::AppSettingsChanged(updated), cx);
                                }))
                        }),
                    ),
            ),
        )
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(
                    "Defaults apply when the app launches; changing them does not touch the current session's selectors.",
                ),
        );

    defaults_card
}
