//! Settings view (`P1-F` ergonomics): icon nav rail with `< Back`, live settings search, grouped
//! inset rows (`label + description` left / control right) and grouped section cards.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::input::{Input, Textarea};
use gpui_component::{h_flex, v_flex};

use crate::app::{ComposerEffort, ComposerMode, Message, NavSection, SettingsScreen};
use crate::app_settings::ContextFillAction;
use crate::theme::Theme;
use crate::views::LoadPreset;

use super::chat_typography::settings_caption_px;
use super::glass::{field_style, ui_icon};
use super::settings_rows::{
    chip_cluster, filter_settings_nav, settings_chip, settings_nav_groups, settings_nav_icon_stem,
    settings_row, settings_rows_list, settings_screen_title,
};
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

fn clear_nav_search(this: &RootView, window: &mut gpui::Window, cx: &mut Context<RootView>) {
    this.settings_nav_search.update(cx, |inp, icx| {
        inp.set_value(String::new(), window, icx);
    });
}

pub(super) fn settings_panel(
    this: &mut RootView,
    window: &mut gpui::Window,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let _ = window;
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

    let query = this.settings_nav_search.read(cx).value().to_string();
    let visible = filter_settings_nav(&query);

    let mut nav_children: Vec<gpui::AnyElement> = Vec::new();
    for (group_title, screens) in settings_nav_groups() {
        let group_items: Vec<(SettingsScreen, &'static str)> = visible
            .iter()
            .copied()
            .filter(|(s, _)| screens.contains(s))
            .collect();
        if group_items.is_empty() {
            continue;
        }
        nav_children.push(
            div()
                .px_2()
                .pt(px(10.0))
                .pb(px(2.0))
                .text_size(px(12.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_secondary)
                .child(group_title.to_string())
                .into_any_element(),
        );
        for (target, label) in group_items {
            let selected = screen == target;
            let nav_sel = format!("settings-nav-{label}");
            let icon_sel = format!("settings-nav-icon-{label}");
            let lbl_sel = format!("settings-nav-label-{label}");
            let stem = settings_nav_icon_stem(target);
            nav_children.push(
                div()
                    .id(SharedString::from(nav_sel.clone()))
                    .debug_selector(move || nav_sel.clone())
                    .role(Role::Button)
                    .aria_label(label)
                    .cursor_pointer()
                    .rounded(px(theme.radius_interactive))
                    .h(px(34.0))
                    .px(px(10.0))
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .bg(if selected {
                        if theme.is_glass() {
                            t.glass_active_pill
                        } else {
                            t.surface_hover
                        }
                    } else {
                        gpui::transparent_black()
                    })
                    .border_1()
                    .border_color(if selected {
                        t.hairline_rim
                    } else {
                        gpui::transparent_black()
                    })
                    .hover(|s| {
                        s.bg(if theme.is_glass() {
                            t.glass_hover_pill
                        } else {
                            t.surface_hover
                        })
                    })
                    .child(
                        div()
                            .w(px(16.0))
                            .h(px(16.0))
                            .flex_none()
                            .debug_selector(move || icon_sel.clone())
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(ui_icon(
                                stem,
                                16.0,
                                if selected { t.accent } else { t.text_secondary },
                            )),
                    )
                    .child(
                        div()
                            .debug_selector(move || lbl_sel.clone())
                            .text_size(px(13.5))
                            .font_weight(if selected {
                                FontWeight::BOLD
                            } else {
                                FontWeight::NORMAL
                            })
                            .text_color(t.text_primary)
                            .child(label),
                    )
                    .on_click(cx.listener(move |this, _event, window, cx| {
                        this.dispatch(Message::SetSettingsScreen(target), cx);
                        if !this.settings_nav_search.read(cx).value().is_empty() {
                            clear_nav_search(this, window, cx);
                        }
                    }))
                    .into_any_element(),
            );
        }
    }
    if visible.is_empty() {
        nav_children.push(
            div()
                .px_2()
                .py_2()
                .text_size(px(settings_caption_px()))
                .text_color(t.text_secondary)
                .child("No matching settings — clear search to see all screens.")
                .into_any_element(),
        );
    }

    let fs = field_style(theme, false);
    h_flex()
        .id("settings-panel")
        .flex_1()
        .min_w_0()
        .min_h_0()
        .h_full()
        .child(
            v_flex()
                .w(px(232.0))
                .flex_none()
                .h_full()
                .border_r_1()
                .border_color(t.border)
                .bg(if theme.is_glass() {
                    t.glass_rail
                } else {
                    t.surface_raised
                })
                .p_3()
                .gap(px(4.0))
                .child(
                    h_flex().w_full().items_center().child(
                        div()
                            .id("settings-back-btn")
                            .debug_selector(|| "settings-back-btn".to_string())
                            .role(Role::Button)
                            .aria_label("Back to chats")
                            .cursor_pointer()
                            .h(px(30.0))
                            .px_2()
                            .rounded(px(theme.radius_interactive))
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .hover(|s| s.bg(t.surface_hover))
                            .text_color(t.text_primary)
                            .child(
                                div()
                                    .text_size(px(18.0))
                                    .text_color(t.text_secondary)
                                    .child("\u{2039}"),
                            )
                            .child(div().text_size(px(13.5)).child("Back"))
                            .on_click(cx.listener(|this, _event, _window, cx| {
                                this.dispatch(Message::Nav(NavSection::Chats), cx);
                            })),
                    ),
                )
                .child(
                    div()
                        .px_2()
                        .pb(px(2.0))
                        .text_lg()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_primary)
                        .child("Settings"),
                )
                .child(
                    div()
                        .id("settings-nav-search")
                        .debug_selector(|| "settings-nav-search".to_string())
                        .w_full()
                        .h(px(36.0))
                        .rounded(px(fs.radius))
                        .border_1()
                        .border_color(fs.rim)
                        .bg(fs.bg)
                        .px(px(10.0))
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, window, cx| {
                            if event.keystroke.key.as_str() == "enter" {
                                let q = this.settings_nav_search.read(cx).value().to_string();
                                if let Some((target, _)) = filter_settings_nav(&q).first().copied()
                                {
                                    cx.stop_propagation();
                                    clear_nav_search(this, window, cx);
                                    this.dispatch(Message::SetSettingsScreen(target), cx);
                                }
                            }
                        }))
                        .child(ui_icon("search", 14.0, t.text_secondary))
                        .child(
                            div().flex_1().min_w_0().child(
                                Input::new(&this.settings_nav_search)
                                    .appearance(false)
                                    .text_color(t.text_primary)
                                    .h(px(28.0))
                                    .w_full()
                                    .px_0()
                                    .text_size(px(13.0)),
                            ),
                        ),
                )
                .child(
                    v_flex()
                        .w_full()
                        .mt(px(4.0))
                        .gap(px(2.0))
                        .children(nav_children),
                ),
        )
        .child(
            div()
                .id("settings-scroll")
                .debug_selector(|| "settings-scroll".to_string())
                .bg(if theme.is_glass() {
                    t.glass_panel
                } else {
                    t.surface_base
                })
                .flex_1()
                .min_w_0()
                .h_full()
                .overflow_y_scroll()
                .track_scroll(&this.settings_scroll)
                .p_5()
                .child(
                    v_flex()
                        .w_full()
                        .max_w(px(900.0))
                        .mx_auto()
                        .flex()
                        .flex_col()
                        .gap(px(theme.space_4))
                        .child(
                            v_flex()
                                .w_full()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .id("settings-screen-title")
                                        .debug_selector(|| "settings-screen-title".to_string())
                                        .text_xl()
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(t.text_primary)
                                        .child(settings_screen_title(screen)),
                                )
                                .child(
                                    div()
                                        .id("settings-screen-description")
                                        .debug_selector(|| {
                                            "settings-screen-description".to_string()
                                        })
                                        .text_size(px(settings_caption_px()))
                                        .text_color(t.text_secondary)
                                        .child(settings_screen_description(screen)),
                                ),
                        )
                        .child(content),
                ),
        )
}

pub(super) fn section_card(title: impl Into<SharedString>, theme: &Theme) -> gpui::Div {
    let cs = crate::views::glass::glass_card_style(theme, true);
    let mut card = v_flex()
        .w_full()
        .gap(px(theme.space_2))
        .rounded(px(cs.radius))
        .border_1()
        .border_color(cs.rim)
        .bg(cs.bg)
        .p(px(16.0));
    if theme.is_glass() {
        card = card.shadow(crate::views::glass::glass_card_shadows(theme));
    }
    card.child(
        div()
            .px(px(4.0))
            .pt(px(2.0))
            .pb(px(2.0))
            .text_size(px(14.5))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(theme.colors.text_primary)
            .child(title.into().to_string()),
    )
}

pub(super) fn caption(text: impl Into<SharedString>, theme: &Theme) -> impl IntoElement {
    div()
        .text_size(px(settings_caption_px()))
        .text_color(theme.colors.text_secondary)
        .child(text.into().to_string())
}

/// Context compaction policy (W-X5 feeds on these values).
fn context_screen(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> gpui::Div {
    let settings = &this.state.app_settings.context;
    let mut rows = vec![
        settings_row(
            "settings-row-ctx-threshold",
            "settings-row-label-ctx-threshold",
            "Context threshold",
            "Act when this much context remains (percent).",
            chip_cluster(
                [10_u8, 20, 30, 50]
                    .into_iter()
                    .map(|value| {
                        settings_chip(
                            cx,
                            &format!("ctx-threshold-{value}"),
                            &format!("{value}%"),
                            settings.compact_threshold_pct == value,
                            theme,
                            move |this, cx| {
                                let mut updated = this.state.app_settings.clone();
                                updated.context.compact_threshold_pct = value;
                                this.dispatch(Message::AppSettingsChanged(updated), cx);
                            },
                        )
                    })
                    .collect(),
                theme,
            ),
            theme,
        ),
        settings_row(
            "settings-row-ctx-action",
            "settings-row-label-ctx-action",
            "Then",
            "Action when remaining context drops below the threshold.",
            chip_cluster(
                ContextFillAction::all()
                    .into_iter()
                    .map(|action| {
                        settings_chip(
                            cx,
                            &format!("ctx-action-{}", action.label()),
                            action.label(),
                            settings.action == action,
                            theme,
                            move |this, cx| {
                                let mut updated = this.state.app_settings.clone();
                                updated.context.action = action;
                                this.dispatch(Message::AppSettingsChanged(updated), cx);
                            },
                        )
                    })
                    .collect(),
                theme,
            ),
            theme,
        ),
    ];
    if settings.action == ContextFillAction::CompactHistory {
        rows.push(settings_row(
            "settings-row-ctx-keep",
            "settings-row-label-ctx-keep",
            "Keep recent messages",
            "Always keep the last N messages verbatim during compaction.",
            chip_cluster(
                [10_u16, 20, 50, 100]
                    .into_iter()
                    .map(|value| {
                        settings_chip(
                            cx,
                            &format!("ctx-keep-{value}"),
                            &value.to_string(),
                            settings.keep_recent_messages == value,
                            theme,
                            move |this, cx| {
                                let mut updated = this.state.app_settings.clone();
                                updated.context.keep_recent_messages = value;
                                this.dispatch(Message::AppSettingsChanged(updated), cx);
                            },
                        )
                    })
                    .collect(),
                theme,
            ),
            theme,
        ));
    }

    section_card("Context window", theme)
        .child(crate::views::workspace_panel::consoles::settings_console_sources_section(this, theme, cx))
        .child(settings_rows_list(rows, theme))
        .child(caption(
            "Percent left = remaining context (20% left acts at 80% full). Compaction summarizes older messages and keeps recent ones; expansion offers a doubled window on the notice; notify-only shows a notice.",
            theme,
        ))
}

/// The default system prompt (leads every chat's history, never persisted into the conversation).
fn system_prompt_screen(this: &RootView, theme: &Theme) -> gpui::Div {
    section_card("System prompt", theme)
        .child(caption(
            "Sent as the first system message of every chat (empty = none). Stored in the app settings, not in your conversations.",
            theme,
        ))
        .child(
            div()
                .mx(px(4.0))
                .mb(px(4.0))
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(theme.colors.hairline_rim)
                .bg(theme.colors.surface_overlay)
                .px(px(10.0))
                .py(px(8.0))
                .child(
                    Textarea::new(&this.settings_prompt_input)
                        .appearance(false)
                        .text_color(theme.colors.text_primary)
                        .text_size(px(super::chat_typography::composer_input_px()))
                        .w_full()
                        .h(px(160.0)),
                ),
        )
}

/// Default composer and load choices (applied on launch).
fn defaults_screen(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> gpui::Div {
    let defaults = &this.state.app_settings.defaults;
    let efforts: [(ComposerEffort, &str); 5] = [
        (ComposerEffort::Off, "Off"),
        (ComposerEffort::Low, "Low"),
        (ComposerEffort::Medium, "Medium"),
        (ComposerEffort::High, "High"),
        (ComposerEffort::XHigh, "X-High"),
    ];
    let row_effort = settings_row(
        "settings-row-default-effort",
        "settings-row-label-default-effort",
        "Reasoning effort",
        "Default thinking effort for newly started sessions.",
        chip_cluster(
            efforts
                .into_iter()
                .map(|(effort, label)| {
                    settings_chip(
                        cx,
                        &format!("default-effort-{label}"),
                        label,
                        defaults.effort == effort,
                        theme,
                        move |this, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.defaults.effort = effort;
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        },
                    )
                })
                .collect(),
            theme,
        ),
        theme,
    );

    let modes: [(ComposerMode, &str); 4] = [
        (ComposerMode::ChatOnly, "Chat only"),
        (ComposerMode::AskFirst, "Ask first"),
        (ComposerMode::ReadOnly, "Read only"),
        (ComposerMode::Auto, "Auto"),
    ];
    let row_mode = settings_row(
        "settings-row-default-mode",
        "settings-row-label-default-mode",
        "Access mode",
        "Default tool permission mode for new sessions.",
        chip_cluster(
            modes
                .into_iter()
                .map(|(mode, label)| {
                    settings_chip(
                        cx,
                        &format!("default-mode-{label}"),
                        label,
                        defaults.mode == mode,
                        theme,
                        move |this, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.defaults.mode = mode;
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        },
                    )
                })
                .collect(),
            theme,
        ),
        theme,
    );

    let presets: [(LoadPreset, &str); 3] = [
        (LoadPreset::Balanced, "Balanced"),
        (LoadPreset::FullPerformance, "Full performance"),
        (LoadPreset::LeaveRoom, "Leave room"),
    ];
    let row_preset = settings_row(
        "settings-row-default-preset",
        "settings-row-label-default-preset",
        "Load preset",
        "Model loading profile applied when a model starts.",
        chip_cluster(
            presets
                .into_iter()
                .map(|(preset, label)| {
                    settings_chip(
                        cx,
                        &format!("default-preset-{label}"),
                        label,
                        defaults.preset == preset,
                        theme,
                        move |this, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.defaults.preset = preset;
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        },
                    )
                })
                .collect(),
            theme,
        ),
        theme,
    );

    section_card("Defaults", theme)
        .child(settings_rows_list(vec![row_effort, row_mode, row_preset], theme))
        .child(caption(
            "Defaults apply when the app launches; changing them does not touch the current session's selectors.",
            theme,
        ))
}
