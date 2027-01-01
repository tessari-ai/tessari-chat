//! Shared Settings IA helpers and inset-grouped row grammar (`R-009`).

use gpui::{
    div, px, Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, Stateful, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::SettingsScreen;
use crate::theme::Theme;
use crate::views::chat_typography::settings_caption_px;
use crate::views::glass::{hairline_separator, ui_button_style, ButtonSize, ButtonVariant};
use crate::views::RootView;

use super::settings::settings_nav_items;

/// Pure settings navigation groups in user-task information architecture order.
pub(crate) fn settings_nav_groups() -> Vec<(&'static str, Vec<SettingsScreen>)> {
    use SettingsScreen as S;
    vec![
        (
            "Workspace",
            vec![S::Appearance, S::Context, S::Defaults, S::SystemPrompt],
        ),
        (
            "Models & tools",
            vec![S::Models, S::Mcp, S::Lsp, S::Downloads],
        ),
        ("Connections & extensions", vec![S::Ssh, S::Plugins]),
    ]
}

fn settings_search_keywords(screen: SettingsScreen) -> &'static str {
    use SettingsScreen as S;
    match screen {
        S::Context => "context compact compaction token window history threshold",
        S::SystemPrompt => "system prompt instructions assistant persona",
        S::Defaults => "default effort reasoning mode preset permission",
        S::Models => "models folder directory path local",
        S::Mcp => "mcp server tools connector market integration",
        S::Lsp => "lsp diagnostics language server lint code intelligence",
        S::Downloads => "downloads history queue progress manager",
        S::Ssh => "ssh host remote connection port key",
        S::Appearance => "appearance theme glass color palette font accent opacity scale night",
        S::Plugins => "plugins hooks skills extension marketplace",
    }
}

/// Filters settings screens by case-insensitive label or curated topic keywords.
pub(crate) fn filter_settings_nav(query: &str) -> Vec<(SettingsScreen, &'static str)> {
    let q = query.trim().to_lowercase();
    settings_nav_items()
        .into_iter()
        .filter(|(s, label)| {
            q.is_empty()
                || label.to_lowercase().contains(&q)
                || settings_search_keywords(*s).contains(&q)
        })
        .collect()
}

/// Human page title for a settings screen.
pub(crate) fn settings_screen_title(screen: SettingsScreen) -> &'static str {
    settings_nav_items()
        .into_iter()
        .find(|(s, _)| *s == screen)
        .map(|(_, label)| label)
        .unwrap_or("Settings")
}

/// Monochrome `ui_icon` stem for each settings screen (single outline pack per `R-003`).
pub(crate) fn settings_nav_icon_stem(screen: SettingsScreen) -> &'static str {
    use SettingsScreen as S;
    match screen {
        S::Context => "layers",
        S::SystemPrompt => "book",
        S::Defaults => "settings",
        S::Models => "package",
        S::Mcp => "workflow",
        S::Lsp => "notebook",
        S::Downloads => "activity",
        S::Ssh => "terminal",
        S::Appearance => "grid",
        S::Plugins => "table",
    }
}

/// Shared compact settings chip button (`ui_button_style` tokens) with `.id` and `debug_selector`.
pub(crate) fn settings_chip(
    cx: &mut Context<RootView>,
    selector: &str,
    label: &str,
    selected: bool,
    theme: &Theme,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> Stateful<Div> {
    let sel = selector.to_string();
    let sel_id = sel.clone();
    let st = ui_button_style(
        if selected {
            ButtonVariant::Primary
        } else {
            ButtonVariant::Secondary
        },
        ButtonSize::Sm,
        selected,
        theme,
    );
    div()
        .id(SharedString::from(sel_id))
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(label.to_string())
        .cursor_pointer()
        .rounded(px(st.radius))
        .h(px(st.height))
        .min_w(px(52.0))
        .px(px(st.pad_x))
        .flex()
        .items_center()
        .justify_center()
        .whitespace_nowrap()
        .text_size(px(settings_caption_px()))
        .font_weight(if st.bold {
            FontWeight::BOLD
        } else {
            FontWeight::MEDIUM
        })
        .border_1()
        .border_color(st.rim)
        .bg(st.bg)
        .text_color(st.text)
        .hover(|s| s.opacity(0.92))
        .active(|s| s.opacity(0.85))
        .child(label.to_string())
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
}

/// Inset-grouped setting row: label + description on left, control on right (`R-009`).
pub(crate) fn settings_row(
    row_selector: &str,
    label_selector: &str,
    label: &str,
    description: &str,
    control: gpui::AnyElement,
    theme: &Theme,
) -> Div {
    let rs = row_selector.to_string();
    let ls = label_selector.to_string();
    div()
        .debug_selector(move || rs.clone())
        .w_full()
        .min_h(px(60.0))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .py(px(12.0))
        .px(px(4.0))
        .child(
            v_flex()
                .flex_1()
                .min_w_0()
                .gap(px(3.0))
                .child(
                    div()
                        .debug_selector(move || ls.clone())
                        .text_size(px(14.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text_primary)
                        .child(label.to_string()),
                )
                .child(
                    div()
                        .text_size(px(settings_caption_px()))
                        .text_color(theme.colors.text_secondary)
                        .child(description.to_string()),
                ),
        )
        .child(
            div()
                .flex_none()
                .max_w(px(560.0))
                .flex()
                .items_center()
                .justify_end()
                .child(control),
        )
}

/// Stacks inset rows with hairline dividers between them inside one group card.
pub(crate) fn settings_rows_list(rows: Vec<Div>, theme: &Theme) -> Div {
    let mut col = div().w_full().flex().flex_col();
    for (idx, row) in rows.into_iter().enumerate() {
        if idx > 0 {
            col = col.child(hairline_separator(theme, 4.0));
        }
        col = col.child(row);
    }
    col
}

/// Convenience horizontal control cluster for row chips.
pub(crate) fn chip_cluster(children: Vec<Stateful<Div>>, theme: &Theme) -> gpui::AnyElement {
    h_flex()
        .flex_wrap()
        .items_center()
        .justify_end()
        .gap(px(theme.space_2))
        .children(children)
        .into_any_element()
}

/// Typed spec for a unified settings action button (`R-009`).
pub(crate) struct SettingsActionSpec {
    pub id: SharedString,
    pub selector: SharedString,
    pub label: SharedString,
    pub variant: ButtonVariant,
    pub enabled: bool,
}

/// Unified settings action button built on `ui_button_style` tokens (30px Sm height, 13px caption font,
/// visible focus/aria name, hover and press feedback, explicit disabled state).
pub(crate) fn settings_action_button(
    spec: SettingsActionSpec,
    theme: &Theme,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> Stateful<Div> {
    let st = ui_button_style(spec.variant, ButtonSize::Sm, false, theme);
    let sel = spec.selector.to_string();
    let label = spec.label.clone();
    let mut btn = div()
        .id(spec.id.clone())
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(label.clone())
        .flex_none()
        .h(px(st.height))
        .px(px(st.pad_x))
        .rounded(px(st.radius))
        .flex()
        .items_center()
        .justify_center()
        .whitespace_nowrap()
        .text_size(px(settings_caption_px()))
        .font_weight(if st.bold {
            FontWeight::BOLD
        } else {
            FontWeight::MEDIUM
        })
        .border_1()
        .border_color(st.rim)
        .bg(st.bg)
        .text_color(st.text)
        .child(label)
        .opacity(if spec.enabled { 1.0 } else { 0.5 });
    if spec.enabled {
        btn = btn
            .cursor_pointer()
            .hover(|s| s.opacity(0.92))
            .active(|s| s.opacity(0.85))
            .on_click(cx.listener(move |this, _event, _window, cx| {
                cx.stop_propagation();
                action(this, cx);
            }));
    }
    btn
}

/// Shared input frame using `field_style` rim/background/radius so text inputs match Appearance fields.
pub(crate) fn settings_input_frame(
    dom_id: &str,
    selector: &str,
    theme: &Theme,
    child: impl IntoElement,
) -> Stateful<Div> {
    let fs = crate::views::glass::field_style(theme, false);
    let sel = selector.to_string();
    div()
        .id(SharedString::from(dom_id.to_string()))
        .debug_selector(move || sel.clone())
        .w_full()
        .min_w(px(0.0))
        .min_h(px(36.0))
        .flex()
        .items_center()
        .px_2()
        .rounded(px(fs.radius))
        .border_1()
        .border_color(fs.rim)
        .bg(fs.bg)
        .child(child)
}
