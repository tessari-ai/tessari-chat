//! Console pane and Settings console-source section renderers.

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::theme::Theme;

use super::model::{resolved_console_sources, toggle_source_in_list, ConsoleSource};
use crate::views::RootView;

pub(crate) fn settings_console_sources_section(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let cur = resolved_console_sources(&this.state.app_settings.workspace_console_sources);
    let chips: Vec<AnyElement> = ConsoleSource::all()
        .into_iter()
        .map(|src| {
            let sid = src.id();
            let on = cur.iter().any(|s| s == sid);
            let label_txt = format!("{}: {}", src.label(), if on { "On" } else { "Off" });
            let aria = format!(
                "Console source {} {}",
                src.label(),
                if on { "enabled" } else { "disabled" }
            );
            div()
                .id(SharedString::from(format!("console-source-toggle-{sid}")))
                .debug_selector(move || format!("console-source-toggle-{sid}"))
                .role(Role::Button)
                .aria_label(aria)
                .cursor_pointer()
                .h(px(28.0))
                .px_2()
                .flex()
                .items_center()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.border)
                .bg(if on { t.surface_hover } else { t.surface_base })
                .text_size(px(12.0))
                .text_color(t.text_primary)
                .child(label_txt)
                .on_click(cx.listener(move |this, _ev, _w, cx| {
                    let mut updated = this.state.app_settings.clone();
                    let base = resolved_console_sources(&updated.workspace_console_sources);
                    let next = toggle_source_in_list(&base, sid);
                    updated.workspace_console_sources = Some(next.clone());
                    this.workspace_panel.apply_source_selection(&next);
                    this.dispatch(Message::AppSettingsChanged(updated), cx);
                }))
                .into_any_element()
        })
        .collect();

    v_flex()
        .id("settings-console-sources-section")
        .debug_selector(|| "settings-console-sources-section".to_string())
        .role(Role::Group)
        .aria_label("Console sources for side panel")
        .w_full()
        .py_2()
        .gap_2()
        .child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child("Console sources for right panel"),
        )
        .child(
            h_flex()
                .w_full()
                .flex_wrap()
                .gap(px(theme.space_2))
                .children(chips),
        )
        .into_any_element()
}

pub(crate) fn render_consoles_workspace(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let open_count = this.workspace_panel.open_console_ids().len();
    let menu_open = this.workspace_panel.console_menu_open;

    let toggle_btn = div()
        .id("console-submenu-toggle")
        .debug_selector(|| "console-submenu-toggle".to_string())
        .role(Role::Button)
        .aria_label("Toggle console list submenu")
        .cursor_pointer()
        .h(px(28.0))
        .px_2()
        .flex()
        .items_center()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_hover)
        .text_size(px(12.0))
        .text_color(t.text_primary)
        .child(format!(
            "Consoles ({open_count}) {}",
            if menu_open {
                "[hide list]"
            } else {
                "[show list]"
            }
        ))
        .on_click(cx.listener(|this, _ev, _w, cx| {
            this.workspace_panel.console_menu_open = !this.workspace_panel.console_menu_open;
            cx.notify();
        }));

    let submenu = if menu_open {
        let rows: Vec<AnyElement> = this
            .workspace_panel
            .consoles
            .iter()
            .map(|c| {
                let id = c.id.clone();
                let sel_id = id.clone();
                let sel_id_for_dbg = id.clone();
                let close_id_for_dbg = id.clone();
                let close_id = id.clone();
                let title = c.title.clone();
                let active = this.workspace_panel.active_console_id.as_deref() == Some(id.as_str());
                h_flex()
                    .id(SharedString::from(format!("console-item-{id}")))
                    .debug_selector(move || format!("console-item-{id}"))
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap_1()
                    .child(
                        div()
                            .id(SharedString::from(format!("console-select-{sel_id}")))
                            .debug_selector(move || format!("console-select-{}", sel_id_for_dbg))
                            .role(Role::Button)
                            .aria_label(format!("Switch to console {title}"))
                            .cursor_pointer()
                            .flex_1()
                            .h(px(26.0))
                            .flex()
                            .items_center()
                            .px_1()
                            .text_xs()
                            .text_color(if active { t.accent } else { t.text_primary })
                            .child(if active {
                                format!("> {title}")
                            } else {
                                title.clone()
                            })
                            .on_click(cx.listener(move |this, _ev, _w, cx| {
                                this.workspace_panel.select_console(&sel_id);
                                cx.notify();
                            })),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("console-close-{close_id}")))
                            .debug_selector(move || format!("console-close-{close_id_for_dbg}"))
                            .role(Role::Button)
                            .aria_label(format!("Close console {title}"))
                            .cursor_pointer()
                            .w(px(28.0))
                            .h(px(26.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .text_color(t.text_secondary)
                            .child("x")
                            .on_click(cx.listener(move |this, _ev, _w, cx| {
                                this.workspace_panel.close_console(&close_id);
                                cx.notify();
                            })),
                    )
                    .into_any_element()
            })
            .collect();
        v_flex()
            .id("consoles-submenu")
            .debug_selector(|| "consoles-submenu".to_string())
            .w_full()
            .max_h(px(220.0))
            .p_2()
            .gap_1()
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_overlay)
            .children(rows)
            .into_any_element()
    } else {
        div().into_any_element()
    };

    let active_lines: String = this
        .workspace_panel
        .consoles
        .iter()
        .find(|c| Some(&c.id) == this.workspace_panel.active_console_id.as_ref())
        .map(|c| format!("{}\n{}", c.title, c.lines.join("\n")))
        .unwrap_or_else(|| "No open consoles (enable sources in Settings)".to_string());

    v_flex()
        .id("workspace-consoles-pane")
        .debug_selector(|| "workspace-consoles-pane".to_string())
        .w_full()
        .flex_1()
        .min_h_0()
        .p_2()
        .gap_2()
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .child(toggle_btn)
                .child(
                    div()
                        .id("console-open-count")
                        .debug_selector(|| "console-open-count".to_string())
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child(format!("Open: {open_count}")),
                ),
        )
        .child(submenu)
        .child(
            div()
                .id("console-active-output")
                .debug_selector(|| "console-active-output".to_string())
                .w_full()
                .flex_1()
                .min_h(px(120.0))
                .p_2()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.border)
                .bg(t.surface_base)
                .text_xs()
                .text_color(t.text_primary)
                .child(active_lines),
        )
        .into_any_element()
}
