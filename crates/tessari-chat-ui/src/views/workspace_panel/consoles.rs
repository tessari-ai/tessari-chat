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
