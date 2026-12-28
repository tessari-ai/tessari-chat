//! Project settings modal: default folder and default `Chat`/`Coding` mode for new chats.

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled, Window,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{h_flex, v_flex};
use tessari_chat_core::chats::ChatMode;
use tessari_chat_types::ProjectId;

use crate::theme::Theme;
use crate::views::page_tabs::page_tab_button;
use crate::views::RootView;

const CLOSE_GLYPH: &str = "\u{2715}";

/// Modal width capped at 480px and 92% of viewport width (like the Downloads modal).
pub(crate) fn project_settings_panel_width(viewport_w: f32) -> f32 {
    480.0_f32.min(viewport_w * 0.92).min(viewport_w).max(0.0)
}

/// Centered opaque modal styled after the Downloads window (`downloads_window`).
pub(crate) fn project_settings_modal(
    this: &RootView,
    project_id: ProjectId,
    theme: &Theme,
    window: &Window,
    cx: &mut Context<RootView>,
) -> Option<AnyElement> {
    let project = this
        .state
        .projects
        .iter()
        .find(|project| project.id() == project_id)?;
    let t = theme.colors;
    let viewport = window.viewport_size();
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let panel_w = project_settings_panel_width(vw);

    let dir_text = project
        .default_working_dir()
        .unwrap_or("Not set (uses default working folder)")
        .to_string();
    let has_default_dir = project.default_working_dir().is_some();
    let mode = project.default_chat_mode();

    let pick_selector = format!("project-default-dir-{project_id}");
    let clear_selector = format!("project-default-dir-clear-{project_id}");
    let mut dir_buttons = h_flex().gap(px(theme.space_2)).child(
        Button::new(format!("project-dir-choose-btn-{project_id}"))
            .outline()
            .label("Choose folder")
            .accessibility_label("Choose project default folder")
            .debug_selector(move || pick_selector.clone())
            .on_click(cx.listener(move |this, _event, window, cx| {
                this.pick_project_default_dir(project_id, window, cx);
            })),
    );
    if has_default_dir {
        dir_buttons = dir_buttons.child(
            Button::new(format!("project-dir-clear-btn-{project_id}"))
                .ghost()
                .label("Clear")
                .accessibility_label("Clear project default folder")
                .debug_selector(move || clear_selector.clone())
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.apply_project_folder_choice(project_id, None, cx);
                })),
        );
    }

    let chat_id = format!("project-settings-mode-chat-{project_id}");
    let coding_id = format!("project-settings-mode-coding-{project_id}");
    let chat_sel = chat_id.clone();
    let coding_sel = coding_id.clone();

    let overlay = div()
        .id("project-settings-backdrop")
        .debug_selector(|| "project-settings-backdrop".to_string())
        .absolute()
        .left(px(0.0))
        .top(px(0.0))
        .w(px(vw))
        .h(px(vh))
        .flex()
        .items_center()
        .justify_center()
        .bg(t.surface_base.opacity(0.6))
        .child(
            v_flex()
                .id("project-settings-modal")
                .debug_selector(|| "project-settings-modal-panel".to_string())
                .role(Role::Dialog)
                .aria_label("Project settings")
                .w(px(panel_w))
                .min_w_0()
                .overflow_hidden()
                .rounded(px(theme.radius_card))
                .border_1()
                .border_color(t.border)
                .bg(crate::views::chat_chrome::surface::popup_panel_bg(theme))
                .shadow_md()
                .p_4()
                .gap(px(theme.space_4))
                .child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .gap(px(theme.space_3))
                        .child(
                            v_flex()
                                .flex_1()
                                .min_w_0()
                                .gap(px(2.0))
                                .child(
                                    div()
                                        .text_base()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(t.text_primary)
                                        .child("Project settings"),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(t.text_secondary)
                                        .child(project.name().to_string()),
                                ),
                        )
                        .child(
                            div()
                                .id("close-project-settings")
                                .debug_selector(|| "project-settings-close".to_string())
                                .role(Role::Button)
                                .aria_label("Close project settings")
                                .cursor_pointer()
                                .flex_none()
                                .w(px(28.0))
                                .h(px(28.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .rounded(px(theme.radius_interactive))
                                .text_sm()
                                .text_color(t.text_secondary)
                                .child(CLOSE_GLYPH)
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.close_project_settings(cx);
                                })),
                        ),
                )
                .child(
                    v_flex()
                        .w_full()
                        .gap(px(theme.space_2))
                        .child(
                            div()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .child("Default folder for new chats"),
                        )
                        .child(
                            div()
                                .id("project-settings-dir-value")
                                .w_full()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_sm()
                                .text_color(t.text_primary)
                                .aria_label(dir_text.clone())
                                .debug_selector(|| "project-settings-dir-value".to_string())
                                .child(dir_text),
                        )
                        .child(dir_buttons),
                )
                .child(
                    v_flex()
                        .w_full()
                        .gap(px(theme.space_2))
                        .child(
                            div()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .child("Default mode for new chats"),
                        )
                        .child(
                            h_flex()
                                .gap(px(theme.space_2))
                                .child(
                                    page_tab_button(
                                        &chat_id,
                                        "Chat",
                                        mode == ChatMode::Chat,
                                        theme,
                                    )
                                    .aria_selected(mode == ChatMode::Chat)
                                    .debug_selector(move || chat_sel.clone())
                                    .on_click(cx.listener(
                                        move |this, _event, _window, cx| {
                                            this.apply_project_default_chat_mode(
                                                project_id,
                                                ChatMode::Chat,
                                                cx,
                                            );
                                        },
                                    )),
                                )
                                .child(
                                    page_tab_button(
                                        &coding_id,
                                        "Coding",
                                        mode == ChatMode::Coding,
                                        theme,
                                    )
                                    .aria_selected(mode == ChatMode::Coding)
                                    .debug_selector(move || coding_sel.clone())
                                    .on_click(cx.listener(
                                        move |this, _event, _window, cx| {
                                            this.apply_project_default_chat_mode(
                                                project_id,
                                                ChatMode::Coding,
                                                cx,
                                            );
                                        },
                                    )),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .child("New chats only; existing chats keep their current mode."),
                        ),
                ),
        );

    Some(gpui::deferred(overlay).into_any_element())
}

#[cfg(test)]
mod unit_tests {
    use super::project_settings_panel_width;

    #[test]
    fn project_settings_width_caps_and_scales_with_viewport() {
        assert_eq!(project_settings_panel_width(1600.0), 480.0);
        assert_eq!(project_settings_panel_width(500.0), 460.0);
        assert_eq!(project_settings_panel_width(0.0), 0.0);
    }
}
