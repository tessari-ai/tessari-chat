//! Edit queued message modal view (Downloads/Project settings styling).

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::{h_flex, v_flex};

use crate::theme::Theme;
use crate::views::root::RootView;

const CLOSE_GLYPH: &str = "\u{2715}";

pub(crate) fn queue_edit_panel_width(viewport_w: f32) -> f32 {
    480.0_f32.min(viewport_w * 0.92).min(viewport_w).max(0.0)
}

pub(crate) fn queue_edit_modal(
    this: &RootView,
    theme: &Theme,
    window: &Window,
    cx: &mut Context<RootView>,
) -> Option<AnyElement> {
    let (chat_id, item_id) = this.queue_edit_target?;
    let item = this
        .send_queue
        .items(chat_id)
        .into_iter()
        .find(|it| it.id == item_id);
    let is_command = item
        .as_ref()
        .map(|it| it.is_slash_command())
        .unwrap_or(true);
    let t = theme.colors;
    let viewport = window.viewport_size();
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let panel_w = queue_edit_panel_width(vw);
    let label_text = if is_command { "Command" } else { "Message" };
    let hint_text = if is_command {
        "Shown as typed in chat; runs with its full content on dispatch."
    } else {
        "Sent as your message when its turn comes."
    };

    let mut body = v_flex().w_full().gap(px(theme.space_3)).child(
        v_flex()
            .w_full()
            .gap(px(theme.space_1))
            .child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(t.text_primary)
                    .child(label_text),
            )
            .child(
                div()
                    .id("queue-edit-input-wrap")
                    .debug_selector(|| "queue-edit-input".to_string())
                    .w_full()
                    .child(
                        gpui_component::input::Input::new(&this.queue_edit_input)
                            .w_full()
                            .text_sm()
                            .bg(t.surface_base)
                            .text_color(t.text_primary),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(hint_text),
            ),
    );
    if let Some(error) = &this.queue_edit_error {
        body = body.child(
            v_flex()
                .id("queue-edit-error-box")
                .debug_selector(|| "queue-edit-error".to_string())
                .w_full()
                .gap(px(theme.space_1))
                .p(px(theme.space_2))
                .rounded(px(theme.radius_interactive))
                .bg(t.surface_hover)
                .text_xs()
                .text_color(t.text_primary)
                .child(format!("! {error}")),
        );
    }

    let overlay = div()
        .id("queue-edit-backdrop")
        .debug_selector(|| "queue-edit-backdrop".to_string())
        .absolute()
        .left(px(0.0))
        .top(px(0.0))
        .w(px(vw))
        .h(px(vh))
        .flex()
        .items_center()
        .justify_center()
        .bg(t.surface_base.opacity(0.6))
        .on_mouse_down(
            gpui::MouseButton::Left,
            cx.listener(|this, _event, _window, cx| {
                this.close_queue_edit_modal(cx);
            }),
        )
        .child(
            v_flex()
                .id("queue-edit-modal")
                .debug_selector(|| "queue-edit-modal-panel".to_string())
                .role(Role::Dialog)
                .aria_label("Edit queued message")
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
                .on_mouse_down(gpui::MouseButton::Left, |_event, _window, cx| {
                    cx.stop_propagation();
                })
                .on_key_down(
                    cx.listener(|this, event: &gpui::KeyDownEvent, _window, cx| {
                        match event.keystroke.key.as_str() {
                            "escape" => this.close_queue_edit_modal(cx),
                            "enter" => this.save_queue_edit(cx),
                            _ => {}
                        }
                    }),
                )
                .child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .gap(px(theme.space_3))
                        .child(
                            div()
                                .text_base()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(t.text_primary)
                                .child("Edit queued message"),
                        )
                        .child(
                            div()
                                .id(SharedString::from("close-queue-edit-btn"))
                                .debug_selector(|| "queue-edit-close".to_string())
                                .role(Role::Button)
                                .aria_label("Close edit queued message")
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
                                    this.close_queue_edit_modal(cx);
                                })),
                        ),
                )
                .child(body)
                .child(
                    h_flex()
                        .w_full()
                        .justify_end()
                        .gap(px(theme.space_2))
                        .child(
                            div()
                                .id(SharedString::from("queue-edit-cancel-btn"))
                                .debug_selector(|| "queue-edit-cancel".to_string())
                                .role(Role::Button)
                                .aria_label("Cancel editing queued message")
                                .cursor_pointer()
                                .px_3()
                                .py_1p5()
                                .rounded(px(theme.radius_interactive))
                                .bg(t.surface_hover)
                                .text_xs()
                                .text_color(t.text_primary)
                                .child("Cancel")
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.close_queue_edit_modal(cx);
                                })),
                        )
                        .child(
                            div()
                                .id(SharedString::from("queue-edit-save-btn"))
                                .debug_selector(|| "queue-edit-save".to_string())
                                .role(Role::Button)
                                .aria_label("Save queued message changes")
                                .cursor_pointer()
                                .px_3()
                                .py_1p5()
                                .rounded(px(theme.radius_interactive))
                                .bg(t.accent)
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_on_accent)
                                .child("Save changes")
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.save_queue_edit(cx);
                                })),
                        ),
                ),
        );

    Some(gpui::deferred(overlay).into_any_element())
}
