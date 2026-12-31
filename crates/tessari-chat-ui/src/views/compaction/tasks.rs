//! Persistent Tasks toggle button and floating todo-list popover overlay.

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::theme::Theme;
use crate::views::root::RootView;

/// Always-visible Tasks summary row above the context status bar (survives turn end).
pub(crate) fn tasks_toggle_bar(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<AnyElement> {
    let empty: [crate::TaskItem; 0] = [];
    let tasks: &[crate::TaskItem] = if !this.state.chat_tasks.is_empty() {
        &this.state.chat_tasks
    } else if let Some(reply) = this
        .state
        .streaming
        .as_ref()
        .filter(|r| !r.tasks.is_empty())
    {
        &reply.tasks
    } else {
        &empty
    };
    if tasks.is_empty() {
        return None;
    }
    let done = tasks.iter().filter(|t| t.done).count();
    let total = tasks.len();
    let open = this.state.tasks_popover_open;
    let label = tasks_toggle_label(tasks, open);
    let aria = format!(
        "Todo list: {done} of {total} done. Activate to {} todo list.",
        if open { "close" } else { "open" }
    );
    let t = theme.colors;

    Some(
        v_flex()
            .w_full()
            .items_start()
            .child(
                div()
                    .id("tasks-toggle-button")
                    .debug_selector(|| "tasks-toggle-button".to_string())
                    .role(Role::Button)
                    .aria_label(aria)
                    .cursor_pointer()
                    .px_2()
                    .py_1()
                    .rounded(px(theme.radius_interactive))
                    .text_xs()
                    .text_color(if open {
                        t.text_primary
                    } else {
                        t.text_secondary
                    })
                    .hover(|s| s.bg(t.surface_hover))
                    .child(label)
                    .on_click(cx.listener(|this, _event, _window, cx| {
                        this.dispatch(Message::ToggleTasksPopover, cx);
                    })),
            )
            .into_any_element(),
    )
}

/// Floating todo-list popover rendered via `gpui::deferred` (does not push layout),
/// closing on toggle click, Close button, Escape or transparent outside backdrop click.
pub(crate) fn tasks_popover_overlay(
    this: &RootView,
    theme: &Theme,
    window: &gpui::Window,
    cx: &mut Context<RootView>,
) -> Option<AnyElement> {
    if !this.state.tasks_popover_open {
        return None;
    }
    let empty: [crate::TaskItem; 0] = [];
    let tasks: &[crate::TaskItem] = if !this.state.chat_tasks.is_empty() {
        &this.state.chat_tasks
    } else if let Some(reply) = this
        .state
        .streaming
        .as_ref()
        .filter(|r| !r.tasks.is_empty())
    {
        &reply.tasks
    } else {
        &empty
    };
    if tasks.is_empty() {
        return None;
    }
    let t = theme.colors;
    let done = tasks.iter().filter(|task| task.done).count();
    let total = tasks.len();
    let viewport = window.viewport_size();
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let panel_w = if vw.is_finite() {
        (vw - 32.0).clamp(220.0, 480.0)
    } else {
        220.0
    };

    let mut panel = v_flex()
        .id("tasks-popover-panel")
        .debug_selector(|| "tasks-popover-panel".to_string())
        .role(Role::Dialog)
        .aria_label("Todo list")
        .absolute()
        .bottom(px(150.0))
        .left(px(16.0))
        .w(px(panel_w))
        .max_h(px(320.0))
        .track_scroll(&this.tasks_popover_scroll)
        .overflow_y_scroll()
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(crate::views::chat_chrome::surface::popup_panel_bg(theme))
        .shadow_md()
        .p_3()
        .gap(px(theme.space_2))
        .on_mouse_down(gpui::MouseButton::Left, |_e, _w, cx| {
            cx.stop_propagation();
        })
        .on_click(|_event, _window, cx| {
            cx.stop_propagation();
        })
        .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, _w, cx| {
            if event.keystroke.key.as_str() == "escape" {
                this.dispatch(Message::CloseTasksPopover, cx);
                cx.stop_propagation();
            }
        }))
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child(format!("Todo list · {done}/{total} done")),
                )
                .child(
                    div()
                        .id("tasks-popover-close")
                        .debug_selector(|| "tasks-popover-close-x".to_string())
                        .role(Role::Button)
                        .aria_label("Close todo list")
                        .cursor_pointer()
                        .px_2()
                        .py_1()
                        .rounded(px(theme.radius_interactive))
                        .text_xs()
                        .text_color(t.text_secondary)
                        .hover(|s| s.bg(t.surface_hover))
                        .active(|s| s.opacity(0.85))
                        .child("\u{00d7}")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            this.dispatch(Message::CloseTasksPopover, cx);
                        })),
                ),
        );

    for (idx, task) in tasks.iter().enumerate() {
        let (mark, use_success) = super::todo_item_state::todo_item_marker(task.done);
        let is_expanded = this.state.todo_expanded_rows.contains(&idx);
        let content_len = task.content.chars().count();
        let min_h = super::todo_item_state::row_min_height_px(is_expanded, content_len, 56, 18.0);
        let _hover_off =
            super::todo_item_state::marquee_offset_px(0, content_len, 64, cx.reduce_motion());
        let state_word = if task.done { "done" } else { "open" };
        let row_aria = format!("Todo {state_word}: {}", task.content);
        let text_cell = if is_expanded {
            div()
                .flex_1()
                .min_w_0()
                .whitespace_normal()
                .text_color(if task.done {
                    t.text_secondary
                } else {
                    t.text_primary
                })
                .child(task.content.clone())
        } else {
            div()
                .flex_1()
                .min_w_0()
                .whitespace_nowrap()
                .overflow_hidden()
                .text_color(if task.done {
                    t.text_secondary
                } else {
                    t.text_primary
                })
                .child(task.content.clone())
        };
        panel = panel.child(
            div()
                .id(SharedString::from(format!("tasks-popover-row-{idx}")))
                .debug_selector(move || format!("tasks-popover-row-{idx}"))
                .role(Role::Button)
                .aria_label(row_aria)
                .cursor_pointer()
                .w_full()
                .flex()
                .items_start()
                .gap(px(theme.space_2))
                .py_1()
                .min_h(px(min_h))
                .text_xs()
                .rounded(px(theme.radius_interactive))
                .hover(|s| s.bg(t.surface_hover))
                .on_click(cx.listener(move |this, _ev, _w, cx| {
                    this.dispatch(Message::ToggleTodoRowExpanded(idx), cx);
                    cx.stop_propagation();
                }))
                .child(
                    div()
                        .flex_none()
                        .text_color(if use_success { t.success } else { t.accent })
                        .child(mark),
                )
                .child(text_cell),
        );
    }

    let overlay = div()
        .id("tasks-popover-backdrop")
        .debug_selector(|| "tasks-popover-backdrop".to_string())
        .absolute()
        .left(px(0.0))
        .top(px(0.0))
        .w(px(vw))
        .h(px(vh))
        .bg(gpui::transparent_black())
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.dispatch(Message::CloseTasksPopover, cx);
            cx.stop_propagation();
        }))
        .child(panel);

    Some(gpui::deferred(overlay).into_any_element())
}

/// Exact collapsed tasks toggle label `Tasks · D/T done   [+/-]`.
pub(crate) fn tasks_toggle_label(tasks: &[crate::TaskItem], open: bool) -> String {
    let done = tasks.iter().filter(|t| t.done).count();
    let total = tasks.len();
    let glyph = if open { "[-]" } else { "[+]" };
    format!("Tasks · {done}/{total} done   {glyph}")
}

impl RootView {
    /// Loads persisted checklist with a monotonic load epoch so only latest load applies.
    pub(crate) fn reload_chat_tasks_for_chat(
        &mut self,
        chat_id: tessari_chat_types::ChatId,
        cx: &mut Context<Self>,
    ) {
        let load_epoch = self.state.begin_tasks_load(chat_id);
        let task_store = self.store.clone();
        cx.spawn(async move |this, cx| {
            if let Ok((revision, tasks)) = task_store.chat_tasks_with_rev(chat_id).await {
                let _ = this.update(&mut *cx, |this, cx| {
                    this.dispatch(
                        Message::ChatTasksVersionedLoaded {
                            chat_id,
                            tasks,
                            load_epoch,
                            revision,
                        },
                        cx,
                    );
                });
            }
        })
        .detach();
    }
}
