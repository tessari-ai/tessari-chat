//! Persistent Tasks toggle button and floating todo-list popover overlay.

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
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
    let island = super::task_row::tasks_island_style(theme, open);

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
                    .h(px(32.0))
                    .rounded(px(theme.radius_interactive))
                    .border_1()
                    .text_xs()
                    .whitespace_nowrap()
                    .flex()
                    .items_center()
                    .text_color(island.text)
                    .bg(island.bg)
                    .border_color(island.border)
                    .active(|s| s.opacity(0.9))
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

    let panel = v_flex()
        .id("tasks-popover-panel")
        .debug_selector(|| "tasks-popover-panel".to_string())
        .role(Role::Dialog)
        .aria_label("Todo list")
        .absolute()
        .bottom(px(150.0))
        .left(px(16.0))
        .w(px(panel_w))
        .max_h(px(320.0))
        .overflow_hidden()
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
        }));

    let header = h_flex()
        .id("tasks-popover-header")
        .debug_selector(|| "tasks-popover-header".to_string())
        .w_full()
        .flex_none()
        .items_center()
        .justify_between()
        .gap(px(theme.space_2))
        .child(
            div()
                .min_w_0()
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
                .flex_none()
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
        );

    let mut list = v_flex()
        .id("tasks-popover-list")
        .debug_selector(|| "tasks-popover-list".to_string())
        .w_full()
        .flex_1()
        .min_h_0()
        .max_h(px(256.0))
        .track_scroll(&this.tasks_popover_scroll)
        .on_scroll(
            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                cx.stop_propagation();
            },
        )
        .overflow_y_scroll()
        .gap(px(theme.space_2));

    if tasks.is_empty() {
        list = list.child(
            div()
                .id("tasks-popover-empty")
                .debug_selector(|| "tasks-popover-empty".to_string())
                .role(Role::Status)
                .py_2()
                .text_xs()
                .text_color(t.text_secondary)
                .child("No tasks yet — add one with /task-list-add <text>"),
        );
    } else {
        for (idx, task) in tasks.iter().enumerate() {
            list = list.child(super::task_row::popover_row(this, idx, task, theme, cx));
        }
    }

    let panel = panel.child(header).child(list);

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
