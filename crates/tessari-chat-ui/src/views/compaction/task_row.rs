//! Individual task row builder for the Tasks popover (`C13` inner list rows).

use gpui::{
    div, px, Context, InteractiveElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled,
};

use crate::theme::Theme;
use crate::views::root::RootView;

/// Builds one `tasks-popover-row-{idx}` toggle row (moved unchanged from `tasks.rs` for size budget).
pub(super) fn popover_row(
    this: &RootView,
    idx: usize,
    task: &crate::TaskItem,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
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
        .text_size(px(14.0))
        .rounded(px(theme.radius_interactive))
        .hover(|s| s.bg(t.surface_hover))
        .on_click(cx.listener(move |this, _ev, _w, cx| {
            this.dispatch(crate::app::Message::ToggleTodoRowExpanded(idx), cx);
            cx.stop_propagation();
        }))
        .child(
            div()
                .flex_none()
                .text_color(if use_success { t.success } else { t.accent })
                .child(mark),
        )
        .child(text_cell)
}

/// Styling tokens for Tasks island pill (`C15`).
pub(super) struct TasksIslandStyle {
    pub(super) bg: gpui::Hsla,
    pub(super) border: gpui::Hsla,
    pub(super) text: gpui::Hsla,
}

/// Pure Tasks island pill style by open state: persistent `surface_raised` fill (queue pill family)
/// with hairline border at rest and hover fill + accent rim on open (non-color label `[+]`/`[-]` also differs).
pub(super) fn tasks_island_style(theme: &Theme, open: bool) -> TasksIslandStyle {
    let t = theme.colors;
    TasksIslandStyle {
        bg: if open {
            t.surface_hover
        } else {
            t.surface_raised
        },
        border: if open { t.accent } else { t.border },
        text: t.text_primary,
    }
}
