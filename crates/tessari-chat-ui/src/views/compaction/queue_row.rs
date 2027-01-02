//! Combined single-row layout for collapsed queue indicator and tasks toggle (CB-01 / C01).

use gpui::{px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Styled};
use gpui_component::h_flex;

use crate::theme::Theme;
use crate::views::root::RootView;

/// Pure layout plan for queue indicator + tasks toggle area above working card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueTasksBarPlan {
    pub combined_single_row: bool,
    pub show_queue_pill: bool,
    pub show_tasks_toggle: bool,
    pub rows_between_controls: usize,
}

/// Pure planner: combines collapsed queue pill and tasks toggle on one row when both visible.
pub fn plan_queue_tasks_bar(
    queue_items: usize,
    queue_collapsed: bool,
    tasks_len: usize,
    _tasks_open: bool,
) -> QueueTasksBarPlan {
    let show_q = queue_items > 0 && queue_collapsed;
    let show_t = tasks_len > 0;
    QueueTasksBarPlan {
        combined_single_row: show_q && show_t,
        show_queue_pill: show_q,
        show_tasks_toggle: show_t,
        rows_between_controls: 0,
    }
}

/// Renders queue/tasks header area according to `plan_queue_tasks_bar`.
pub(crate) fn render_queue_tasks_area(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Vec<AnyElement> {
    let chat_id = this
        .state
        .current
        .or_else(|| this.state.chats.first().map(|c| c.id()))
        .or(this.active_turn_chat);
    let q_len = chat_id
        .map(|id| this.send_queue.items(id).len())
        .unwrap_or(0);
    let t_len = this.state.chat_tasks.len();
    let plan = plan_queue_tasks_bar(
        q_len,
        this.send_queue.collapsed(),
        t_len,
        this.state.tasks_popover_open,
    );

    let has_queue = q_len > 0;
    if has_queue && plan.show_tasks_toggle {
        let mode = chat_id
            .map(|id| this.send_queue.mode(id))
            .unwrap_or(crate::send_queue::DrainMode::Auto);
        let pill = crate::views::send_queue_popover::render_pill_chip(q_len, mode, theme, cx);
        let row = h_flex()
            .id("queue-tasks-header-row")
            .w_full()
            .items_start()
            .justify_between()
            .gap(px(theme.space_2))
            .debug_selector(|| "queue-tasks-header-row".to_string())
            .children(super::tasks_toggle_bar(this, theme, cx).map(|el| {
                h_flex()
                    .flex_1()
                    .min_w_0()
                    .justify_start()
                    .child(el)
                    .into_any_element()
            }))
            .child(pill);
        return vec![row.into_any_element()];
    }

    let mut out = Vec::new();
    if has_queue {
        if let Some(q) =
            crate::views::send_queue_popover::render_send_queue_pill_flow(this, theme, cx)
        {
            out.push(q);
        }
    }
    if plan.show_tasks_toggle {
        if let Some(t) = super::tasks_toggle_bar(this, theme, cx) {
            out.push(t);
        }
    }
    out
}
