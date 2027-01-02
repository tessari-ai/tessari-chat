//! Right-edge collapsible send queue card above the chat composer.

use gpui::{
    div, px, AppContext, Context, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::send_queue::{
    popover_max_height_px, popover_max_width_px, queue_action_aria, queue_action_selector,
    queue_item_preview_text, queue_state_label, send_up_to_tooltip, DrainMode, QueueActionKind,
    QueuedItem,
};

use super::root::RootView;

#[derive(Clone, Copy)]
struct BtnStyle {
    bg: gpui::Hsla,
    fg: gpui::Hsla,
    radius: f32,
    tooltip: Option<&'static str>,
}

fn action_button(
    dom_id: String,
    selector: String,
    label: &str,
    aria: String,
    style: BtnStyle,
) -> gpui::Stateful<gpui::Div> {
    let b = div()
        .id(SharedString::from(dom_id))
        .debug_selector(move || selector.clone())
        .role(Role::Button)
        .aria_label(aria)
        .cursor_pointer()
        .flex_none()
        .h(px(22.0))
        .px_2()
        .rounded(px(style.radius))
        .bg(style.bg)
        .text_color(style.fg)
        .text_xs()
        .flex()
        .items_center()
        .justify_center()
        .child(label.to_string());
    match style.tooltip {
        Some(tip) => b.tooltip(move |_, cx| {
            cx.new(|_| gpui_component::tooltip::Tooltip::new(tip))
                .into()
        }),
        None => b,
    }
}

fn pause_toggle_button(
    dom_id: &str,
    mode: DrainMode,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let is_paused = mode == DrainMode::Paused;
    let t = theme.colors;
    let label = if is_paused { "Resume" } else { "Pause" };
    let aria = if is_paused {
        "Resume paused queue"
    } else {
        "Pause queue auto-drain"
    };
    action_button(
        dom_id.to_string(),
        "queue-pause-toggle".to_string(),
        label,
        aria.to_string(),
        BtnStyle {
            bg: if is_paused {
                t.accent
            } else {
                t.surface_raised
            },
            fg: if is_paused {
                t.text_on_accent
            } else {
                t.text_primary
            },
            radius: theme.radius_interactive,
            tooltip: None,
        },
    )
    .on_click(cx.listener(|this, _ev, _w, cx| {
        cx.stop_propagation();
        this.queue_toggle_pause(cx);
    }))
}

fn item_row(
    item: &QueuedItem,
    position: usize,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let id = item.id;
    let preview = queue_item_preview_text(item, 44);
    let item_chat_id = item.chat_id;
    let human_pos = position.saturating_add(1);
    let neutral = BtnStyle {
        bg: t.surface_raised,
        fg: t.text_primary,
        radius: theme.radius_interactive,
        tooltip: None,
    };

    let now_btn = action_button(
        format!("queue-now-{id}"),
        queue_action_selector(QueueActionKind::SendNow, id),
        "Now",
        queue_action_aria(QueueActionKind::SendNow, human_pos),
        BtnStyle {
            bg: t.accent,
            fg: t.text_on_accent,
            ..neutral
        },
    )
    .on_click(cx.listener(move |this, _ev, _w, cx| {
        this.queue_item_action(QueueActionKind::SendNow, id, cx);
    }));

    let up_btn = action_button(
        format!("queue-up-{id}"),
        queue_action_selector(QueueActionKind::SendUpTo, id),
        "Up to",
        queue_action_aria(QueueActionKind::SendUpTo, human_pos),
        BtnStyle {
            tooltip: Some(send_up_to_tooltip()),
            ..neutral
        },
    )
    .on_click(cx.listener(move |this, _ev, _w, cx| {
        this.queue_item_action(QueueActionKind::SendUpTo, id, cx);
    }));

    let all_btn = action_button(
        format!("queue-all-{id}"),
        queue_action_selector(QueueActionKind::SendAll, id),
        "All",
        queue_action_aria(QueueActionKind::SendAll, human_pos),
        BtnStyle { ..neutral },
    )
    .on_click(cx.listener(move |this, _ev, _w, cx| {
        this.queue_item_action(QueueActionKind::SendAll, id, cx);
    }));

    let edit_btn = action_button(
        format!("queue-edit-{id}"),
        queue_action_selector(QueueActionKind::Edit, id),
        "Edit",
        queue_action_aria(QueueActionKind::Edit, human_pos),
        BtnStyle { ..neutral },
    )
    .on_click(cx.listener(move |this, _ev, window, cx| {
        this.open_queue_edit_modal(item_chat_id, id, window, cx);
    }));

    let del_btn = action_button(
        format!("queue-del-{id}"),
        queue_action_selector(QueueActionKind::Delete, id),
        "Del",
        queue_action_aria(QueueActionKind::Delete, human_pos),
        BtnStyle {
            fg: t.text_secondary,
            ..neutral
        },
    )
    .on_click(cx.listener(move |this, _ev, _w, cx| {
        this.queue_item_action(QueueActionKind::Delete, id, cx);
    }));

    v_flex()
        .id(SharedString::from(format!("queue-row-el-{id}")))
        .debug_selector(move || format!("queue-row-{id}"))
        .w_full()
        .gap(px(theme.space_1))
        .py_1()
        .child(
            div()
                .w_full()
                .min_w_0()
                .whitespace_nowrap()
                .overflow_hidden()
                .text_xs()
                .text_color(t.text_primary)
                .child(format!("{human_pos}. {preview}")),
        )
        .child(
            h_flex()
                .w_full()
                .gap(px(theme.space_1))
                .child(now_btn)
                .child(up_btn)
                .child(all_btn)
                .child(edit_btn)
                .child(del_btn),
        )
        .into_any_element()
}

fn render_pill(
    count: usize,
    mode: DrainMode,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    div()
        .w_full()
        .flex()
        .justify_end()
        .child(render_pill_chip(count, mode, theme, cx))
        .into_any_element()
}

/// Compact pill element without outer full-width wrapper (shared by queue card and combined row).
pub(crate) fn render_pill_chip(
    count: usize,
    mode: DrainMode,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let toggle_aria = queue_action_aria(QueueActionKind::Expand, count);
    h_flex()
        .id("send-queue-pill-el")
        .debug_selector(|| "send-queue-pill".to_string())
        .items_center()
        .gap(px(theme.space_2))
        .px_2()
        .py_1()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .cursor_pointer()
        .role(Role::Button)
        .aria_label(toggle_aria.clone())
        .on_click(cx.listener(|this, _ev, _w, cx| {
            this.queue_toggle_collapse(cx);
        }))
        .child(
            div()
                .id("send-queue-pill-count-el")
                .debug_selector(|| "send-queue-pill-count".to_string())
                .text_xs()
                .text_color(t.text_primary)
                .child(queue_state_label(count, mode)),
        )
        .child(pause_toggle_button(
            "queue-pause-toggle-pill-el",
            mode,
            theme,
            cx,
        ))
        .child(
            action_button(
                "queue-expand-btn".to_string(),
                "queue-expand-toggle".to_string(),
                "[+]",
                toggle_aria,
                BtnStyle {
                    bg: t.surface_raised,
                    fg: t.text_primary,
                    radius: theme.radius_interactive,
                    tooltip: None,
                },
            )
            .on_click(cx.listener(|this, _ev, _w, cx| {
                this.queue_toggle_collapse(cx);
                cx.stop_propagation();
            })),
        )
        .into_any_element()
}

fn render_card(
    items: &[QueuedItem],
    mode: DrainMode,
    scroll_handle: &gpui::ScrollHandle,
    card_w: f32,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let count = items.len();
    let rows: Vec<gpui::AnyElement> = items
        .iter()
        .enumerate()
        .map(|(i, it)| item_row(it, i, theme, cx))
        .collect();
    let base_style = BtnStyle {
        bg: t.surface_raised,
        fg: t.text_primary,
        radius: theme.radius_interactive,
        tooltip: None,
    };

    let header_all = action_button(
        "queue-header-all-btn".to_string(),
        "queue-header-send-all".to_string(),
        "Send all",
        queue_action_aria(QueueActionKind::SendAll, count),
        base_style,
    )
    .on_click(cx.listener(|this, _ev, _w, cx| {
        if let Some(cid) = this.state.current.or(this.active_turn_chat) {
            this.queue_action_for_chat(QueueActionKind::SendAll, 0, cid, cx);
        }
    }));

    let clear_all_btn = action_button(
        "queue-clear-all-btn".to_string(),
        "queue-clear-all".to_string(),
        "Clear queue",
        crate::send_queue::clear_queue_aria_label().to_string(),
        base_style,
    )
    .on_click(cx.listener(|this, _ev, _w, cx| {
        cx.stop_propagation();
        this.queue_clear_all_current_chat(cx);
    }));

    let collapse_btn = action_button(
        "queue-collapse-btn".to_string(),
        "queue-collapse-toggle".to_string(),
        "[-]",
        queue_action_aria(QueueActionKind::Collapse, count),
        BtnStyle {
            fg: t.text_secondary,
            ..base_style
        },
    )
    .on_click(cx.listener(|this, _ev, _w, cx| {
        this.queue_toggle_collapse(cx);
    }));

    div()
        .w_full()
        .flex()
        .justify_end()
        .child(
            v_flex()
                .id("send-queue-popover-el")
                .debug_selector(|| "send-queue-popover".to_string())
                .w(px(card_w))
                .flex_none()
                .rounded(px(theme.radius_card))
                .border_1()
                .border_color(t.border)
                .bg(crate::views::chat_chrome::surface::popup_glass_bg(theme))
                .p(px(theme.space_2))
                .gap(px(theme.space_1))
                .child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .gap(px(theme.space_2))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .child(queue_state_label(count, mode)),
                        )
                        .child(
                            h_flex()
                                .gap(px(theme.space_1))
                                .child(pause_toggle_button(
                                    "queue-pause-toggle-card-el",
                                    mode,
                                    theme,
                                    cx,
                                ))
                                .child(header_all)
                                .child(clear_all_btn)
                                .child(collapse_btn),
                        ),
                )
                .child(
                    v_flex()
                        .id("send-queue-list")
                        .w_full()
                        .max_h(px(popover_max_height_px()))
                        .track_scroll(scroll_handle)
                        .on_scroll(
                            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                                cx.stop_propagation();
                            },
                        )
                        .overflow_y_scroll()
                        .gap(px(theme.space_1))
                        .children(rows),
                ),
        )
        .into_any_element()
}

fn active_queue_chat_id(this: &RootView) -> Option<tessari_chat_types::ChatId> {
    this.state
        .current
        .or_else(|| this.state.chats.first().map(|c| c.id()))
        .or(this.active_turn_chat)
}

/// Width of the floating queue card clamped inside the current viewport with margins.
pub(crate) fn queue_overlay_card_width(viewport_w: f32) -> f32 {
    if viewport_w.is_finite() && viewport_w > 0.0 {
        popover_max_width_px().min((viewport_w - 32.0).max(200.0))
    } else {
        popover_max_width_px()
    }
}

/// Flow-level pill anchor used in both collapsed and expanded queue states (zero flow shift).
pub(crate) fn render_send_queue_pill_flow(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let chat_id = active_queue_chat_id(this)?;
    let items = this.send_queue.items(chat_id);
    if items.is_empty() {
        return None;
    }
    let mode = this.send_queue.mode(chat_id);
    Some(render_pill(items.len(), mode, theme, cx))
}

/// In-flow queue area now renders only the compact pill anchor, never the expanded card.
pub(crate) fn render_send_queue_area(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    render_send_queue_pill_flow(this, theme, cx)
}

/// Floating expanded queue card rendered as an absolute deferred overlay inside message area.
pub(crate) fn render_send_queue_overlay(
    this: &RootView,
    theme: &crate::theme::Theme,
    window: &gpui::Window,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    if this.send_queue.collapsed() {
        return None;
    }
    let chat_id = active_queue_chat_id(this)?;
    let items = this.send_queue.items(chat_id);
    if items.is_empty() {
        return None;
    }
    let mode = this.send_queue.mode(chat_id);
    let card_w = queue_overlay_card_width(f32::from(window.viewport_size().width));
    let card = render_card(
        &items,
        mode,
        &this.send_queue_list_scroll,
        card_w,
        theme,
        cx,
    );
    let positioned = div()
        .absolute()
        .right(px(0.0))
        .bottom(px(8.0))
        .w(px(card_w))
        .child(card);
    Some(gpui::deferred(positioned).into_any_element())
}
