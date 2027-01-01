//! GPUI rendering of chronological `TurnBlock` items (thinking, text, tool groups).

use std::collections::HashMap;

use gpui::{
    div, px, Context, FontWeight, Hsla, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};
use tessari_chat_core::chats::{Chat, ChatMessage};
use tessari_chat_types::MessageId;

use super::root::RootView;
use crate::app::Message;
use crate::theme::Theme;
use crate::tool_blocks::{is_group_open, CallStatus, ToolCallItem, ToolGroup, TurnBlock};
use crate::tool_icons::{block_icon_bytes, tool_icon_bytes};

fn icon(bytes: &[u8], color: Hsla) -> gpui::Svg {
    gpui::svg()
        .data(bytes)
        .w(px(16.0))
        .h(px(16.0))
        .flex_none()
        .text_color(color)
}

pub(crate) fn render_turn_block(
    view: &RootView,
    block: &TurnBlock,
    positions: &HashMap<MessageId, usize>,
    chat: &Chat,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    match block {
        TurnBlock::Thinking { message_id, text } => {
            render_thinking(*message_id, text, view, theme, cx).into_any_element()
        }
        TurnBlock::Text { message_id, text } => {
            if let Some(&idx) = positions.get(message_id) {
                let msg: &ChatMessage = &chat.messages()[idx];
                if !msg.content().starts_with('\u{2692}') {
                    return view.message_row(msg, idx, chat, theme, cx);
                }
            }
            render_turn_markdown_text(*message_id, text, view, theme).into_any_element()
        }
        TurnBlock::ToolGroup(group) => {
            render_group(group, chat, view, theme, cx).into_any_element()
        }
    }
}

fn render_turn_markdown_text(
    message_id: MessageId,
    text: &str,
    view: &RootView,
    theme: &Theme,
) -> gpui::AnyElement {
    let body_size = px(view.state.app_settings.chat_font_size.px());
    let mut el = div()
        .id(SharedString::from(format!("turn-text-{message_id}")))
        .debug_selector(move || format!("turn-text-{message_id}"))
        .w_full()
        .px_2()
        .py_1()
        .text_size(body_size)
        .text_color(theme.colors.text_primary);
    if theme.palette == crate::theme::ThemePalette::GlassLight {
        el = el
            .rounded(px(theme.radius_interactive))
            .bg(theme.colors.glass_inner_card)
            .border_1()
            .border_color(theme.colors.hairline_rim);
    }
    el.child(crate::markdown_table::render_markdown_text(
        text,
        body_size,
        theme,
        &message_id.to_string(),
    ))
    .into_any_element()
}

fn render_thinking(
    message_id: MessageId,
    text: &str,
    view: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let open = view.state.reasoning_open_messages.contains(&message_id);
    let chevron = if open {
        "chevron-down"
    } else {
        "chevron-right"
    };
    let active = crate::views::chat_chrome::thinking_pulse::is_active_thinking(
        message_id,
        view.state.streaming.as_ref(),
    );
    let reduce_motion = cx.reduce_motion();
    let label = if open {
        "Collapse thinking".to_string()
    } else {
        "Expand thinking".to_string()
    };
    let label = if active {
        format!("{label} (in progress)")
    } else {
        label
    };
    let label_element = crate::views::chat_chrome::thinking_pulse::thinking_label_element(
        active,
        reduce_motion,
        message_id,
        theme,
    );
    let think_sel = format!("thinking-{message_id}");
    let mut col = v_flex().gap(px(theme.space_1)).w_full().child(
        div()
            .id(gpui::SharedString::from(format!("thinking-{message_id}")))
            .debug_selector(move || think_sel.clone())
            .role(Role::Button)
            .aria_label(label)
            .cursor_pointer()
            .rounded(px(theme.radius_interactive))
            .px_2()
            .py_1()
            .bg(if theme.palette == crate::theme::ThemePalette::GlassLight {
                t.glass_inner_card
            } else {
                gpui::transparent_black()
            })
            .hover(|s| s.bg(t.surface_hover))
            .on_click(cx.listener(move |this, _event, _window, cx| {
                this.dispatch(Message::ToggleMessageReasoning(message_id), cx);
            }))
            .child(
                h_flex()
                    .gap(px(theme.space_2))
                    .items_center()
                    .child(icon(block_icon_bytes("bulb"), t.text_secondary))
                    .child(label_element)
                    .children(view.thinking_duration_badge(message_id, theme))
                    .child(
                        div()
                            .id(gpui::SharedString::from(format!(
                                "thinking-chevron-{message_id}"
                            )))
                            .debug_selector(move || format!("thinking-chevron-{message_id}"))
                            .child(icon(block_icon_bytes(chevron), t.text_secondary)),
                    ),
            ),
    );
    if open {
        col = col.child(
            div()
                .ml(px(theme.space_4))
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.border)
                .bg(t.surface_raised)
                .px_3()
                .py_2()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(t.text_secondary)
                .child(text.to_string()),
        );
    }
    col
}

fn render_group(
    group: &ToolGroup,
    chat: &Chat,
    view: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let open = is_group_open(
        &view.state.tool_group_overrides,
        group.anchor,
        group.default_open,
    );
    let failed = group.failed_count;
    let pending = group.calls.iter().any(|c| c.status == CallStatus::Pending);
    let status_text = crate::tool_presenters::group_status_text(group);
    let status_color = if failed > 0 {
        t.error
    } else if pending {
        t.accent
    } else {
        t.text_secondary
    };
    let status_el = if status_text.is_empty() {
        None
    } else {
        Some(
            div()
                .text_size(px(crate::views::chat_typography::tool_summary_px()))
                .text_color(status_color)
                .child(status_text),
        )
    };
    let group_sel = format!("tool-group-{}", group.anchor);
    let chevron = if open {
        "chevron-down"
    } else {
        "chevron-right"
    };
    let aria = format!(
        "{} tool group: {}",
        if open { "Collapse" } else { "Expand" },
        group.summary
    );
    let anchor = group.anchor;
    let default_open = group.default_open;

    let mut col = v_flex().gap(px(2.0)).w_full().child(
        div()
            .id(gpui::SharedString::from(format!("tg-{anchor}")))
            .debug_selector(move || group_sel.clone())
            .role(Role::Button)
            .aria_label(aria)
            .cursor_pointer()
            .rounded(px(theme.radius_interactive))
            .px_2()
            .py_1()
            .bg(if theme.palette == crate::theme::ThemePalette::GlassLight {
                t.glass_inner_card
            } else {
                gpui::transparent_black()
            })
            .hover(|s| s.bg(t.surface_hover))
            .on_click(cx.listener(move |this, _event, _window, cx| {
                this.dispatch(
                    Message::ToggleToolGroup {
                        anchor,
                        default_open,
                    },
                    cx,
                );
            }))
            .child(
                h_flex()
                    .w_full()
                    .gap(px(theme.space_2))
                    .items_center()
                    .child(icon(
                        tool_icon_bytes(
                            group
                                .calls
                                .first()
                                .map(|c| c.name.as_str())
                                .unwrap_or("tool"),
                        ),
                        if failed > 0 {
                            t.error
                        } else {
                            t.text_secondary
                        },
                    ))
                    .child(
                        div()
                            .debug_selector(move || format!("tool-group-summary-{anchor}"))
                            .text_size(px(crate::views::chat_typography::tool_summary_px()))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if open {
                                t.text_primary
                            } else {
                                t.text_secondary
                            })
                            .child(group.summary.clone()),
                    )
                    .child(div().flex_1())
                    .children(status_el)
                    .child(icon(block_icon_bytes(chevron), t.text_secondary)),
            ),
    );
    // Group header carries its own leading icon per group kind below (override generic icon).
    if open {
        for item in &group.calls {
            col = col.child(render_call_row(item, chat, view, theme, cx));
        }
    }
    col
}

fn render_diff_lines(
    lines: &[crate::tool_diff::DiffLine],
    theme: &Theme,
    _key: &str,
) -> gpui::AnyElement {
    use crate::tool_diff::DiffKind;
    let t = theme.colors;
    let mut col = v_flex()
        .w_full()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .px_3()
        .py_2()
        .gap(px(1.0));
    for line in lines {
        let (prefix, color) = match line.kind {
            DiffKind::Added => ("+ ", t.success),
            DiffKind::Removed => ("- ", t.error),
            DiffKind::Context => ("  ", t.text_secondary),
            DiffKind::Gap => ("  ", t.text_secondary),
        };
        let text = if line.kind == DiffKind::Gap {
            format!("  ... {} ...", line.text)
        } else {
            format!("{prefix}{}", line.text)
        };
        col = col.child(
            div()
                .w_full()
                .font_family("monospace")
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(color)
                .child(text),
        );
    }
    col.into_any_element()
}

fn render_call_row(
    item: &ToolCallItem,
    chat: &Chat,
    view: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let row_open = view.state.tool_row_open.contains(&item.key);
    let model = crate::tool_presenters::present_item(item, row_open);
    let summary_only = crate::tool_presenters::is_skill_summary_tool(&item.name);
    let status_color = match item.status {
        CallStatus::Failed => t.error,
        CallStatus::Pending => t.accent,
        CallStatus::Done => t.success,
    };
    let key = item.key.clone();
    let toggle_key = key.clone();
    let row_sel = format!("tool-row-{key}");
    let copy_text = item.output.clone();
    let copy_sel = format!("tcopy-{key}");
    let mut row = v_flex().gap(px(2.0)).ml(px(theme.space_4)).child(
        div()
            .id(SharedString::from(format!("trow-{key}")))
            .debug_selector(move || row_sel.clone())
            .role(Role::Button)
            .aria_label(format!(
                "{} {} - {}",
                item.verb,
                item.target,
                crate::tool_blocks::hook_row_status_label(item)
            ))
            .cursor_pointer()
            .rounded(px(theme.radius_interactive))
            .px_2()
            .py_1()
            .bg(if theme.palette == crate::theme::ThemePalette::GlassLight {
                t.glass_inner_card
            } else {
                gpui::transparent_black()
            })
            .hover(|s| s.bg(t.surface_hover))
            .on_click(cx.listener(move |this, _event, _window, cx| {
                this.dispatch(Message::ToggleToolRow(toggle_key.clone()), cx);
            }))
            .child(
                h_flex()
                    .w_full()
                    .gap(px(theme.space_2))
                    .items_center()
                    .child(icon(tool_icon_bytes(&item.name), t.text_secondary))
                    .child(
                        div()
                            .text_size(px(crate::views::chat_typography::tool_detail_px()))
                            .text_color(t.text_primary)
                            .child(item.verb.clone()),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(crate::views::chat_typography::tool_detail_px()))
                            .text_color(t.text_secondary)
                            .truncate()
                            .child(item.target.clone()),
                    )
                    .children(item.size_label.as_ref().map(|s| {
                        div()
                            .text_size(px(crate::views::chat_typography::tool_detail_px()))
                            .text_color(t.text_secondary)
                            .child(format!("· {s}"))
                    }))
                    .child(
                        div()
                            .text_size(px(crate::views::chat_typography::tool_detail_px()))
                            .text_color(status_color)
                            .child(format!(
                                "{} {}",
                                item.status.marker(),
                                crate::tool_blocks::hook_row_status_label(item)
                            )),
                    )
                    .children(view.tool_duration_badge(&item.key, theme))
                    .child(icon(
                        block_icon_bytes(if row_open {
                            "chevron-down"
                        } else {
                            "chevron-right"
                        }),
                        t.text_secondary,
                    )),
            ),
    );
    if !row_open && !summary_only {
        if item.status == CallStatus::Failed {
            if let Some(err) = &model.error_preview {
                row = row.child(super::tool_presenter_views::render_error_preview(
                    &key, err, theme,
                ));
            }
        } else {
            if let Some(preview) =
                crate::tool_diff::tool_diff_preview(&item.name, &item.arguments, false)
            {
                if !preview.is_empty() {
                    row = row.child(
                        div()
                            .ml(px(theme.space_4))
                            .child(render_diff_lines(&preview, theme, &key)),
                    );
                }
            }
            if let Some(compact) = super::tool_presenter_views::render_compact_body(
                &model,
                &key,
                chat.working_dir(),
                theme,
                cx,
            ) {
                row = row.child(compact);
            }
        }
    }
    if row_open && !summary_only {
        let diff_lines = if item.status != CallStatus::Failed {
            crate::tool_diff::tool_diff_preview(&item.name, &item.arguments, true)
                .filter(|lines| !lines.is_empty())
        } else {
            None
        };
        let shown: String = item.output.chars().take(2_000).collect();
        let body = crate::tool_presenters::expanded_text_body(item, &model, diff_lines.is_some())
            .unwrap_or_else(|| {
                if let Some(lines) = &diff_lines {
                    let summary = item.output.lines().next().unwrap_or("");
                    format!(
                        "Diff shown above ({} lines shown). {}",
                        lines.len(),
                        summary.chars().take(160).collect::<String>()
                    )
                } else if shown.trim().is_empty() {
                    "(no output)".to_string()
                } else if item.output.chars().count() > 2_000 {
                    format!("{shown}...")
                } else {
                    shown
                }
            });
        let box_sel = format!("tool-expanded-box-{key}");
        let text_sel = format!("tool-expanded-text-{key}");
        row = row.child(
            v_flex()
                .id(SharedString::from(format!("tool-expanded-box-{key}")))
                .debug_selector(move || box_sel.clone())
                .ml(px(theme.space_4))
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.border)
                .bg(t.surface_raised)
                .px_3()
                .py_2()
                .gap(px(theme.space_1))
                .child(
                    h_flex().w_full().justify_end().child(
                        div()
                            .id(SharedString::from(format!("tcopy-{key}")))
                            .debug_selector(move || copy_sel.clone())
                            .role(Role::Button)
                            .aria_label("Copy tool output")
                            .cursor_pointer()
                            .text_size(px(crate::views::chat_typography::tool_detail_px()))
                            .text_color(t.text_secondary)
                            .child("\u{29c9}")
                            .on_click(cx.listener(move |_this, _event, _window, cx| {
                                cx.stop_propagation();
                                cx.write_to_clipboard(gpui::ClipboardItem::new_string(
                                    copy_text.clone(),
                                ));
                            })),
                    ),
                )
                .children(
                    diff_lines
                        .as_ref()
                        .map(|lines| render_diff_lines(lines, theme, &key)),
                )
                .children(
                    super::tool_presenter_views::render_expanded_body(
                        &model,
                        &key,
                        chat.working_dir(),
                        theme,
                        cx,
                    )
                    .into_iter()
                    .collect::<Vec<_>>(),
                )
                .child(
                    div()
                        .id(SharedString::from(format!("tool-expanded-text-{key}")))
                        .debug_selector(move || text_sel.clone())
                        .w_full()
                        .text_size(px(crate::views::chat_typography::tool_detail_px()))
                        .font_family("monospace")
                        .text_color(t.text_secondary)
                        .child(body),
                ),
        );
    }
    row.into_any_element()
}
