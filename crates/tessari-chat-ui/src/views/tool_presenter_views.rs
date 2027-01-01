//! GPUI card renderers for typed `RowPresenter` bodies (`R-006`).
//! Non-nested, non-scrolling bounded cards; external open runs only on explicit user click.

use std::process::Command;

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::root::RootView;
use crate::theme::Theme;
use crate::tool_presenters::{canonical_present_target, PresenterBody, RowPresenter, SourceModel};

fn http_openable(url: &str) -> bool {
    (url.starts_with("https://") || url.starts_with("http://"))
        && !url.chars().any(char::is_whitespace)
}

fn card_shell(id: String, selector: String, theme: &Theme) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    div()
        .id(SharedString::from(id))
        .debug_selector(move || selector.clone())
        .w_full()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .px_3()
        .py_2()
        .flex()
        .flex_col()
        .gap(px(theme.space_1))
}

fn hidden_note(count: usize, theme: &Theme) -> gpui::Div {
    div()
        .text_size(px(crate::views::chat_typography::tool_detail_px()))
        .text_color(theme.colors.text_secondary)
        .child(format!("... {count} more"))
}

fn checklist_card(
    m: &crate::tool_presenters::ChecklistModel,
    key: &str,
    selector: String,
    theme: &Theme,
) -> gpui::AnyElement {
    let t = theme.colors;
    let mut card = card_shell(format!("checklist-{key}"), selector, theme).child(
        div()
            .text_size(px(crate::views::chat_typography::tool_detail_px()))
            .font_weight(FontWeight::MEDIUM)
            .text_color(t.text_secondary)
            .child(format!("Todos: {}/{} done", m.done, m.total)),
    );
    for r in &m.rows {
        card = card.child(
            h_flex()
                .w_full()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .text_size(px(crate::views::chat_typography::tool_detail_px()))
                        .font_family("monospace")
                        .text_color(t.text_secondary)
                        .child(r.marker.clone()),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_size(px(crate::views::chat_typography::tool_detail_px()))
                        .text_color(t.text_primary)
                        .child(r.text.clone()),
                )
                .child(
                    div()
                        .text_size(px(crate::views::chat_typography::tool_detail_px()))
                        .text_color(t.text_secondary)
                        .child(r.status_label),
                ),
        );
    }
    if m.hidden_items > 0 {
        card = card.child(hidden_note(m.hidden_items, theme));
    }
    card.into_any_element()
}

fn questions_card(
    q: &crate::tool_presenters::QaModel,
    expanded: bool,
    key: &str,
    selector: String,
    theme: &Theme,
) -> gpui::AnyElement {
    let t = theme.colors;
    let mut card = card_shell(format!("questions-{key}"), selector, theme).child(
        div()
            .text_size(px(crate::views::chat_typography::tool_detail_px()))
            .font_weight(FontWeight::MEDIUM)
            .text_color(t.text_secondary)
            .child(q.summary_text.clone()),
    );
    if expanded {
        for pair in &q.pairs {
            card = card.child(
                v_flex()
                    .gap(px(2.0))
                    .child(
                        div()
                            .text_size(px(crate::views::chat_typography::tool_detail_px()))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(t.text_primary)
                            .child(pair.question.clone()),
                    )
                    .child(
                        div()
                            .text_size(px(crate::views::chat_typography::tool_detail_px()))
                            .text_color(t.text_secondary)
                            .child(pair.answer.clone()),
                    ),
            );
        }
    }
    card.into_any_element()
}

fn open_file_button(
    button_id: String,
    path: &str,
    working_dir: Option<&str>,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let raw_path = path.to_string();
    let wd = working_dir.map(str::to_string);
    div()
        .id(SharedString::from(button_id))
        .role(Role::Button)
        .aria_label(format!("Open workspace file {path}"))
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_2()
        .py_1()
        .text_size(px(crate::views::chat_typography::tool_detail_px()))
        .text_color(t.accent)
        .hover(|s| s.bg(t.surface_hover))
        .on_click(cx.listener(move |_this, _event, _window, cx| {
            cx.stop_propagation();
            if let Some(canon) = canonical_present_target(&raw_path, wd.as_deref()) {
                let _ = Command::new("open").arg(canon).spawn();
            }
        }))
        .child("Open")
}

fn deliverables_card(
    items: &[crate::tool_presenters::DeliverableModel],
    hidden_items: usize,
    key: &str,
    selector: String,
    working_dir: Option<&str>,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let total = items.len().saturating_add(hidden_items);
    let mut card = card_shell(format!("deliverables-{key}"), selector, theme).child(
        div()
            .text_size(px(crate::views::chat_typography::tool_detail_px()))
            .font_weight(FontWeight::MEDIUM)
            .text_color(t.text_secondary)
            .child(format!("Deliverables ({total})")),
    );
    for (idx, d) in items.iter().enumerate() {
        card = card.child(
            h_flex()
                .w_full()
                .gap(px(theme.space_2))
                .items_center()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .child(d.name.clone()),
                        )
                        .children(if d.description.is_empty() {
                            None
                        } else {
                            Some(
                                div()
                                    .text_size(px(crate::views::chat_typography::tool_detail_px()))
                                    .text_color(t.text_secondary)
                                    .child(d.description.clone()),
                            )
                        }),
                )
                .child(open_file_button(
                    format!("present-open-{key}-{idx}"),
                    &d.path,
                    working_dir,
                    theme,
                    cx,
                )),
        );
    }
    if hidden_items > 0 {
        card = card.child(hidden_note(hidden_items, theme));
    }
    card.into_any_element()
}

fn source_row(
    item: &SourceModel,
    row_id: String,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let url = item.url.clone();
    div()
        .id(SharedString::from(row_id))
        .role(Role::Link)
        .aria_label(format!("Open source {} ({})", item.title, item.host))
        .cursor_pointer()
        .w_full()
        .gap(px(theme.space_2))
        .flex()
        .flex_row()
        .items_center()
        .hover(|s| s.bg(t.surface_hover))
        .on_click(cx.listener(move |_this, _event, _window, cx| {
            cx.stop_propagation();
            if http_openable(&url) {
                let _ = Command::new("open").arg(&url).spawn();
            }
        }))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(t.text_primary)
                .truncate()
                .child(item.title.clone()),
        )
        .child(
            div()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(t.text_secondary)
                .child(item.host.clone()),
        )
}

fn sources_card(
    items: &[SourceModel],
    hidden_items: usize,
    key: &str,
    selector: String,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let mut card = card_shell(format!("sources-{key}"), selector, theme);
    for (idx, s) in items.iter().enumerate() {
        card = card.child(source_row(s, format!("source-{key}-{idx}"), theme, cx));
    }
    if hidden_items > 0 {
        card = card.child(hidden_note(hidden_items, theme));
    }
    card.into_any_element()
}

fn text_preview_card(
    lines: &[String],
    hidden_lines: usize,
    key: &str,
    selector: String,
    theme: &Theme,
) -> gpui::AnyElement {
    let t = theme.colors;
    let mut card = card_shell(format!("text-preview-{key}"), selector, theme);
    for line in lines {
        card = card.child(
            div()
                .w_full()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .font_family("monospace")
                .text_color(t.text_secondary)
                .truncate()
                .child(line.clone()),
        );
    }
    if hidden_lines > 0 {
        card = card.child(hidden_note(hidden_lines, theme));
    }
    card.into_any_element()
}

pub(super) fn render_error_preview(key: &str, preview: &str, theme: &Theme) -> gpui::AnyElement {
    let t = theme.colors;
    let sel = format!("tool-error-preview-{key}");
    let mut card = card_shell(format!("error-preview-{key}"), sel, theme);
    for line in preview.lines().take(2) {
        card = card.child(
            div()
                .w_full()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .font_family("monospace")
                .text_color(t.error)
                .truncate()
                .child(line.to_string()),
        );
    }
    div()
        .ml(px(theme.space_4))
        .mr(px(theme.space_2))
        .child(card)
        .into_any_element()
}

pub(super) fn render_compact_body(
    model: &RowPresenter,
    key: &str,
    working_dir: Option<&str>,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let inner = match &model.body {
        PresenterBody::Table(m) => {
            return Some(super::tool_table_view::render_table_card(
                m,
                key,
                format!("tool-table-card-{key}"),
                theme,
            ));
        }
        PresenterBody::Findings(m) => {
            return Some(super::tool_findings_view::render_findings_card(
                m,
                key,
                format!("tool-findings-card-{key}"),
                theme,
            ));
        }
        PresenterBody::None => return None,
        PresenterBody::Text(t) => {
            if t.lines.is_empty() {
                return None;
            }
            text_preview_card(
                &t.lines,
                t.hidden_lines,
                key,
                format!("tool-text-preview-{key}"),
                theme,
            )
        }
        PresenterBody::Checklist(m) => {
            checklist_card(m, key, format!("tool-checklist-{key}"), theme)
        }
        PresenterBody::Questions(q) => {
            questions_card(q, false, key, format!("tool-questions-{key}"), theme)
        }
        PresenterBody::Deliverables {
            items,
            hidden_items,
        } => deliverables_card(
            items,
            *hidden_items,
            key,
            format!("tool-deliverables-{key}"),
            working_dir,
            theme,
            cx,
        ),
        PresenterBody::Sources {
            items,
            hidden_items,
        } => sources_card(
            items,
            *hidden_items,
            key,
            format!("tool-sources-{key}"),
            theme,
            cx,
        ),
    };
    Some(
        div()
            .ml(px(theme.space_4))
            .mr(px(theme.space_2))
            .child(inner)
            .into_any_element(),
    )
}

pub(super) fn render_expanded_body(
    model: &RowPresenter,
    key: &str,
    working_dir: Option<&str>,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let sel = format!("tool-expanded-body-{key}");
    let inner = match &model.body {
        PresenterBody::Checklist(m) => checklist_card(m, key, sel, theme),
        PresenterBody::Questions(q) => questions_card(q, true, key, sel, theme),
        PresenterBody::Deliverables {
            items,
            hidden_items,
        } => deliverables_card(items, *hidden_items, key, sel, working_dir, theme, cx),
        PresenterBody::Sources {
            items,
            hidden_items,
        } => sources_card(items, *hidden_items, key, sel, theme, cx),
        PresenterBody::Table(m) => {
            return Some(super::tool_table_view::render_table_card(
                m, key, sel, theme,
            ));
        }
        PresenterBody::Findings(m) => {
            return Some(super::tool_findings_view::render_findings_card(
                m, key, sel, theme,
            ));
        }
        PresenterBody::None | PresenterBody::Text(_) => return None,
    };
    Some(
        div()
            .ml(px(theme.space_4))
            .mr(px(theme.space_2))
            .child(inner)
            .into_any_element(),
    )
}
