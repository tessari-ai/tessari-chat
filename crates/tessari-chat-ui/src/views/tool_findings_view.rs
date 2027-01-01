//! Native GPUI findings card for `ReportFindings` (`R-006`), from persisted arguments.
//! Status is carried by text tags and role/name, never color alone.

use gpui::{
    div, px, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::v_flex;

use crate::theme::Theme;
use crate::tool_presenters::FindingsModel;

pub(super) fn render_findings_card(
    m: &FindingsModel,
    key: &str,
    selector: String,
    theme: &Theme,
) -> gpui::AnyElement {
    let t = theme.colors;
    let aria = format!(
        "Findings card, {} total findings, {} shown{}",
        m.total,
        m.items.len(),
        m.level
            .as_ref()
            .map(|l| format!(", effort level {l}"))
            .unwrap_or_default()
    );
    let header = match &m.level {
        Some(level) => format!("Findings reported: {} (level: {level})", m.total),
        None => format!("Findings reported: {}", m.total),
    };

    let mut card = v_flex()
        .id(gpui::SharedString::from(format!("report-findings-{key}")))
        .debug_selector(move || selector.clone())
        .role(Role::Group)
        .aria_label(aria)
        .w_full()
        .min_w_0()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .px_3()
        .py_2()
        .gap(px(theme.space_1));

    card = card.child(
        div()
            .w_full()
            .min_w_0()
            .text_size(px(crate::views::chat_typography::tool_detail_px()))
            .font_weight(FontWeight::MEDIUM)
            .text_color(t.text_primary)
            .child(header),
    );

    if m.items.is_empty() {
        card = card.child(
            div()
                .w_full()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(t.text_secondary)
                .child("No findings reported".to_string()),
        );
    }

    for row in &m.items {
        let mut block = div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(theme.space_1))
            .py_1()
            .px_1()
            .border_1()
            .border_color(t.border)
            .child(
                div().w_full().flex().gap(px(theme.space_2)).child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_size(px(crate::views::chat_typography::tool_detail_px()))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .truncate()
                        .child(row.location.clone()),
                ),
            )
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .text_size(px(crate::views::chat_typography::tool_detail_px()))
                    .text_color(t.text_secondary)
                    .truncate()
                    .child(row.headline.clone()),
            );
        if !row.meta.is_empty() {
            let meta_line = div()
                .w_full()
                .min_w_0()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(t.text_secondary)
                .truncate()
                .child(row.meta.clone());
            block = block.child(meta_line);
        }
        card = card.child(block);
    }

    if m.hidden_items > 0 {
        card = card.child(
            div()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(t.text_secondary)
                .child(format!(
                    "... {} more findings (expand row to show all {})",
                    m.hidden_items, m.total
                )),
        );
    }

    div()
        .ml(px(theme.space_4))
        .mr(px(theme.space_2))
        .w_full()
        .min_w_0()
        .child(card)
        .into_any_element()
}
