//! Native GPUI bordered table card for `draw_table` (`R-006`).
//! Fixed non-scrolling grid with per-cell truncation: no nested wheel-scroll capture.

use gpui::{
    div, px, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::theme::Theme;
use crate::tool_presenters::TableModel;

fn cell_el(text: &str, is_numeric: bool, bold: bool, theme: &Theme) -> gpui::AnyElement {
    let t = theme.colors;
    let mut text_div = div()
        .text_size(px(crate::views::chat_typography::tool_detail_px()))
        .text_color(t.text_primary)
        .truncate()
        .child(text.to_string());
    if bold {
        text_div = text_div.font_weight(FontWeight::BOLD);
    }
    let inner = if is_numeric {
        div()
            .w_full()
            .flex()
            .justify_end()
            .child(text_div)
            .into_any_element()
    } else {
        div().w_full().child(text_div).into_any_element()
    };
    div().flex_1().min_w_0().child(inner).into_any_element()
}

pub(super) fn render_table_card(
    m: &TableModel,
    key: &str,
    selector: String,
    theme: &Theme,
) -> gpui::AnyElement {
    let t = theme.colors;
    let title_part = m
        .title
        .as_ref()
        .map(|title| format!("{title} - "))
        .unwrap_or_default();
    let aria = format!(
        "{}Table {} columns {} rows{}",
        title_part,
        m.columns.len(),
        m.row_count,
        if m.hidden_rows > 0 {
            format!(", {} more rows not shown", m.hidden_rows)
        } else {
            String::new()
        }
    );
    let mut card = v_flex()
        .id(gpui::SharedString::from(format!("draw-table-{key}")))
        .debug_selector(move || selector.clone())
        .role(Role::Group)
        .aria_label(aria)
        .w_full()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .px_3()
        .py_2()
        .gap(px(theme.space_1));

    if let Some(title) = &m.title {
        card = card.child(
            div()
                .w_full()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child(title.clone()),
        );
    }

    let header_cells: Vec<gpui::AnyElement> = m
        .columns
        .iter()
        .map(|c| cell_el(c, false, true, theme))
        .collect();
    card = card.child(
        h_flex()
            .w_full()
            .gap(px(theme.space_2))
            .py_1()
            .px_1()
            .bg(t.surface_raised)
            .children(header_cells),
    );

    for row in &m.rows {
        let cells: Vec<gpui::AnyElement> = row
            .iter()
            .map(|c| cell_el(&c.text, c.is_numeric, false, theme))
            .collect();
        card = card.child(
            h_flex()
                .w_full()
                .gap(px(theme.space_2))
                .py_1()
                .px_1()
                .border_1()
                .border_color(t.border)
                .children(cells),
        );
    }

    if m.hidden_rows > 0 {
        card = card.child(
            div()
                .text_size(px(crate::views::chat_typography::tool_detail_px()))
                .text_color(t.text_secondary)
                .child(format!(
                    "... {} more rows (expand row to show all {})",
                    m.hidden_rows, m.row_count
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
