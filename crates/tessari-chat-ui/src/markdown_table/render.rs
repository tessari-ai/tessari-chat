//! GPUI rendering of markdown segments with styled GFM pipe tables (C14).
//!
//! Uses semantic `Theme` tokens only: `radius_card` rounded outer border with
//! `t.border` hairline dividers, `t.surface_raised` body and `t.surface_hover`
//! semibold header, column alignment via flex justification.

use gpui::{
    px, AnyElement, Div, FontWeight, Hsla, InteractiveElement, IntoElement, ParentElement, Pixels,
    SharedString, Stateful, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::column_width::ColumnWidthSpec;
use super::parser::{parse_markdown_segments, ColumnAlign, MarkdownSegment, PipeTable};
use crate::theme::{Theme, ThemeColors};

/// Per-cell visual and alignment settings shared by header and body cells.
#[derive(Clone, Copy)]
struct CellStyle {
    align: ColumnAlign,
    width: ColumnWidthSpec,
    text_color: Hsla,
    weight: Option<FontWeight>,
    border_right: bool,
    border_color: Hsla,
}

/// Renders assistant markdown content into selectable text runs and styled tables.
pub(crate) fn render_markdown_text(
    content: &str,
    text_size: Pixels,
    theme: &Theme,
    table_key: &str,
) -> AnyElement {
    let segments = parse_markdown_segments(content);
    if !segments
        .iter()
        .any(|s| matches!(s, MarkdownSegment::Table(_)))
    {
        return crate::selectable_text::selectable_plain_text(
            content.to_string(),
            theme.colors.text_primary,
        )
        .id(SharedString::from(format!("msg-text-{table_key}")))
        .into_any_element();
    }

    let t = theme.colors;
    let mut col = v_flex().w_full().gap(px(theme.space_2));
    for (idx, seg) in segments.into_iter().enumerate() {
        match seg {
            MarkdownSegment::Text(txt) => {
                let clean = txt.trim_matches('\n');
                if !clean.trim().is_empty() {
                    col = col.child(
                        gpui::div().w_full().child(
                            crate::selectable_text::selectable_plain_text(
                                clean.to_string(),
                                t.text_primary,
                            )
                            .id(SharedString::from(format!("msg-text-{table_key}-seg{idx}"))),
                        ),
                    );
                }
            }
            MarkdownSegment::Table(table) => {
                col = col.child(render_table(
                    &table,
                    text_size,
                    t,
                    theme.radius_card,
                    table_key,
                ));
            }
        }
    }
    col.into_any_element()
}

fn apply_align(cell: Stateful<Div>, align: ColumnAlign) -> Stateful<Div> {
    match align {
        ColumnAlign::Left => cell.justify_start(),
        ColumnAlign::Center => cell.justify_center(),
        ColumnAlign::Right => cell.justify_end(),
    }
}

fn build_cell(id_str: String, selector: String, style: CellStyle, text: String) -> Stateful<Div> {
    let mut cell = h_flex()
        .id(SharedString::from(id_str))
        .debug_selector(move || selector);
    if let Some(w) = style.width.fixed_px {
        cell = cell.w(px(w)).flex_grow(0.0).min_w(px(36.0));
    } else {
        cell = cell.flex_1().min_w_0().flex_grow(style.width.grow_weight);
    }
    cell = cell.px_3().py_2().text_color(style.text_color);
    if style.border_right {
        cell = cell.border_r_1().border_color(style.border_color);
    }
    if let Some(w) = style.weight {
        cell = cell.font_weight(w);
    }
    apply_align(cell, style.align).child(crate::selectable_text::selectable_plain_text(
        text,
        style.text_color,
    ))
}

fn render_table(
    table: &PipeTable,
    text_size: Pixels,
    t: ThemeColors,
    radius: f32,
    table_key: &str,
) -> Stateful<Div> {
    let outer_key = table_key.to_string();
    let n_cols = table.headers.len();
    let col_widths = super::column_width::column_width_specs(table, f32::from(text_size));
    let mut root = v_flex()
        .id(SharedString::from(format!("md-table-{table_key}")))
        .debug_selector(move || format!("md-table-{outer_key}"))
        .w_full()
        .rounded(px(radius))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .text_size(text_size)
        .text_color(t.text_primary);

    let mut header_row = h_flex()
        .id(SharedString::from(format!("md-table-hrow-{table_key}")))
        .w_full()
        .bg(t.surface_hover)
        .border_b_1()
        .border_color(t.border);
    let mut header_cells = Vec::with_capacity(n_cols);
    for (col, h) in table.headers.iter().enumerate() {
        header_cells.push(build_cell(
            format!("md-th-{table_key}-{col}"),
            format!("md-table-header-{table_key}-{col}"),
            CellStyle {
                align: table
                    .alignments
                    .get(col)
                    .copied()
                    .unwrap_or(ColumnAlign::Left),
                width: col_widths.get(col).copied().unwrap_or(ColumnWidthSpec {
                    fixed_px: None,
                    grow_weight: 1.0,
                }),
                text_color: t.text_primary,
                weight: Some(FontWeight::SEMIBOLD),
                border_right: col + 1 < n_cols,
                border_color: t.border,
            },
            h.clone(),
        ));
    }
    header_row = header_row.children(header_cells);
    root = root.child(header_row);

    let row_count = table.rows.len();
    for (r_idx, row) in table.rows.iter().enumerate() {
        let mut row_el = h_flex()
            .id(SharedString::from(format!(
                "md-table-brow-{table_key}-{r_idx}"
            )))
            .w_full();
        if r_idx + 1 < row_count {
            row_el = row_el.border_b_1().border_color(t.border);
        }
        let mut cells = Vec::with_capacity(n_cols);
        for col in 0..n_cols {
            let val = row.get(col).cloned().unwrap_or_default();
            cells.push(build_cell(
                format!("md-td-{table_key}-{r_idx}-{col}"),
                format!("md-table-row-{table_key}-{r_idx}-{col}"),
                CellStyle {
                    align: table
                        .alignments
                        .get(col)
                        .copied()
                        .unwrap_or(ColumnAlign::Left),
                    width: col_widths.get(col).copied().unwrap_or(ColumnWidthSpec {
                        fixed_px: None,
                        grow_weight: 1.0,
                    }),
                    text_color: t.text_primary,
                    weight: None,
                    border_right: col + 1 < n_cols,
                    border_color: t.border,
                },
                val,
            ));
        }
        root = root.child(row_el.children(cells));
    }

    root
}
