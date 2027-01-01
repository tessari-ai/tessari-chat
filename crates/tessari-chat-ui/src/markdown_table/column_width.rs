//! Content-aware adaptive column width specs for markdown pipe tables (`U9`).

use super::parser::{ColumnAlign, PipeTable};

const SAMPLE_ROWS: usize = 200;

/// Layout spec for one table column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ColumnWidthSpec {
    /// `Some(px)` = compact fixed target width with `flex_grow(0.0)`; `None` = flexible text column.
    pub fixed_px: Option<f32>,
    /// Relative flex grow share for flexible text columns.
    pub grow_weight: f32,
}

fn display_chars(s: &str) -> usize {
    s.chars().filter(|c| *c != '`' && *c != '*').count().min(80)
}

fn looks_numeric_cell(raw: &str) -> bool {
    let s = raw.trim();
    if s.is_empty() || s.chars().count() > 24 {
        return false;
    }
    if !s.chars().any(|c| c.is_ascii_digit()) {
        return false;
    }
    s.chars().all(|c| {
        c.is_ascii_digit()
            || matches!(
                c,
                '.' | ','
                    | '/'
                    | ':'
                    | '%'
                    | '~'
                    | '+'
                    | '-'
                    | ' '
                    | 'm'
                    | 's'
                    | 'k'
                    | 'K'
                    | 'M'
                    | 'B'
                    | '$'
            )
    })
}

/// Computes adaptive column specs: numeric and short status/tag/index columns stay compact
/// (`flex_grow = 0`), while flexible prose columns share the remaining width proportionally.
pub(crate) fn column_width_specs(table: &PipeTable, font_px: f32) -> Vec<ColumnWidthSpec> {
    let char_w = font_px.max(10.0) * 0.62;
    (0..table.headers.len())
        .map(|col| {
            let header_chars = table.headers.get(col).map_or(0, |h| display_chars(h));
            let mut max_chars = header_chars.min(40);
            let mut non_empty = 0usize;
            let mut numeric_count = 0usize;
            for row in table.rows.iter().take(SAMPLE_ROWS) {
                let val = row.get(col).map_or("", String::as_str);
                if !val.trim().is_empty() {
                    non_empty = non_empty.saturating_add(1);
                    if looks_numeric_cell(val) {
                        numeric_count = numeric_count.saturating_add(1);
                    }
                }
                max_chars = max_chars.max(display_chars(val));
            }
            let align_right_short = table
                .alignments
                .get(col)
                .copied()
                .is_some_and(|a| matches!(a, ColumnAlign::Right))
                && max_chars <= 24;
            let mostly_numeric =
                non_empty > 0 && numeric_count.saturating_mul(5) >= non_empty.saturating_mul(4);
            let is_numeric = mostly_numeric || align_right_short;
            let is_compact_tag = !is_numeric && max_chars <= 14;
            let chars_f32 = f32::from(u16::try_from(max_chars).unwrap_or(24));

            if is_numeric {
                ColumnWidthSpec {
                    fixed_px: Some((chars_f32 * char_w + 28.0).clamp(44.0, 180.0)),
                    grow_weight: 0.0,
                }
            } else if is_compact_tag {
                ColumnWidthSpec {
                    fixed_px: Some((chars_f32 * char_w + 28.0).clamp(48.0, 140.0)),
                    grow_weight: 0.0,
                }
            } else {
                let w = max_chars.clamp(12, 60);
                ColumnWidthSpec {
                    fixed_px: None,
                    grow_weight: f32::from(u16::try_from(w).unwrap_or(24)),
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markdown_table::parser::ColumnAlign;

    #[test]
    fn p1f_column_widths_shrink_hash_and_status_columns_not_prose() {
        let rows: Vec<Vec<String>> = (1..=24)
            .map(|i| {
                vec![
                    i.to_string(),
                    format!("Пункт проверки номер {i} с развёрнутым описанием правила и действия"),
                    "[x]".to_string(),
                    format!("Доказательство {i}: полный путь к файлу и вывод проверки с деталями"),
                ]
            })
            .collect();
        let t = PipeTable {
            headers: vec![
                "#".into(),
                "Пункт проверки".into(),
                "Статус".into(),
                "Доказательство".into(),
            ],
            alignments: vec![ColumnAlign::Left; 4],
            rows,
        };
        let specs = column_width_specs(&t, 14.0);
        assert_eq!(specs.len(), 4);
        let w0 = specs[0]
            .fixed_px
            .expect("hash col must be fixed compact width, not flex");
        assert!(w0 <= 70.0, "hash column width {w0} must be <=70px");
        let w2 = specs[2]
            .fixed_px
            .expect("status col must be fixed compact width");
        assert!(w2 <= 100.0, "status column width {w2} must be <=100px");
        assert!(specs[1].fixed_px.is_none(), "prose column 1 stays flexible");
        assert!(specs[3].fixed_px.is_none(), "prose column 3 stays flexible");
        assert!(
            specs[1].grow_weight >= 10.0 && specs[3].grow_weight >= specs[1].grow_weight - 0.01
        );
    }

    #[test]
    fn p1f_numeric_column_never_wide_even_for_long_numbers() {
        let t = PipeTable {
            headers: vec!["Amount".into(), "Description".into()],
            alignments: vec![ColumnAlign::Right, ColumnAlign::Left],
            rows: vec![
                vec![
                    "12345678901234567890".to_string(),
                    "A long explanation of this numeric entry in prose form".to_string(),
                ],
                vec![
                    "42.5%".to_string(),
                    "Another textual explanation column content".to_string(),
                ],
            ],
        };
        let specs = column_width_specs(&t, 14.0);
        let w0 = specs[0]
            .fixed_px
            .expect("numeric right-aligned col must be compact fixed width");
        assert!(
            (80.0..=180.0).contains(&w0),
            "20-digit numeric col bounded compact width (80..180px), got {w0}"
        );
        assert!(specs[1].fixed_px.is_none());
    }
}
