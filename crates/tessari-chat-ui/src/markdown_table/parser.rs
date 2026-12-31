//! GFM pipe-table block parser (GFM spec 0.29 §4.10 and micromark ABNF).
//!
//! Rules cited in `.bgv/projects/tessari-chat/research/2026-12-31-markdown-table-streaming-notes.md`:
//! - optional outer `|`, spaces trimmed, header cell count == delimiter cell count;
//! - delimiter cell `[":"] 1*"-" [":"]` (`---`, `:---`, `---:`, `:---:`, single `-` allowed);
//! - `\|` and `\\` are the only escapes consumed in cells (including inside backticks, Example 200);
//! - table breaks at first blank line or block start (`>`, `#` heading, code fence);
//! - streaming: delimiter line must be newline-terminated to form a table head;
//!   fenced code lines are never inspected as tables and stay byte-for-byte verbatim.

/// Column alignment derived from delimiter-row colons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnAlign {
    Left,
    Center,
    Right,
}

/// Parsed GFM pipe table with header, per-column alignment and normalized rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PipeTable {
    pub headers: Vec<String>,
    pub alignments: Vec<ColumnAlign>,
    pub rows: Vec<Vec<String>>,
}

/// A consecutive run of non-table text or one parsed pipe table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MarkdownSegment {
    Text(String),
    Table(PipeTable),
}

/// Byte offsets of unescaped delimiter pipes (`\|` and `\\` consume the backslash).
fn delimiter_positions(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c == '\\' {
            if let Some(&(_, next_c)) = chars.peek() {
                if next_c == '\\' || next_c == '|' {
                    chars.next();
                    continue;
                }
            }
            continue;
        }
        if c == '|' {
            out.push(i);
        }
    }
    out
}

/// Decodes only `\|` -> `|` and `\\` -> `\` inside one table cell (micromark ABNF).
fn unescape_cell(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next_c) = chars.peek() {
                if next_c == '|' || next_c == '\\' {
                    chars.next();
                    out.push(next_c);
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

/// Splits one GFM row line into trimmed, pipe-unescaped cells.
fn split_row(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    let body = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let mut delims = delimiter_positions(body);
    let right_trimmed_len = body.trim_end().len();
    let mut slice_end = body.len();
    if let Some(&last_pos) = delims.last() {
        if last_pos + 1 == right_trimmed_len {
            delims.pop();
            slice_end = last_pos;
        }
    }
    let mut cells = Vec::with_capacity(delims.len() + 1);
    let mut start = 0usize;
    for pos in delims {
        if pos >= start && pos <= slice_end {
            cells.push(unescape_cell(body[start..pos].trim()));
            start = pos + 1;
        }
    }
    if start <= slice_end {
        cells.push(unescape_cell(body[start..slice_end].trim()));
    }
    cells
}

fn parse_alignment(cell: &str) -> Option<ColumnAlign> {
    let c = cell.trim();
    let (c, left) = match c.strip_prefix(':') {
        Some(rest) => (rest, true),
        None => (c, false),
    };
    let (c, right) = match c.strip_suffix(':') {
        Some(rest) => (rest, true),
        None => (c, false),
    };
    if c.is_empty() || !c.bytes().all(|b| b == b'-') {
        return None;
    }
    Some(match (left, right) {
        (true, true) => ColumnAlign::Center,
        (true, false) => ColumnAlign::Left,
        (false, true) => ColumnAlign::Right,
        (false, false) => ColumnAlign::Left,
    })
}

/// Returns `(char, run_len)` if line starts a fenced code block (``` or ~~~).
fn fence_open(line: &str) -> Option<(char, usize)> {
    let t = line.trim_start();
    for ch in ['`', '~'] {
        let count = t.chars().take_while(|&c| c == ch).count();
        if count >= 3 {
            return Some((ch, count));
        }
    }
    None
}

fn fence_close(line: &str, ch: char, open_len: usize) -> bool {
    let t = line.trim_start();
    let run = t.chars().take_while(|&c| c == ch).count();
    run >= open_len && t[run..].trim().is_empty()
}

/// Block-level start that interrupts an open table body (GFM Example 201).
fn breaks_table_body(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with('>') || t.starts_with('#') || fence_open(t).is_some()
}

fn try_parse_table_at(lines: &[&str], has_nl: &[bool], i: usize) -> Option<(PipeTable, usize)> {
    if i + 1 >= lines.len() || !has_nl[i + 1] {
        return None;
    }
    if delimiter_positions(lines[i]).is_empty() {
        // Header without a pipe would collide with setext headings (`Title\n---`).
        return None;
    }
    let headers = split_row(lines[i]);
    if headers.is_empty() {
        return None;
    }
    let delim_cells = split_row(lines[i + 1]);
    if delim_cells.len() != headers.len() {
        return None;
    }
    let mut alignments = Vec::with_capacity(delim_cells.len());
    for c in &delim_cells {
        alignments.push(parse_alignment(c)?);
    }

    let n_cols = headers.len();
    let mut rows = Vec::new();
    let mut j = i + 2;
    while j < lines.len() {
        let t = lines[j].trim();
        if t.is_empty() || breaks_table_body(lines[j]) {
            break;
        }
        let mut cells = split_row(lines[j]);
        cells.truncate(n_cols);
        while cells.len() < n_cols {
            cells.push(String::new());
        }
        rows.push(cells);
        j += 1;
    }

    Some((
        PipeTable {
            headers,
            alignments,
            rows,
        },
        j,
    ))
}

/// Splits markdown text into verbatim text runs and GFM pipe tables.
pub(crate) fn parse_markdown_segments(text: &str) -> Vec<MarkdownSegment> {
    if text.is_empty() {
        return Vec::new();
    }
    let parts: Vec<&str> = text.split_inclusive('\n').collect();
    let mut lines: Vec<&str> = Vec::with_capacity(parts.len());
    let mut has_nl: Vec<bool> = Vec::with_capacity(parts.len());
    for p in &parts {
        match p.strip_suffix('\n') {
            Some(body) => {
                lines.push(body.strip_suffix('\r').unwrap_or(body));
                has_nl.push(true);
            }
            None => {
                lines.push(p);
                has_nl.push(false);
            }
        }
    }

    let mut out = Vec::new();
    let mut text_buf = String::new();
    let mut in_fence: Option<(char, usize)> = None;
    let mut i = 0usize;

    while i < parts.len() {
        if let Some((ch, open_len)) = in_fence {
            text_buf.push_str(parts[i]);
            if fence_close(lines[i], ch, open_len) {
                in_fence = None;
            }
            i += 1;
            continue;
        }
        if let Some((ch, len)) = fence_open(lines[i]) {
            in_fence = Some((ch, len));
            text_buf.push_str(parts[i]);
            i += 1;
            continue;
        }
        if let Some((table, next_i)) = try_parse_table_at(&lines, &has_nl, i) {
            if !text_buf.is_empty() {
                out.push(MarkdownSegment::Text(std::mem::take(&mut text_buf)));
            }
            out.push(MarkdownSegment::Table(table));
            i = next_i;
            continue;
        }
        text_buf.push_str(parts[i]);
        i += 1;
    }

    if !text_buf.is_empty() {
        out.push(MarkdownSegment::Text(text_buf));
    }
    out
}
