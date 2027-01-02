//! Pure ANSI/VT100 screen buffer model for terminal pane.

use std::collections::VecDeque;

/// Styled span tuple `(text, fg_code, bg_code, bold)`.
pub(crate) type StyledSpan = (String, Option<u8>, Option<u8>, bool);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cell {
    ch: char,
    fg: Option<u8>,
    bg: Option<u8>,
    bold: bool,
}

impl Cell {
    fn blank() -> Self {
        Self {
            ch: ' ',
            fg: None,
            bg: None,
            bold: false,
        }
    }
}
fn cup_coords(params: &str) -> (usize, usize) {
    let mut it = params
        .split(';')
        .map(|p| p.parse::<usize>().unwrap_or(1).max(1).saturating_sub(1));
    let r = it.next().unwrap_or(0);
    let c = it.next().unwrap_or(0);
    (r, c)
}

/// Bounded screen grid with scrollback and streaming CSI/UTF-8 state.
#[derive(Default)]
pub(crate) struct AnsiScreen {
    cols: usize,
    rows: usize,
    grid: Vec<Vec<Cell>>,
    scrollback: VecDeque<Vec<Cell>>,
    crow: usize,
    ccol: usize,
    fg: Option<u8>,
    bg: Option<u8>,
    bold: bool,
    inbuf: Vec<u8>,
}

impl AnsiScreen {
    pub(crate) fn new(cols: usize, rows: usize) -> Self {
        let c = cols.max(1);
        let r = rows.max(1);
        let grid = vec![vec![Cell::blank(); c]; r];
        Self {
            cols: c,
            rows: r,
            grid,
            ..Self::default()
        }
    }
    fn blank_row(&self) -> Vec<Cell> {
        vec![Cell::blank(); self.cols]
    }
    fn lf(&mut self) {
        if self.crow.saturating_add(1) >= self.rows {
            let top = self.grid.remove(0);
            self.scrollback.push_back(top);
            while self.scrollback.len() > 500 {
                self.scrollback.pop_front();
            }
            let row = self.blank_row();
            self.grid.push(row);
        } else {
            self.crow = self.crow.saturating_add(1);
        }
    }
    fn reset_style(&mut self) {
        self.fg = None;
        self.bg = None;
        self.bold = false;
    }
    fn put_char(&mut self, ch: char) {
        if self.crow < self.rows && self.ccol < self.cols {
            let mut cell = Cell::blank();
            cell.ch = ch;
            cell.fg = self.fg;
            cell.bg = self.bg;
            cell.bold = self.bold;
            self.grid[self.crow][self.ccol] = cell;
        }
        self.ccol = self.ccol.saturating_add(1);
        if self.ccol >= self.cols {
            self.ccol = 0;
            self.lf();
        }
    }
    fn sgr(&mut self, params: &str) {
        let codes: Vec<u32> = if params.trim().is_empty() {
            vec![0]
        } else {
            params
                .split(';')
                .map(|p| p.parse::<u32>().unwrap_or(0))
                .collect()
        };
        for code in codes {
            match code {
                0 => self.reset_style(),
                1 => self.bold = true,
                22 => self.bold = false,
                39 => self.fg = None,
                49 => self.bg = None,
                30..=37 | 90..=97 => self.fg = u8::try_from(code).ok(),
                40..=47 | 100..=107 => self.bg = u8::try_from(code).ok(),
                _ => {}
            }
        }
    }
    fn csi(&mut self, params: &str, final_byte: u8) {
        let first = params
            .split(';')
            .next()
            .and_then(|p| p.parse::<usize>().ok())
            .unwrap_or(0)
            .max(1);
        let max_r = self.rows.saturating_sub(1);
        let max_c = self.cols.saturating_sub(1);
        match final_byte {
            b'm' => self.sgr(params),
            b'A' => self.crow = self.crow.saturating_sub(first),
            b'B' => self.crow = self.crow.saturating_add(first).min(max_r),
            b'C' => self.ccol = self.ccol.saturating_add(first).min(max_c),
            b'D' => self.ccol = self.ccol.saturating_sub(first),
            b'H' | b'f' => {
                let (r, c) = cup_coords(params);
                self.crow = r.min(max_r);
                self.ccol = c.min(max_c);
            }
            b'K' => {
                if self.crow < self.rows {
                    for cell in self.grid[self.crow].iter_mut().skip(self.ccol) {
                        *cell = Cell::blank();
                    }
                }
            }
            b'J' => self.clear(),
            _ => {}
        }
    }
    fn osc_skip(&self, start: usize, n: usize) -> Option<usize> {
        let mut j = start.saturating_add(2);
        while j < n {
            if self.inbuf[j] == 0x07 {
                return Some(j.saturating_add(1));
            }
            if self.inbuf[j] == 0x1b && j.saturating_add(1) < n && self.inbuf[j + 1] == b'\\' {
                return Some(j.saturating_add(2));
            }
            j = j.saturating_add(1);
        }
        None
    }
    pub(crate) fn feed(&mut self, bytes: &[u8]) {
        self.inbuf.extend_from_slice(bytes);
        let n = self.inbuf.len();
        let mut i = 0usize;
        while i < n {
            let b = self.inbuf[i];
            if b == 0x1b {
                if i + 1 >= n {
                    break;
                }
                let next = self.inbuf[i + 1];
                if next == b'[' {
                    let mut j = i.saturating_add(2);
                    while j < n && (0x20..=0x3f).contains(&self.inbuf[j]) {
                        j = j.saturating_add(1);
                    }
                    if j >= n {
                        break;
                    }
                    let fb = self.inbuf[j];
                    let params = std::str::from_utf8(&self.inbuf[i + 2..j])
                        .unwrap_or("")
                        .to_string();
                    self.csi(&params, fb);
                    i = j.saturating_add(1);
                    continue;
                }
                if next == b']' {
                    let Some(end) = self.osc_skip(i, n) else {
                        break;
                    };
                    i = end;
                    continue;
                }
                if next == b'c' {
                    self.clear();
                }
                i = i.saturating_add(2);
                continue;
            }
            if b < 0x20 || b == 0x7f {
                match b {
                    b'\n' => self.lf(),
                    b'\r' => self.ccol = 0,
                    0x08 => self.ccol = self.ccol.saturating_sub(1),
                    b'\t' => {
                        let next_tab = ((self.ccol / 8).saturating_add(1)) * 8;
                        self.ccol = next_tab.min(self.cols.saturating_sub(1));
                    }
                    _ => {}
                }
                i = i.saturating_add(1);
                continue;
            }
            match std::str::from_utf8(&self.inbuf[i..n]) {
                Ok(s) => {
                    let Some(ch) = s.chars().next() else { break };
                    self.put_char(ch);
                    i = i.saturating_add(ch.len_utf8());
                }
                Err(e) => {
                    let vu = e.valid_up_to();
                    if vu > 0 {
                        if let Ok(prefix) =
                            std::str::from_utf8(&self.inbuf[i..i.saturating_add(vu)])
                        {
                            if let Some(ch) = prefix.chars().next() {
                                self.put_char(ch);
                                i = i.saturating_add(ch.len_utf8());
                                continue;
                            }
                        }
                    }
                    match e.error_len() {
                        Some(k) => i = i.saturating_add(k.max(1)),
                        None => break,
                    }
                }
            }
        }
        if i > 0 {
            self.inbuf.drain(..i);
        }
        if self.inbuf.len() > 64 {
            self.inbuf.clear();
        }
    }
    pub(crate) fn clear(&mut self) {
        for row in self.grid.iter_mut() {
            for c in row.iter_mut() {
                *c = Cell::blank();
            }
        }
        self.crow = 0;
        self.ccol = 0;
        self.inbuf.clear();
    }
    pub(crate) fn plain_text(&self) -> String {
        let mut lines: Vec<String> = self
            .grid
            .iter()
            .map(|row| {
                let s: String = row.iter().map(|c| c.ch).collect();
                s.trim_end().to_string()
            })
            .collect();
        while lines.last().is_some_and(|l| l.is_empty()) {
            lines.pop();
        }
        lines.join("\n")
    }
    pub(crate) fn styled_lines(&self) -> Vec<Vec<StyledSpan>> {
        let mut out = Vec::with_capacity(self.grid.len());
        for row in &self.grid {
            let mut spans: Vec<StyledSpan> = Vec::new();
            for cell in row {
                if let Some(last) = spans.last_mut() {
                    if last.1 == cell.fg && last.2 == cell.bg && last.3 == cell.bold {
                        last.0.push(cell.ch);
                        continue;
                    }
                }
                spans.push((cell.ch.to_string(), cell.fg, cell.bg, cell.bold));
            }
            while spans.last().is_some_and(|s| s.0.trim_end().is_empty()) {
                spans.pop();
            }
            out.push(spans);
        }
        out
    }
    #[cfg(test)]
    pub(crate) fn scrollback_len(&self) -> usize {
        self.scrollback.len()
    }
}
