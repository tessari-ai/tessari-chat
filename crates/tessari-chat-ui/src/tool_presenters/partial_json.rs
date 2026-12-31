//! Pure escape-safe string-field extractor for complete and streaming-partial JSON (C07, C13).
//!
//! Never panics on any input prefix: incomplete trailing `\`, incomplete `\uXXXX` or a high
//! surrogate waiting for its low surrogate pair are held back cleanly until more bytes arrive.

struct Cursor<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, pos: 0 }
    }

    fn peek(&self) -> Option<char> {
        self.s.get(self.pos..)?.chars().next()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.next();
            } else {
                break;
            }
        }
    }

    fn read_hex4(&mut self) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..4 {
            v = v.checked_mul(16)?.checked_add(self.next()?.to_digit(16)?)?;
        }
        Some(v)
    }

    /// Reads a quoted string at cursor (`"`). Returns decoded `(text, closed_by_quote)`.
    /// `cap_bytes` bounds retained output memory by keeping the trailing window.
    fn read_quoted(&mut self, cap_bytes: Option<usize>) -> (String, bool) {
        let mut buf = String::new();
        if self.peek() == Some('"') {
            self.next();
        }
        loop {
            let Some(c) = self.next() else {
                return (buf, false);
            };
            match c {
                '"' => return (buf, true),
                '\\' => {
                    let Some(esc) = self.next() else {
                        return (buf, false);
                    };
                    match esc {
                        '"' => buf.push('"'),
                        '\\' => buf.push('\\'),
                        '/' => buf.push('/'),
                        'n' => buf.push('\n'),
                        'r' => buf.push('\r'),
                        't' => buf.push('\t'),
                        'b' => buf.push('\u{0008}'),
                        'f' => buf.push('\u{000C}'),
                        'u' => {
                            let Some(hi) = self.read_hex4() else {
                                return (buf, false);
                            };
                            if (0xD800..=0xDBFF).contains(&hi) {
                                if !self.push_high_surrogate(hi, &mut buf) {
                                    return (buf, false);
                                }
                            } else if (0xDC00..=0xDFFF).contains(&hi) {
                                buf.push('\u{FFFD}');
                            } else if let Some(ch) = char::from_u32(hi) {
                                buf.push(ch);
                            }
                        }
                        other => buf.push(other),
                    }
                }
                other => buf.push(other),
            }
            if let Some(cap) = cap_bytes {
                if buf.len() > cap {
                    let target = cap / 2;
                    let mut cut = buf.len().saturating_sub(target);
                    while cut < buf.len() && !buf.is_char_boundary(cut) {
                        cut += 1;
                    }
                    buf.drain(..cut);
                }
            }
        }
    }

    /// Returns false iff buffer ends inside an incomplete surrogate pair and decoding must pause.
    fn push_high_surrogate(&mut self, hi: u32, buf: &mut String) -> bool {
        let save = self.pos;
        let rest = self.s.get(save..).unwrap_or("");
        if rest.starts_with("\\u") {
            self.next();
            self.next();
            match self.read_hex4() {
                Some(lo) if (0xDC00..=0xDFFF).contains(&lo) => {
                    let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                    buf.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                }
                None => {
                    self.pos = save;
                    return false;
                }
                Some(_) => {
                    self.pos = save;
                    buf.push('\u{FFFD}');
                }
            }
        } else if !rest.is_empty() && "\\u".starts_with(rest) {
            return false;
        } else {
            buf.push('\u{FFFD}');
        }
        true
    }

    fn skip_value(&mut self) {
        self.skip_ws();
        let mut depth = 0usize;
        let start = self.pos;
        while let Some(c) = self.peek() {
            if depth == 0 && (c == ',' || c == '}') {
                break;
            }
            if c == '"' {
                self.read_quoted(Some(128));
                continue;
            }
            self.next();
            match c {
                '{' | '[' => depth += 1,
                '}' | ']' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        if self.pos == start {
            self.next();
        }
    }
}

fn extract_partial_inner(raw: &str, key: &str, cap_bytes: usize) -> Option<String> {
    let mut cur = Cursor::new(raw);
    loop {
        cur.skip_ws();
        match cur.peek() {
            None => return None,
            Some('"') => {
                let (k, closed) = cur.read_quoted(Some(512));
                if !closed {
                    return None;
                }
                cur.skip_ws();
                if cur.next() != Some(':') {
                    cur.skip_value();
                    continue;
                }
                cur.skip_ws();
                if k == key {
                    if cur.peek() != Some('"') {
                        return None;
                    }
                    let (val, _closed) = cur.read_quoted(Some(cap_bytes));
                    return Some(val);
                }
                cur.skip_value();
            }
            _ => {
                cur.next();
            }
        }
    }
}

/// Extracts string field `key` from complete or partial JSON, keeping at most the
/// trailing `cap_bytes` of decoded text (bounded memory for large streamed files).
pub(crate) fn extract_json_string(raw: &str, key: &str, cap_bytes: usize) -> Option<String> {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) {
        return v
            .get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
    }
    extract_partial_inner(raw, key, cap_bytes)
}
