//! Pure syntax tokenizer for code viewer (lossless span concatenation).

use gpui::Hsla;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntaxKind {
    Plain,
    Keyword,
    String,
    Number,
    Comment,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxSpan {
    pub text: String,
    pub kind: SyntaxKind,
}

pub fn lang_for_ext(ext: &str) -> &'static str {
    match ext {
        "rs" => "rust",
        "py" => "python",
        "md" => "markdown",
        _ => "text",
    }
}

fn is_keyword(lang: &str, word: &str) -> bool {
    const RUST_KW: &[&str] = &[
        "pub", "fn", "let", "mut", "use", "struct", "enum", "impl", "trait", "return", "if",
        "else", "for", "in", "while", "loop", "async", "await", "match", "const", "static", "mod",
        "crate", "self", "Self", "where", "type", "move", "ref", "as",
    ];
    const PY_KW: &[&str] = &[
        "def", "class", "return", "if", "else", "elif", "for", "in", "while", "import", "from",
        "as", "with", "async", "await", "pass", "True", "False", "None", "lambda",
    ];
    match lang {
        "rust" => RUST_KW.contains(&word),
        "python" => PY_KW.contains(&word),
        _ => false,
    }
}

fn push_span(
    out: &mut Vec<SyntaxSpan>,
    chars: &[char],
    start: usize,
    end: usize,
    kind: SyntaxKind,
) {
    if end <= start {
        return;
    }
    let text: String = chars[start..end].iter().collect();
    if kind == SyntaxKind::Plain {
        if let Some(last) = out.last_mut() {
            if last.kind == SyntaxKind::Plain {
                last.text.push_str(&text);
                return;
            }
        }
    }
    out.push(SyntaxSpan { text, kind });
}

pub fn highlight_line(line: &str, lang: &str) -> Vec<SyntaxSpan> {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut out: Vec<SyntaxSpan> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        if (lang == "python" && c == '#')
            || (lang == "rust" && c == '/' && i + 1 < n && chars[i + 1] == '/')
        {
            push_span(&mut out, &chars, i, n, SyntaxKind::Comment);
            break;
        }
        if lang == "markdown" && i == 0 && c == '#' {
            let start = i;
            while i < n && chars[i] == '#' {
                i += 1;
            }
            push_span(&mut out, &chars, start, i, SyntaxKind::Keyword);
            continue;
        }
        if c == '"' {
            let start = i;
            i += 1;
            while i < n {
                if chars[i] == '\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                i += 1;
                if chars[i - 1] == '"' {
                    break;
                }
            }
            push_span(&mut out, &chars, start, i.min(n), SyntaxKind::String);
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '.') {
                i += 1;
            }
            push_span(&mut out, &chars, start, i, SyntaxKind::Number);
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < n && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let kind = if is_keyword(lang, &word) {
                SyntaxKind::Keyword
            } else {
                SyntaxKind::Plain
            };
            push_span(&mut out, &chars, start, i, kind);
            continue;
        }
        push_span(&mut out, &chars, i, i + 1, SyntaxKind::Plain);
        i += 1;
    }
    out
}

pub fn span_color(kind: SyntaxKind, theme: &crate::theme::Theme) -> Hsla {
    match kind {
        SyntaxKind::Plain => theme.colors.text_primary,
        SyntaxKind::Keyword => theme.colors.accent,
        SyntaxKind::String => theme.colors.success,
        SyntaxKind::Number => theme.colors.warning,
        SyntaxKind::Comment => theme.colors.text_secondary,
    }
}
