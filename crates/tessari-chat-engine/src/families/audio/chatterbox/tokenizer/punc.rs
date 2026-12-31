//! Text punctuation normalization before multilingual tokenization.

const PUNC_REPLACEMENTS: [(&str, &str); 12] = [
    ("...", ", "),
    ("…", ", "),
    (":", ","),
    (" - ", ", "),
    (";", ", "),
    ("—", "-"),
    ("–", "-"),
    (" ,", ","),
    ("“", "\""),
    ("”", "\""),
    ("‘", "'"),
    ("’", "'"),
];

const SENTENCE_ENDERS: [char; 10] = ['.', '!', '?', '-', ',', '、', '，', '。', '？', '！'];

/// Normalizes spacing, quotes and uncommon LLM punctuation and ensures a sentence ending.
pub fn punc_norm(text: &str) -> String {
    if text.is_empty() {
        return "You need to add some text for me to talk.".to_string();
    }
    let mut s = text.to_string();
    let mut chars = text.chars();
    if let Some(first) = chars.next() {
        if first.is_lowercase() {
            let upper: String = first.to_uppercase().collect();
            let rest: String = chars.collect();
            s = format!("{upper}{rest}");
        }
    }
    s = s.split_whitespace().collect::<Vec<&str>>().join(" ");
    for (from, to) in PUNC_REPLACEMENTS {
        s = s.replace(from, to);
    }
    s = s.trim_end_matches(' ').to_string();
    let has_end = s
        .chars()
        .next_back()
        .is_some_and(|c| SENTENCE_ENDERS.contains(&c));
    if !has_end {
        s.push('.');
    }
    s
}
