//! Centered-prompt neutralization and composition negative suffixes.

use std::sync::OnceLock;

use regex::Regex;

use super::data;

fn centered_regex() -> Option<&'static Regex> {
    static CELL: OnceLock<Option<Regex>> = OnceLock::new();
    CELL.get_or_init(|| {
        let pat = format!("(?i){}", data::CENTERED_REGEX_PATTERN);
        Regex::new(&pat).ok()
    })
    .as_ref()
}

/// Replace centered-composition phrases with off-center phrasing; returns `(cleaned, was_removed)`.
pub fn neutralize_centered_prompt(text: &str) -> (String, bool) {
    match centered_regex() {
        Some(re) => {
            let removed = re.find_iter(text).next().is_some();
            let cleaned = re
                .replace_all(text, "subject positioned off-center")
                .into_owned();
            (cleaned, removed)
        }
        None => (text.to_string(), false),
    }
}

/// Extra negative prompt terms appended by reference when strict composition is on and `cfg > 1.0`.
pub fn centered_negative_suffix(is_video_edit: bool) -> &'static str {
    if is_video_edit {
        "centered subject, symmetrical centered composition"
    } else {
        "centered subject, symmetrical centered composition, subject looking out of frame"
    }
}
