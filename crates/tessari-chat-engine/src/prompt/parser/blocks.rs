//! Parsers for MAIN PROMPT (item 5), SCENE BOXES (item 7) and SERIES ANCHOR (item 9).

use crate::error::{Error, Result};

use super::fields::{after_colon_first_line, body_text, code_block};
use crate::prompt::anchor::AnchorMode;

const REQUIRED_PREFIXES: [&str; 5] = [
    "SUBJECT:",
    "OUTFIT & ACCESSORIES:",
    "LOCATION & PROPS:",
    "LIGHTING:",
    "STYLE & REALISM:",
];

pub(super) fn parse_main_prompt(chunk: &str) -> Result<String> {
    let main = body_text(chunk);
    if main.is_empty() {
        return Err(Error::validation("MAIN PROMPT block must not be empty"));
    }
    let low = main.to_lowercase();
    if low.contains("negative prompt") || low.contains("negative:") {
        return Err(Error::validation(
            "negative prompt must not be pasted inside MAIN PROMPT (positive prompt)",
        ));
    }
    let mut last_pos = 0_usize;
    for (idx, prefix) in REQUIRED_PREFIXES.iter().enumerate() {
        let pos = main.find(prefix).ok_or_else(|| {
            Error::validation(format!("MAIN PROMPT missing required prefix {prefix}"))
        })?;
        if idx > 0 && pos < last_pos {
            return Err(Error::validation(format!(
                "MAIN PROMPT prefix {prefix} is out of required order"
            )));
        }
        last_pos = pos;
    }
    let subj_pos = main.find("SUBJECT:").unwrap_or(0);
    let framing = main.get(..subj_pos).unwrap_or("").trim();
    if framing.is_empty() {
        return Err(Error::validation(
            "MAIN PROMPT must start with FRAMING first paragraph (block 0) before SUBJECT:",
        ));
    }
    Ok(main)
}

pub(super) fn parse_scene_boxes(chunk: &str) -> Result<Vec<String>> {
    let text = body_text(chunk);
    let mut boxes: Vec<String> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            continue;
        }
        let rest = t.get(digits.len()..).unwrap_or("");
        let Some(after_num) = rest.strip_prefix('.').or_else(|| rest.strip_prefix(')')) else {
            continue;
        };
        let body = after_num.trim();
        let low = body.to_lowercase();
        let empty_markers = ["", "-", "—", "пусто", "(пусто)", "(empty)", "empty"];
        if empty_markers.contains(&low.as_str()) {
            boxes.push(String::new());
        } else {
            boxes.push(body.to_string());
        }
    }
    if boxes.len() > 20 {
        return Err(Error::validation(
            "scene boxes count exceeds maximum 20 boxes",
        ));
    }
    Ok(boxes)
}

pub(super) fn parse_anchor(chunk: &str) -> Result<AnchorMode> {
    let candidate = if let Some(cb) = code_block(chunk).filter(|s| !s.trim().is_empty()) {
        cb.trim().to_string()
    } else {
        let inline = after_colon_first_line(chunk);
        if !inline.is_empty()
            && !inline.contains('(')
            && !inline.to_lowercase().contains("recommendation")
        {
            inline
        } else {
            chunk
                .lines()
                .skip(1)
                .map(str::trim)
                .find(|l| {
                    let l_low = l.to_lowercase();
                    !l.is_empty()
                        && !l.starts_with('`')
                        && !l.starts_with('(')
                        && !l_low.contains("recommendation")
                        && !l_low.contains("рекомендация")
                })
                .unwrap_or("")
                .trim_matches('"')
                .to_string()
        }
    };
    AnchorMode::from_label(&candidate).ok_or_else(|| {
        Error::validation(format!(
            "invalid series anchor '{candidate}': expected Без референса..., Полный кадр... or Портрет..."
        ))
    })
}
