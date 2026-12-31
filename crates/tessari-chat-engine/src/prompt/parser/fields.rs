//! Chunk extraction and field parsers for Count (item 3) and Settings (item 4).

use crate::error::{Error, Result};

pub(super) fn code_block(chunk: &str) -> Option<String> {
    let mut inside = false;
    let mut opened = false;
    let mut out: Vec<&str> = Vec::new();
    for line in chunk.lines().skip(1) {
        if line.trim_start().starts_with("```") {
            if inside {
                return Some(out.join("\n").trim().to_string());
            }
            inside = true;
            opened = true;
            continue;
        }
        if inside {
            out.push(line);
        }
    }
    if opened {
        Some(out.join("\n").trim().to_string())
    } else {
        None
    }
}

pub(super) fn after_colon_first_line(chunk: &str) -> String {
    chunk
        .lines()
        .next()
        .unwrap_or("")
        .split_once(':')
        .map(|(_, v)| v.trim().to_string())
        .unwrap_or_default()
}

pub(super) fn body_text(chunk: &str) -> String {
    code_block(chunk).unwrap_or_else(|| {
        chunk
            .lines()
            .skip(1)
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string()
    })
}

pub(super) fn parse_count(raw: &str) -> Result<u32> {
    let v = raw.trim();
    let digits: String = v.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return Err(Error::validation("Count must be an integer in 1..=20"));
    }
    let rest = v.get(digits.len()..).unwrap_or("").trim();
    if !rest.is_empty() {
        return Err(Error::validation(
            "Count must be a single integer 1..=20, not a range or trailing text",
        ));
    }
    let n = digits
        .parse::<u32>()
        .map_err(|_| Error::validation("Count integer parse failed"))?;
    if !(1..=20).contains(&n) {
        return Err(Error::validation(format!(
            "Count {n} is outside allowed range 1..=20"
        )));
    }
    Ok(n)
}

fn parse_dims(segment: &str) -> Option<(u32, u32)> {
    for token in segment.split_whitespace() {
        let cleaned: String = token
            .chars()
            .filter(|c| c.is_ascii_digit() || *c == 'x' || *c == 'X' || *c == '×')
            .collect();
        let norm = cleaned.replace(['×', 'X'], "x");
        if let Some((a, b)) = norm.split_once('x') {
            if let (Ok(w), Ok(h)) = (a.parse::<u32>(), b.parse::<u32>()) {
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
        }
    }
    None
}

pub(super) fn parse_settings(chunk: &str) -> Result<(String, u32, u32, String, bool, f64)> {
    let text = code_block(chunk).unwrap_or_else(|| after_colon_first_line(chunk));
    let segs: Vec<&str> = text.split('|').map(str::trim).collect();
    let size_label = segs.first().copied().unwrap_or("").to_string();
    let (w, h) = parse_dims(&size_label).ok_or_else(|| {
        Error::validation(format!(
            "invalid size in Settings '{size_label}': expected W×H multiple of 32"
        ))
    })?;
    if !w.is_multiple_of(32) || !h.is_multiple_of(32) {
        return Err(Error::validation(format!(
            "resolution {w}×{h} must be a multiple of 32"
        )));
    }
    let model_label = segs
        .iter()
        .find(|s| {
            let l = s.to_lowercase();
            l.contains("model") || l.contains("модель")
        })
        .map(|s| {
            s.split_once(':')
                .map_or_else(|| s.trim().to_string(), |(_, v)| v.trim().to_string())
        })
        .unwrap_or_default();
    if model_label.is_empty() {
        return Err(Error::validation(
            "Settings missing model segment after size",
        ));
    }
    let turbo_seg = segs.iter().find(|s| {
        let l = s.to_lowercase();
        l.contains("turbo") || l.contains("турбо")
    });
    let turbo = match turbo_seg {
        None => true,
        Some(seg) => {
            let l = seg.to_lowercase();
            if l.contains("off") || l.contains("выкл") {
                false
            } else if l.contains("on") || l.contains("вкл") {
                true
            } else {
                return Err(Error::validation(
                    "Turbo setting must be ON/вкл or OFF/выкл",
                ));
            }
        }
    };
    let low = text.to_lowercase();
    let cfg = if let Some(pos) = low.find("cfg") {
        let after = low.get(pos.saturating_add(3)..).unwrap_or("");
        let num: String = after
            .chars()
            .skip_while(|c| !c.is_ascii_digit())
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if num.is_empty() {
            None
        } else {
            num.parse::<f64>().ok()
        }
    } else {
        None
    };
    let cfg = cfg.unwrap_or(if turbo { 1.0 } else { 5.0 });
    if !cfg.is_finite() || cfg < 0.0 {
        return Err(Error::validation(
            "CFG value in Settings must be finite and non-negative",
        ));
    }
    Ok((size_label, w, h, model_label, turbo, cfg))
}
