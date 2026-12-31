//! Item-boundary scanning and orchestration for 9-field prompt package parsing (EN and RU guides).

mod blocks;
mod fields;

use crate::error::{Error, Result};

use self::blocks::{parse_anchor, parse_main_prompt, parse_scene_boxes};
use self::fields::{after_colon_first_line, code_block, parse_count, parse_settings};
use crate::prompt::jobs::PhotoSeriesMode;
use crate::prompt::package::{PackageTab, PhotoPromptPackage};

const MAX_PACKAGE_BYTES: usize = 262_144;

fn aliases_for(item: usize) -> &'static [&'static str] {
    match item {
        1 => &["tab", "вкладка"],
        2 => &["mode", "режим"],
        3 => &["count", "количество"],
        4 => &["settings", "настройки"],
        5 => &["main prompt", "основной промпт"],
        6 => &["series style", "стиль серии"],
        7 => &["scene / edit boxes", "scene boxes", "поля сцен"],
        8 => &["negative prompt", "негативный промпт"],
        9 => &["series anchor", "якорь серии"],
        _ => &[],
    }
}

fn matches_item(item: usize, rest_lower: &str) -> bool {
    aliases_for(item).iter().any(|alias| {
        rest_lower.strip_prefix(alias).is_some_and(|rem| {
            rem.chars()
                .next()
                .is_none_or(|c| c.is_whitespace() || c == ':')
        })
    })
}

fn line_number_and_rest(line: &str) -> Option<(usize, String)> {
    let t = line.trim_start();
    let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let n = digits.parse::<usize>().ok()?;
    let after_digits = t.get(digits.len()..)?;
    let after_marker = after_digits
        .strip_prefix('.')
        .or_else(|| after_digits.strip_prefix(')'))?;
    Some((n, after_marker.trim_start().to_lowercase()))
}

fn item_positions(raw: &str) -> Result<Vec<usize>> {
    let mut positions = Vec::with_capacity(9);
    let mut expected = 1_usize;
    let mut offset = 0_usize;
    for line in raw.split_inclusive('\n') {
        if expected <= 9 {
            if let Some((n, rest)) = line_number_and_rest(line) {
                if n == expected && matches_item(expected, &rest) {
                    positions.push(offset);
                    expected = expected.saturating_add(1);
                }
            }
        }
        offset = offset
            .checked_add(line.len())
            .ok_or_else(|| Error::validation("package byte offset overflow"))?;
    }
    if positions.len() != 9 {
        return Err(Error::validation(format!(
            "missing prompt package item {expected} header (found {} of 9 required items)",
            positions.len()
        )));
    }
    Ok(positions)
}

pub(crate) fn parse_package_impl(raw: &str) -> Result<PhotoPromptPackage> {
    if raw.len() > MAX_PACKAGE_BYTES {
        return Err(Error::validation(
            "prompt package input size exceeds 256 KiB limit",
        ));
    }
    let pos = item_positions(raw)?;
    let chunk_at = |i: usize| -> &str {
        let start = pos.get(i).copied().unwrap_or(0);
        let end = pos.get(i.saturating_add(1)).copied().unwrap_or(raw.len());
        raw.get(start..end).unwrap_or("")
    };

    let tab_str = code_block(chunk_at(0))
        .unwrap_or_else(|| after_colon_first_line(chunk_at(0)))
        .trim()
        .to_lowercase();
    let tab = match tab_str.as_str() {
        "generate" => PackageTab::Generate,
        "edit" => PackageTab::Edit,
        other => {
            return Err(Error::validation(format!(
                "invalid Tab value '{other}' (expected Generate or Edit)"
            )))
        }
    };
    let mode_str = code_block(chunk_at(1))
        .unwrap_or_else(|| after_colon_first_line(chunk_at(1)))
        .trim()
        .to_string();
    let mode = PhotoSeriesMode::parse_strict(&mode_str)?;
    let count = parse_count(&after_colon_first_line(chunk_at(2)))?;
    let (size_label, width, height, model_label, turbo, cfg) = parse_settings(chunk_at(3))?;
    let main_prompt = parse_main_prompt(chunk_at(4))?;
    let series_style = self::fields::body_text(chunk_at(5))
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if series_style.is_empty() {
        return Err(Error::validation("SERIES STYLE must be one non-empty line"));
    }
    let scene_boxes = parse_scene_boxes(chunk_at(6))?;
    let neg_raw = after_colon_first_line(chunk_at(7));
    let neg_trimmed = neg_raw.trim().trim_matches('"').trim();
    let neg_low = neg_trimmed.to_lowercase();
    let negative_prompt = if neg_trimmed.is_empty()
        || neg_low.contains("not used")
        || neg_low.contains("не используется")
        || neg_low.contains("leave the field empty")
        || matches!(neg_low.as_str(), "-" | "—" | "пусто" | "(пусто)" | "none")
    {
        None
    } else {
        Some(neg_trimmed.to_string())
    };
    let anchor = parse_anchor(chunk_at(8))?;

    Ok(PhotoPromptPackage {
        tab,
        mode,
        count,
        size_label,
        width,
        height,
        model_label,
        turbo,
        cfg,
        main_prompt,
        series_style,
        scene_boxes,
        negative_prompt,
        anchor,
    })
}
