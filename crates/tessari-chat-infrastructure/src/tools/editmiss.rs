//! OpenCode-style miss hints for `edit` when `old_string` is not found (`C28`).
//!
//! Source pattern: OpenCode `packages/core/src/tool/plugin/edit.ts` `missHint` (`path:line` cited in plan W8e-1).

use std::collections::BTreeMap;

const HINT_LINES: usize = 12;
const HINT_CONTEXT_BEFORE: usize = 3;
const HINT_LINE_LENGTH: usize = 200;
const HINT_SCAN_LINES: usize = 20_000;
const HINT_MIN_SIMILARITY: f64 = 0.6;

fn normalize_lf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn distinct_key(line: &str) -> Option<String> {
    let k = collapse_ws(line);
    if k.chars().any(char::is_alphanumeric) {
        Some(k)
    } else {
        None
    }
}

fn to_f64(n: usize) -> f64 {
    u32::try_from(n).map(f64::from).unwrap_or(f64::MAX)
}

fn to_isize(n: usize) -> isize {
    isize::try_from(n).unwrap_or(isize::MAX)
}

fn clamp_usize(v: isize, hi: usize) -> usize {
    usize::try_from(v).unwrap_or(hi).min(hi)
}

fn format_hint_lines(lines: &[&str], from: usize, to: usize) -> String {
    let mut out = String::from("The closest lines in the file:");
    let end = to.min(lines.len());
    for i in from.min(end)..end {
        if let Some(line) = lines.get(i) {
            let preview: Vec<char> = line
                .chars()
                .take(HINT_LINE_LENGTH.saturating_add(1))
                .collect();
            let shown = if preview.len() > HINT_LINE_LENGTH {
                let head: String = preview.into_iter().take(HINT_LINE_LENGTH).collect();
                format!("{head}…")
            } else {
                (*line).to_string()
            };
            let lineno = i.saturating_add(1);
            out.push_str(&format!("\n{lineno}: {shown}"));
        }
    }
    out
}

fn bigram_counts(text: &str) -> BTreeMap<(char, char), usize> {
    let mut map: BTreeMap<(char, char), usize> = BTreeMap::new();
    let chars: Vec<char> = text.chars().collect();
    for w in chars.windows(2) {
        if let (Some(&a), Some(&b)) = (w.first(), w.get(1)) {
            let e = map.entry((a, b)).or_insert(0);
            *e = e.saturating_add(1);
        }
    }
    map
}

fn dice_similarity(
    needle_bigrams: &BTreeMap<(char, char), usize>,
    needle_count: usize,
    candidate: &str,
) -> f64 {
    let cand_chars: Vec<char> = candidate.chars().collect();
    let cand_count = cand_chars.len().saturating_sub(1);
    let denom = needle_count.saturating_add(cand_count);
    if needle_count == 0 || cand_count == 0 || denom == 0 {
        return 0.0;
    }
    let mut seen: BTreeMap<(char, char), usize> = BTreeMap::new();
    let mut shared: usize = 0;
    for w in cand_chars.windows(2) {
        if let (Some(&a), Some(&b)) = (w.first(), w.get(1)) {
            let pair = (a, b);
            let available = needle_bigrams.get(&pair).copied().unwrap_or(0);
            let used = seen.get(&pair).copied().unwrap_or(0);
            if used < available {
                shared = shared.saturating_add(1);
                seen.insert(pair, used.saturating_add(1));
            }
        }
    }
    (2.0 * to_f64(shared)) / to_f64(denom)
}

fn short_miss_hint(lines: &[&str], search: &[&str]) -> Option<String> {
    let mut trimmed: Vec<&str> = search.to_vec();
    if trimmed.last().is_some_and(|l| l.is_empty()) {
        trimmed.pop();
    }
    if trimmed.is_empty() || trimmed.len() > 3 {
        return None;
    }
    let needle = trimmed
        .iter()
        .map(|l| collapse_ws(l))
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string();
    let needle_len = needle.chars().count();
    if !(6..=400).contains(&needle_len) || !needle.chars().any(char::is_alphanumeric) {
        return None;
    }
    let needle_bigrams = bigram_counts(&needle);
    let needle_count = needle_len.saturating_sub(1);
    let scan_cap = lines.len().min(HINT_SCAN_LINES);
    if scan_cap < trimmed.len() {
        return None;
    }
    let limit = scan_cap.saturating_sub(trimmed.len()).saturating_add(1);
    let mut best_index: Option<usize> = None;
    let mut best_score: f64 = HINT_MIN_SIMILARITY;
    for index in 0..limit {
        let end = index.saturating_add(trimmed.len());
        let Some(win) = lines.get(index..end) else {
            continue;
        };
        let candidate = if trimmed.len() == 1 {
            collapse_ws(lines.get(index).copied().unwrap_or(""))
        } else {
            win.iter()
                .map(|l| collapse_ws(l))
                .collect::<Vec<_>>()
                .join(" ")
                .trim()
                .to_string()
        };
        let cand_len = candidate.chars().count();
        if cand_len == 0 || cand_len > 400 {
            continue;
        }
        let ratio = to_f64(cand_len) / to_f64(needle_len);
        if !(0.4..=2.5).contains(&ratio) {
            continue;
        }
        let score = dice_similarity(&needle_bigrams, needle_count, &candidate);
        let better = match best_index {
            None => score >= best_score,
            Some(_) => score > best_score,
        };
        if better {
            best_score = score;
            best_index = Some(index);
        }
    }
    best_index.map(|bi| {
        let end = bi.saturating_add(trimmed.len()).min(lines.len());
        format_hint_lines(lines, bi, end)
    })
}

/// Builds a short actionable hint for an `old_string` miss without rereading the file.
///
/// Returns `None` when `old_string` is empty/whitespace-only or no reliable hint applies.
pub(crate) fn edit_miss_hint(source: &str, old_string: &str, new_string: &str) -> Option<String> {
    if old_string.trim().is_empty() {
        return None;
    }
    let view = normalize_lf(source);
    let old_norm = normalize_lf(old_string);
    let new_norm = normalize_lf(new_string);
    if new_norm.trim().chars().count() >= 20 && collapse_ws(&view).contains(&collapse_ws(&new_norm))
    {
        return Some(
            "newString is already in the file, so this edit may already be applied.".to_string(),
        );
    }
    let lines: Vec<&str> = view.split('\n').collect();
    let search: Vec<&str> = old_norm.split('\n').collect();
    let mut positions: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (index, line) in lines.iter().enumerate() {
        if let Some(k) = distinct_key(line) {
            positions.entry(k).or_default().push(index);
        }
    }
    let mut votes: BTreeMap<isize, usize> = BTreeMap::new();
    let mut wanted: usize = 0;
    for (offset, line) in search.iter().enumerate() {
        if let Some(k) = distinct_key(line) {
            wanted = wanted.saturating_add(1);
            let off = to_isize(offset);
            for pos in positions.get(&k).into_iter().flatten() {
                let start = to_isize(*pos).saturating_sub(off);
                let e = votes.entry(start).or_insert(0);
                *e = e.saturating_add(1);
            }
        }
    }
    let mut best_start: isize = 0;
    let mut best_count: usize = 0;
    for (start, count) in &votes {
        if *count > best_count {
            best_start = *start;
            best_count = *count;
        }
    }
    if best_count == 0 || best_count.saturating_mul(2) < wanted {
        return short_miss_hint(&lines, &search);
    }
    let first_nb = search.iter().position(|l| distinct_key(l).is_some())?;
    let last_nb = search.iter().rposition(|l| distinct_key(l).is_some())?;
    let span_from = best_start.saturating_add(to_isize(first_nb)).max(0);
    let span_to = best_start
        .saturating_add(to_isize(last_nb))
        .saturating_add(1)
        .min(to_isize(lines.len()));
    if span_from >= span_to {
        return None;
    }
    let mut first_diff: isize = -1;
    for offset in first_nb..=last_nb {
        let idx = best_start.saturating_add(to_isize(offset));
        if idx < 0 || idx >= to_isize(lines.len()) {
            first_diff = idx.max(span_from).min(span_to.saturating_sub(1));
            break;
        }
        let li = clamp_usize(idx, lines.len().saturating_sub(1));
        let si = offset.min(search.len().saturating_sub(1));
        if lines.get(li).map(|l| collapse_ws(l)) != search.get(si).map(|l| collapse_ws(l)) {
            first_diff = idx;
            break;
        }
    }
    let focus = if first_diff >= 0 {
        first_diff
    } else {
        span_from
    };
    let span_height = span_to.saturating_sub(span_from);
    let from = if span_height <= to_isize(HINT_LINES) {
        span_from
    } else {
        let back = focus.saturating_sub(to_isize(HINT_CONTEXT_BEFORE));
        back.max(span_from)
            .min(span_to.saturating_sub(to_isize(HINT_LINES)))
    };
    let to = span_to.min(from.saturating_add(to_isize(HINT_LINES)));
    Some(format_hint_lines(
        &lines,
        clamp_usize(from, lines.len()),
        clamp_usize(to, lines.len()),
    ))
}

#[cfg(test)]
mod tests;
