//! Wan video prompt assembly with multi-select composition rules and style suffix.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use super::composition::neutralize_centered_prompt;
use super::data;

/// Selector for rule index(es), matching Python `None`, `int` or `list[int]` JSON forms.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RuleSelection {
    Single(i64),
    Multiple(Vec<i64>),
}

/// Inputs for reference `_build_video_prompt`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoPromptInput {
    pub prompt: String,
    pub style: String,
    pub composition_variety: bool,
    pub rule_idx: Option<RuleSelection>,
}

/// Build `(full_prompt, removed_centered)` matching reference `_build_video_prompt`.
pub fn build_video_prompt(input: &VideoPromptInput) -> (String, bool) {
    let trimmed = input.prompt.trim();
    let (cleaned, removed) = if input.composition_variety {
        neutralize_centered_prompt(trimmed)
    } else {
        (trimmed.to_string(), false)
    };

    let mut parts: Vec<String> = Vec::new();
    if input.composition_variety {
        let mut indices: Vec<i64> = match &input.rule_idx {
            None => vec![0],
            Some(RuleSelection::Single(i)) => vec![*i],
            Some(RuleSelection::Multiple(v)) => v.clone(),
        };
        if indices.is_empty() {
            indices = vec![0];
        }
        // Reference `dict.fromkeys(indices)` deduplicates original indices before modulo, keeping order.
        let mut seen = HashSet::new();
        let modulo = i64::try_from(data::VIDEO_COMPOSITION_RULES.len()).unwrap_or(9);
        let selected: Vec<&str> = indices
            .into_iter()
            .filter(|i| seen.insert(*i))
            .map(|i| {
                let pos = usize::try_from(i.rem_euclid(modulo)).unwrap_or(0);
                data::VIDEO_COMPOSITION_RULES
                    .get(pos)
                    .copied()
                    .unwrap_or("")
            })
            .collect();
        if selected.len() == 1 {
            if let Some(first) = selected.first() {
                parts.push((*first).to_string());
            }
        } else if selected.len() > 1 {
            let lines = selected
                .iter()
                .map(|r| format!("- {r}"))
                .collect::<Vec<String>>()
                .join("\n");
            parts.push(format!(
                "STRICT COMPOSITION (combine these framing rules across the shot):\n{lines}"
            ));
        }
    }
    parts.push(cleaned);
    let style_trimmed = input.style.trim();
    if !style_trimmed.is_empty() {
        parts.push(format!("Style: {style_trimmed}"));
    }
    (parts.join("\n\n"), removed)
}
