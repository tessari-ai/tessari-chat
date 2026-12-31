//! Pure prompt assembly for Generate / Edit / Batch modes, series, photoshoot and 2x2 collage.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::composition::centered_negative_suffix;
use super::data;
use super::shots::{composition_rule_for_slot, shot_for_slot};

/// Runtime photo batch modes matching user UI mode labels (prefix-based semantics preserved).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoSeriesMode {
    SceneSeries,
    Photoshoot,
    Collage2x2,
}

impl PhotoSeriesMode {
    /// Canonical Russian label from reference UI.
    pub fn label(self) -> &'static str {
        match self {
            Self::SceneSeries => "Серия сцен",
            Self::Photoshoot => "Фотосессия (разные планы)",
            Self::Collage2x2 => "Коллаж 2×2 (один кадр)",
        }
    }

    /// Runtime classification matching Python `startswith("Коллаж")` / `startswith("Фотосессия")`.
    pub fn from_mode_text(text: &str) -> Self {
        if text.starts_with("Коллаж") {
            Self::Collage2x2
        } else if text.starts_with("Фотосессия") {
            Self::Photoshoot
        } else {
            Self::SceneSeries
        }
    }

    /// Strict parser used for LLM output (rejects unknown mode strings with typed validation error).
    pub fn parse_strict(text: &str) -> Result<Self> {
        let t = text.trim().trim_matches('"').trim();
        if t == "Серия сцен" || t.eq_ignore_ascii_case("scene series") {
            Ok(Self::SceneSeries)
        } else if t == "Фотосессия (разные планы)"
            || t == "Фотосессия"
            || t.eq_ignore_ascii_case("photoshoot")
            || t.eq_ignore_ascii_case("photoshoot (varied shots)")
        {
            Ok(Self::Photoshoot)
        } else if t == "Коллаж 2×2 (один кадр)"
            || t == "Коллаж 2×2"
            || t.eq_ignore_ascii_case("2x2 collage")
        {
            Ok(Self::Collage2x2)
        } else {
            Err(Error::validation(format!(
                "invalid mode '{text}': expected Серия сцен, Фотосессия (разные планы) or Коллаж 2×2 (один кадр)"
            )))
        }
    }

    pub fn is_collage(self) -> bool {
        matches!(self, Self::Collage2x2)
    }

    pub fn is_photoshoot(self) -> bool {
        matches!(self, Self::Photoshoot)
    }
}

/// Inputs for reference `_build_photo_jobs`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct PhotoJobPlanInput {
    pub base_prompt: String,
    pub negative_text: String,
    pub scenes: Vec<String>,
    pub mode: String,
    pub style: String,
    pub composition_variety: bool,
    pub cfg: f64,
}

/// Assemble per-job prompts and effective negative prompt; returns `(jobs, negative_text)`.
pub fn build_photo_jobs(input: &PhotoJobPlanInput) -> (Vec<String>, String) {
    let mut negative_text = input.negative_text.clone();
    if input.composition_variety && input.cfg > 1.0 {
        let suffix = centered_negative_suffix(false);
        negative_text = if negative_text.is_empty() {
            suffix.to_string()
        } else {
            format!("{negative_text}, {suffix}")
        };
    }

    if input.mode.starts_with("Коллаж") {
        let mut panels: Vec<String> = input
            .scenes
            .iter()
            .map(|s| {
                if s.is_empty() {
                    input.base_prompt.clone()
                } else {
                    s.clone()
                }
            })
            .collect();
        while panels.len() < 4 {
            panels.push(input.base_prompt.clone());
        }
        let positions = ["Top-left", "Top-right", "Bottom-left", "Bottom-right"];
        let grid = positions
            .iter()
            .zip(panels.iter().take(4))
            .map(|(pos, panel)| format!("{pos}: {panel}"))
            .collect::<Vec<String>>()
            .join("\n");
        let style_part = if input.style.is_empty() {
            String::new()
        } else {
            format!("\nStyle: {}", input.style)
        };
        let job = format!(
            "{}\nA 2x2 grid photo collage, 4 panels separated by thin white borders, same character and consistent lighting across all panels:\n{grid}{style_part}",
            input.base_prompt
        );
        (vec![job], negative_text)
    } else if input.mode.starts_with("Фотосессия") {
        let mut jobs = Vec::with_capacity(input.scenes.len());
        for (i, s) in input.scenes.iter().enumerate() {
            let shot = if s.is_empty() {
                shot_for_slot(i).to_string()
            } else {
                s.clone()
            };
            let mut parts: Vec<String> = Vec::new();
            if input.composition_variety {
                parts.push(composition_rule_for_slot(i).to_string());
            }
            parts.push(shot);
            if !input.style.is_empty() {
                parts.push(format!("Style: {}", input.style));
            }
            parts.push(format!(
                "Character, outfit and location context:\n{}",
                input.base_prompt
            ));
            jobs.push(parts.join("\n\n"));
        }
        (jobs, negative_text)
    } else {
        let mut jobs: Vec<String> = input
            .scenes
            .iter()
            .map(|s| {
                if s.is_empty() {
                    input.base_prompt.clone()
                } else {
                    s.clone()
                }
            })
            .collect();
        if !input.style.is_empty() {
            jobs = jobs
                .into_iter()
                .map(|j| format!("{j}\nStyle: {}", input.style))
                .collect();
        }
        if input.composition_variety {
            jobs = jobs
                .into_iter()
                .enumerate()
                .map(|(i, j)| format!("{}\n{j}", composition_rule_for_slot(i)))
                .collect();
        }
        (jobs, negative_text)
    }
}

/// Slot texts padded/truncated exactly like `generate` (`n_slots = 4` for collage else `1..=20` count).
pub fn photo_slot_texts(mode: &str, count: u32, scenes: &[String]) -> Vec<String> {
    let n_slots = if mode.starts_with("Коллаж") {
        4_usize
    } else {
        usize::try_from(count).unwrap_or(1).clamp(1, 20)
    };
    let mut out: Vec<String> = scenes.iter().take(n_slots).cloned().collect();
    while out.len() < n_slots {
        out.push(String::new());
    }
    out
}

fn py_or<'a>(a: Option<&'a str>, b: Option<&'a str>) -> Option<&'a str> {
    match a {
        Some(s) if !s.is_empty() => Some(s),
        _ => b,
    }
}

/// Reference `generate` `build_graph` prompt composition including `SHOT POSE` wrapper and anchor prefix.
/// Returns `(full_prompt, reference_image_for_graph)`.
pub fn generate_full_prompt(
    job_prompt: &str,
    base_prompt: &str,
    mode: &str,
    anchor: Option<&str>,
    sel_name: Option<&str>,
) -> (String, Option<String>) {
    let is_collage = mode.starts_with("Коллаж");
    let is_photoshoot = mode.starts_with("Фотосессия");
    let style_prefix = format!("{base_prompt}\nStyle:");
    let comp_prefix = format!("{base_prompt}\nComposition:");

    let no_override_needed = is_collage
        || is_photoshoot
        || job_prompt == base_prompt
        || job_prompt.starts_with(&style_prefix)
        || job_prompt.starts_with(&comp_prefix)
        || (job_prompt.starts_with("STRICT COMPOSITION:") && job_prompt.contains(base_prompt));
    let mut full_prompt = if no_override_needed {
        job_prompt.to_string()
    } else {
        format!(
            "{}{job_prompt}{}{base_prompt}",
            data::SHOT_POSE_HEAD,
            data::SHOT_CONTEXT_SEP
        )
    };

    let ref_image = py_or(anchor, sel_name);
    if anchor.is_some_and(|a| !a.is_empty()) {
        full_prompt = format!("{}{full_prompt}", data::ANCHOR_IDENTITY_PREFIX);
    }
    (full_prompt, ref_image.map(str::to_string))
}

/// Reference `_recompose_job_prompt` (rule-first or base-prompt-first form).
pub fn recompose_job_prompt(job_prompt: &str, base_prompt: &str) -> String {
    if job_prompt.starts_with("STRICT COMPOSITION:") {
        let (rule, rest) = job_prompt.split_once('\n').unwrap_or((job_prompt, ""));
        let body = if rest.starts_with(base_prompt) {
            rest.to_string()
        } else {
            format!("{base_prompt}\n{rest}")
        };
        format!("{rule}\n{body}")
    } else if job_prompt.starts_with(base_prompt) {
        job_prompt.to_string()
    } else {
        format!("{base_prompt}\n{job_prompt}")
    }
}

/// Reference `edit` `build_graph` prompt assembly including optional anchor style prefix.
pub fn edit_full_prompt(
    job_prompt: &str,
    base_prompt: &str,
    mode: &str,
    has_anchor_image: bool,
) -> String {
    let m = PhotoSeriesMode::from_mode_text(mode);
    let mut full = if m.is_collage() || m.is_photoshoot() {
        job_prompt.to_string()
    } else {
        recompose_job_prompt(job_prompt, base_prompt)
    };
    if has_anchor_image {
        full = format!("{}{full}", data::EDIT_STYLE_ANCHOR_PREFIX);
    }
    full
}

/// Edit total reference image limit (`1..=3`, matching reference main + up to 2 extra refs).
pub fn validate_edit_image_count(total_images: usize) -> Result<()> {
    if !(1..=3).contains(&total_images) {
        Err(Error::validation(
            "edit requires 1 to 3 reference images total (main plus up to 2 extra)",
        ))
    } else {
        Ok(())
    }
}

/// Batch photo edit source count limit (`1..=50`, matching reference).
pub fn validate_batch_image_count(count: usize) -> Result<()> {
    if !(1..=50).contains(&count) {
        Err(Error::validation(
            "batch photo edit requires 1 to 50 images (maximum 50)",
        ))
    } else {
        Ok(())
    }
}
