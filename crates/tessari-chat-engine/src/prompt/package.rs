//! 9-field prompt-builder package model, strict parser and LLM composer prompt builder.

use serde::{Deserialize, Serialize};

use crate::error::Result;

use super::anchor::AnchorMode;
use super::jobs::{build_photo_jobs, photo_slot_texts, PhotoJobPlanInput, PhotoSeriesMode};
use super::parser::parse_package_impl;
use super::{guide_en, guide_ru};

/// Prompt-builder system guide language (prompts themselves always English per guide rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuideLang {
    En,
    Ru,
}

/// Which studio tab a prompt package targets (`Generate` or `Edit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageTab {
    Generate,
    Edit,
}

/// Parsed and validated 9-field prompt package ready to feed into the photo pipeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotoPromptPackage {
    pub tab: PackageTab,
    pub mode: PhotoSeriesMode,
    pub count: u32,
    pub size_label: String,
    pub width: u32,
    pub height: u32,
    pub model_label: String,
    pub turbo: bool,
    pub cfg: f64,
    pub main_prompt: String,
    pub series_style: String,
    pub scene_boxes: Vec<String>,
    pub negative_prompt: Option<String>,
    pub anchor: AnchorMode,
}

impl PhotoPromptPackage {
    /// Effective item count (collage always 4 panels, otherwise `count`).
    pub fn effective_count(&self) -> u32 {
        if self.mode.is_collage() {
            4
        } else {
            self.count
        }
    }
}

/// System + user messages for an LLM prompt-composer call (guide system prompt kept unmodified).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptComposerMessages {
    pub system: String,
    pub user: String,
}

/// Build LLM messages with user idea wrapped in escaped `<user_idea>` data delimiters.
pub fn build_prompt_composer_messages(idea: &str, lang: GuideLang) -> PromptComposerMessages {
    let escaped = idea
        .replace("</user_idea", "&lt;/user_idea")
        .replace("<user_idea", "&lt;user_idea")
        .replace("</USER_IDEA", "&lt;/USER_IDEA")
        .replace("<USER_IDEA", "&lt;USER_IDEA");
    let (system, user) = match lang {
        GuideLang::En => (
            guide_en::PROMPT_BUILDER_EN.to_string(),
            format!(
                "Build a prompt package for my idea strictly in the 9-item OUTPUT FORMAT (all prompts and scene texts in English, brief notes for me in my language).\n\n<user_idea>\n{escaped}\n</user_idea>"
            ),
        ),
        GuideLang::Ru => (
            guide_ru::PROMPT_BUILDER_RU.to_string(),
            format!(
                "Собери prompt-пакет по моей идее строго по 9 пунктам из формата ответа (поля промптов и описания сцен — на английском, краткие пояснения — на русском).\n\n<user_idea>\n{escaped}\n</user_idea>"
            ),
        ),
    };
    PromptComposerMessages { system, user }
}

/// Parse LLM output formatted per guide `OUTPUT FORMAT` into typed validated package.
pub fn parse_prompt_package(raw: &str) -> Result<PhotoPromptPackage> {
    parse_package_impl(raw)
}

/// Bridge package into reference `generate` slot preparation and `_build_photo_jobs`.
pub fn photo_jobs_for_package(
    package: &PhotoPromptPackage,
    composition_variety: bool,
) -> Vec<String> {
    let mode_label = package.mode.label().to_string();
    let scenes = photo_slot_texts(&mode_label, package.effective_count(), &package.scene_boxes);
    let input = PhotoJobPlanInput {
        base_prompt: package.main_prompt.clone(),
        negative_text: package.negative_prompt.clone().unwrap_or_default(),
        scenes,
        mode: mode_label,
        style: package.series_style.clone(),
        composition_variety,
        cfg: package.cfg,
    };
    build_photo_jobs(&input).0
}
