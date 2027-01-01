//! Pure prompt-builder compose spec, preview mapping, auto shots and anchor crop box.

use tessari_chat_engine::prompt::anchor::{portrait_crop_box, AnchorMode};
use tessari_chat_engine::prompt::package::{
    build_prompt_composer_messages, GuideLang, PackageTab, PhotoPromptPackage,
};
use tessari_chat_engine::prompt::shots::{composition_rule_for_slot, shot_for_slot};
use tessari_chat_engine::prompt::PhotoSeriesMode;

use super::draft::DraftForm;
use super::effects::ComposeJobSpec;
use super::model::StudioMode;

pub fn build_compose_spec(idea: &str, lang: GuideLang, operation_id: u64) -> ComposeJobSpec {
    let msgs = build_prompt_composer_messages(idea, lang);
    ComposeJobSpec {
        operation_id,
        system: msgs.system,
        user: msgs.user,
    }
}

pub fn apply_package(
    draft: &mut DraftForm,
    pkg: &PhotoPromptPackage,
    mode_out: &mut StudioMode,
    supports_neg: bool,
) {
    *mode_out = match pkg.tab {
        PackageTab::Edit => StudioMode::EditImage,
        PackageTab::Generate => match pkg.mode {
            PhotoSeriesMode::Photoshoot => StudioMode::Photoshoot,
            PhotoSeriesMode::Collage2x2 => StudioMode::Collage2x2,
            PhotoSeriesMode::SceneSeries => StudioMode::SceneSeries,
        },
    };
    draft.prompt = pkg.main_prompt.clone();
    draft.series_style = pkg.series_style.clone();
    draft.width = pkg.width;
    draft.height = pkg.height;
    draft.aspect_label = pkg.size_label.clone();
    draft.count = pkg.effective_count().clamp(1, 20);
    if pkg.turbo {
        if !draft.turbo {
            draft.pre_turbo_steps = draft.steps;
            draft.pre_turbo_cfg = draft.cfg;
        }
        draft.turbo = true;
        draft.steps = 8;
        draft.cfg = 1.0;
    } else {
        draft.turbo = false;
        draft.cfg = pkg.cfg;
    }
    draft.negative_prompt = if supports_neg && !pkg.turbo {
        pkg.negative_prompt.clone().unwrap_or_default()
    } else {
        String::new()
    };
    let boxes: Vec<String> = pkg
        .scene_boxes
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .take(20)
        .map(str::to_string)
        .collect();
    if !boxes.is_empty() {
        draft.scenes = boxes;
    }
    draft.anchor = pkg.anchor;
}

pub fn fill_auto_scenes(draft: &mut DraftForm) {
    let n = draft.count.clamp(1, 20);
    let count = usize::try_from(n).unwrap_or(20);
    draft.scenes = (0..count)
        .map(|i| {
            let shot = shot_for_slot(i);
            if draft.composition_variety {
                format!("{shot}, {}", composition_rule_for_slot(i))
            } else {
                shot.to_string()
            }
        })
        .collect();
}

/// Crop rectangle as `(left, top, right, bottom)` matching `portrait_crop_box` convention.
pub fn anchor_crop_box(w: u32, h: u32, anchor: AnchorMode) -> Option<(u32, u32, u32, u32)> {
    match anchor {
        AnchorMode::None => None,
        AnchorMode::FullFrame => Some((0, 0, w, h)),
        AnchorMode::PortraitHeadShoulders => Some(portrait_crop_box(w, h)),
    }
}
