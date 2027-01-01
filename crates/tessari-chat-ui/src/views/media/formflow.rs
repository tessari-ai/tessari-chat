//! Draft field, source image limit and settings input transitions (pure).

use std::path::PathBuf;

use super::draft::DraftForm;
use super::effects::MediaEffect;
use super::messages::MediaMsg;
use super::model::{AcceleratorChoice, MediaStudioModel, OpenMenu, SeedMode};
use super::text;

pub(crate) fn add_source_paths(model: &mut MediaStudioModel, paths: Vec<PathBuf>) {
    let cap = model.mode.max_source_images();
    if cap == 0 {
        model.inline_error = Some("This mode does not take source images.".to_string());
        return;
    }
    let fresh: Vec<PathBuf> = paths
        .into_iter()
        .filter(|p| !model.draft().source_images.contains(p))
        .collect();
    if model
        .draft()
        .source_images
        .len()
        .saturating_add(fresh.len())
        > cap
    {
        model.inline_error = Some(if cap == 50 {
            text::BATCH_LIMIT_50_MSG.to_string()
        } else {
            text::REF_LIMIT_3_MSG.to_string()
        });
        return;
    }
    model.draft_mut().source_images.extend(fresh);
    model.inline_error = None;
}

pub(crate) fn handle_form_or_draft(
    model: &mut MediaStudioModel,
    msg: MediaMsg,
) -> Result<Vec<MediaEffect>, MediaMsg> {
    match msg {
        MediaMsg::PromptEdited(s) => {
            model.draft_mut().prompt = s;
            Ok(Vec::new())
        }
        MediaMsg::NegativeEdited(s) => {
            model.draft_mut().negative_prompt = s;
            Ok(Vec::new())
        }
        MediaMsg::StyleEdited(s) => {
            model.draft_mut().style = s;
            Ok(Vec::new())
        }
        MediaMsg::StyleInstructEdited(s) => {
            model.draft_mut().style_instruct = s;
            Ok(Vec::new())
        }
        MediaMsg::StepsEdited(v) => {
            model.draft_mut().steps = v.clamp(1, 200);
            Ok(Vec::new())
        }
        MediaMsg::CfgEdited(v) => {
            if v.is_finite() {
                model.draft_mut().cfg = v.clamp(0.0, 20.0);
            }
            Ok(Vec::new())
        }
        MediaMsg::CountEdited(v) => {
            model.draft_mut().count = v.clamp(1, 20);
            Ok(Vec::new())
        }
        MediaMsg::RunsEdited(v) => {
            model.draft_mut().runs = v.clamp(1, 10);
            Ok(Vec::new())
        }
        MediaMsg::DurationEdited(v) => {
            model.draft_mut().duration_sec = v.clamp(1, 120);
            Ok(Vec::new())
        }
        MediaMsg::SeedModeSelected(s) => {
            model.draft_mut().seed = s;
            Ok(Vec::new())
        }
        MediaMsg::SeedRolled(s) => {
            model.draft_mut().seed = SeedMode::Fixed(s);
            Ok(Vec::new())
        }
        MediaMsg::SeedLockToggled => {
            let d = model.draft_mut();
            d.seed = match d.seed {
                SeedMode::Random => {
                    let next = d.next_random_u64();
                    SeedMode::Fixed(next)
                }
                SeedMode::Fixed(_) => SeedMode::Random,
            };
            Ok(Vec::new())
        }
        MediaMsg::TurboToggled(on) => {
            let d = model.draft_mut();
            if on {
                if !d.turbo {
                    d.pre_turbo_steps = d.steps;
                    d.pre_turbo_cfg = d.cfg;
                }
                d.turbo = true;
                d.steps = 8;
                d.cfg = 1.0;
            } else {
                d.turbo = false;
                d.steps = d.pre_turbo_steps;
                d.cfg = d.pre_turbo_cfg;
            }
            Ok(Vec::new())
        }
        MediaMsg::AspectSelected {
            label,
            width,
            height,
        } => {
            let d = model.draft_mut();
            d.aspect_label = label;
            if width > 0 && height > 0 {
                d.width = width;
                d.height = height;
            }
            Ok(Vec::new())
        }
        MediaMsg::AspectSwapRequested => {
            if model.draft().width == model.draft().height {
                model.notice = Some(
                    "Square 1:1 ratio stays the same when swapped — choose a non-square aspect first."
                        .to_string(),
                );
            } else {
                let d = model.draft_mut();
                std::mem::swap(&mut d.width, &mut d.height);
            }
            Ok(Vec::new())
        }
        MediaMsg::ResolutionSelected { width, height } => {
            let d = model.draft_mut();
            d.width = width;
            d.height = height;
            if model.open_menu.is_some() {
                model.open_menu = None;
                model.last_close_reason = Some(super::model::CloseReason::ItemChosen);
            }
            Ok(Vec::new())
        }
        MediaMsg::VideoDurationSelected { target_ms } => {
            model.draft_mut().video_target_ms = target_ms;
            if model.open_menu == Some(OpenMenu::Duration) {
                model.open_menu = None;
            }
            Ok(Vec::new())
        }
        MediaMsg::VoiceSelected(v) => {
            model.draft_mut().voice = v;
            Ok(Vec::new())
        }
        MediaMsg::ReferenceVoiceChosen(p) => {
            model.draft_mut().reference_voice = p;
            Ok(Vec::new())
        }
        MediaMsg::VoiceRefConsentToggled(v) => {
            model.draft_mut().voice_ref_consent = v;
            Ok(Vec::new())
        }
        MediaMsg::LyricsEdited(s) => {
            model.draft_mut().lyrics = s;
            Ok(Vec::new())
        }
        MediaMsg::LanguageSelected(s) => {
            model.draft_mut().language = s;
            Ok(Vec::new())
        }
        MediaMsg::BpmEdited(v) => {
            model.draft_mut().bpm = v;
            Ok(Vec::new())
        }
        MediaMsg::MusicKeySelected(s) => {
            model.draft_mut().music_key = s;
            Ok(Vec::new())
        }
        MediaMsg::MemoryOffloadSelected(c) => {
            model.draft_mut().memory_offload = c;
            Ok(vec![MediaEffect::PersistSettings])
        }
        MediaMsg::FreeMemorySelected(c) => {
            model.draft_mut().free_memory = c;
            if c == super::model::MemoryFreeChoice::Always {
                Ok(vec![
                    MediaEffect::UnloadHostModel,
                    MediaEffect::PersistSettings,
                ])
            } else {
                Ok(vec![MediaEffect::PersistSettings])
            }
        }
        MediaMsg::IdleUnloadSelected(c) => {
            model.draft_mut().idle_unload = c;
            Ok(vec![MediaEffect::PersistSettings])
        }
        MediaMsg::KeepLoadedToggled(v) => {
            model.draft_mut().keep_loaded = v;
            Ok(vec![
                MediaEffect::SetHostKeepLoaded(v),
                MediaEffect::PersistSettings,
            ])
        }
        MediaMsg::CompositionVarietyToggled(v) => {
            model.draft_mut().composition_variety = v;
            Ok(Vec::new())
        }
        MediaMsg::SceneBoxEdited { index, text } => {
            if index < 20 {
                let scenes = &mut model.draft_mut().scenes;
                while scenes.len() <= index {
                    scenes.push(String::new());
                }
                scenes[index] = text;
            }
            Ok(Vec::new())
        }
        MediaMsg::FillAutoShotsPressed => {
            super::composer::fill_auto_scenes(model.draft_mut());
            Ok(Vec::new())
        }
        MediaMsg::AnchorSelected(a) => {
            model.draft_mut().anchor = a;
            Ok(Vec::new())
        }
        MediaMsg::AcceleratorSelected(acc) => {
            let (st, cfg) = acc.recommended_steps_cfg();
            let is_turbo = matches!(acc, AcceleratorChoice::Turbo8Step);
            let d = model.draft_mut();
            d.accelerator = acc;
            d.steps = st;
            d.cfg = cfg;
            d.turbo = is_turbo;
            Ok(Vec::new())
        }
        MediaMsg::LoraStrengthEdited(v) => {
            if v.is_finite() {
                model.draft_mut().lora_strength = v.clamp(0.0, 2.0);
            }
            Ok(Vec::new())
        }
        MediaMsg::SettingsResetRequested => {
            let fresh = DraftForm::default_for_tab(model.modality);
            *model.draft_mut() = fresh;
            Ok(vec![MediaEffect::PersistSettings])
        }
        MediaMsg::SourceImagesAdded(paths) => {
            add_source_paths(model, paths);
            Ok(Vec::new())
        }
        MediaMsg::SourceImageRemoved(p) => {
            model.draft_mut().source_images.retain(|x| x != &p);
            model.inline_error = None;
            Ok(Vec::new())
        }
        other => Err(other),
    }
}
