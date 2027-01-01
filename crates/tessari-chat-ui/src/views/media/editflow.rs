//! Prompt-builder composer preview and gallery/viewer action transitions (pure).

use super::effects::{MediaEffect, SavePurpose};
use super::messages::MediaMsg;
use super::model::{MediaStudioModel, ModalityTab, SeedMode, StudioMode};

pub(crate) fn handle_composer_or_gallery(
    model: &mut MediaStudioModel,
    msg: MediaMsg,
) -> Result<Vec<MediaEffect>, MediaMsg> {
    match msg {
        MediaMsg::BuilderToggled(open) => {
            model.builder_open = open;
            Ok(Vec::new())
        }
        MediaMsg::BuilderTabSelected(t) => {
            model.builder_tab = t;
            Ok(Vec::new())
        }
        MediaMsg::BuilderLangSelected(l) => {
            model.builder_lang = l;
            Ok(Vec::new())
        }
        MediaMsg::IdeaEdited(s) => {
            model.idea = s;
            Ok(Vec::new())
        }
        MediaMsg::ComposeRequested => {
            model.op_counter = model.op_counter.saturating_add(1);
            model.compose_op_id = model.op_counter;
            model.composing = true;
            model.builder_error = None;
            Ok(vec![MediaEffect::ComposePrompt(
                super::composer::build_compose_spec(
                    &model.idea,
                    model.builder_lang,
                    model.compose_op_id,
                ),
            )])
        }
        MediaMsg::ComposeCancelled => {
            if model.composing {
                model.composing = false;
                let prev = model.compose_op_id;
                model.compose_op_id = model.compose_op_id.saturating_add(1);
                return Ok(vec![MediaEffect::CancelCompose(prev)]);
            }
            Ok(Vec::new())
        }
        MediaMsg::ComposeFinished {
            operation_id,
            result,
        } => {
            if operation_id != model.compose_op_id || !model.composing {
                return Ok(Vec::new());
            }
            model.composing = false;
            match result {
                Ok(raw) => match tessari_chat_engine::prompt::parse_prompt_package(&raw) {
                    Ok(pkg) => {
                        model.builder_preview = Some(pkg);
                        model.builder_error = None;
                    }
                    Err(e) => {
                        model.builder_preview = None;
                        model.builder_error = Some(format!(
                            "Could not parse prompt package ({e}). Your studio draft is unchanged — adjust the idea and compose again."
                        ));
                    }
                },
                Err(msg) => {
                    model.builder_preview = None;
                    model.builder_error = Some(msg);
                }
            }
            Ok(Vec::new())
        }
        MediaMsg::PreviewApplyPressed => {
            if let Some(pkg) = model.builder_preview.clone() {
                let supports_neg = model
                    .selected_catalog_row()
                    .map(|r| super::controls::supports_negative(&r.descriptor))
                    .unwrap_or(true);
                let mut next_mode = model.mode;
                super::composer::apply_package(
                    model.draft_mut(),
                    &pkg,
                    &mut next_mode,
                    supports_neg,
                );
                model.mode = next_mode;
                model.modality = next_mode.modality();
                model.last_modes[next_mode.modality().idx()] = next_mode;
                model.builder_preview = None;
            }
            Ok(Vec::new())
        }
        MediaMsg::PreviewDiscardPressed => {
            model.builder_preview = None;
            Ok(Vec::new())
        }
        MediaMsg::GalleryLoaded(items) => {
            model.gallery_items = items;
            Ok(Vec::new())
        }
        MediaMsg::GalleryFilterSelected(f) => {
            model.gallery_filter = f;
            model.gallery_page = 0;
            Ok(Vec::new())
        }
        MediaMsg::GalleryPageSelected(p) => {
            model.gallery_page = p;
            Ok(Vec::new())
        }
        MediaMsg::GalleryItemSelected(id) => {
            model.selected_item_id = Some(id);
            Ok(Vec::new())
        }
        MediaMsg::ReuseSettingsPressed { item_id } => {
            if let Some(item) = model
                .gallery_items
                .iter()
                .find(|it| it.id == item_id)
                .cloned()
            {
                model.modality = item.modality;
                model.mode = if item.modality == ModalityTab::Images {
                    if model.mode.modality() == ModalityTab::Images {
                        model.mode
                    } else {
                        StudioMode::CreateImages
                    }
                } else {
                    item.modality.default_mode()
                };
                model.last_modes[item.modality.idx()] = model.mode;
                let seed_fixed = SeedMode::Fixed(item.batch_seed);
                let d = model.draft_mut();
                d.prompt = item.prompt;
                d.negative_prompt = item.negative_prompt.unwrap_or_default();
                d.width = item.width;
                d.height = item.height;
                d.steps = item.steps;
                d.cfg = item.cfg;
                d.seed = seed_fixed;
            }
            Ok(Vec::new())
        }
        MediaMsg::UseAsReferencePressed { item_id } => {
            if let Some(item) = model
                .gallery_items
                .iter()
                .find(|it| it.id == item_id)
                .cloned()
            {
                if model.mode.max_source_images() == 0 {
                    model.modality = ModalityTab::Images;
                    model.mode = StudioMode::EditImage;
                    model.last_modes[0] = StudioMode::EditImage;
                }
                super::formflow::add_source_paths(model, vec![item.path]);
            }
            Ok(Vec::new())
        }
        MediaMsg::EditThisImagePressed { item_id } => {
            if let Some(item) = model
                .gallery_items
                .iter()
                .find(|it| it.id == item_id)
                .cloned()
            {
                model.modality = ModalityTab::Images;
                model.mode = StudioMode::EditImage;
                model.last_modes[0] = StudioMode::EditImage;
                let d = model.draft_mut();
                if !d.source_images.contains(&item.path) {
                    d.source_images.insert(0, item.path);
                    d.source_images.truncate(3);
                }
            }
            Ok(Vec::new())
        }
        MediaMsg::SaveItemAsPressed { item_id } => Ok(vec![MediaEffect::PromptSavePath(
            SavePurpose::SaveItemCopy { item_id },
        )]),
        MediaMsg::RevealItemPressed { item_id } => {
            let fx = model
                .gallery_items
                .iter()
                .find(|it| it.id == item_id)
                .map(|it| vec![MediaEffect::RevealPath(it.path.clone())])
                .unwrap_or_default();
            Ok(fx)
        }
        MediaMsg::PinToggled { item_id } => {
            if let Some(it) = model.gallery_items.iter_mut().find(|it| it.id == item_id) {
                it.pinned = !it.pinned;
            }
            Ok(Vec::new())
        }
        MediaMsg::ArchiveToggled { item_id } => {
            if let Some(it) = model.gallery_items.iter_mut().find(|it| it.id == item_id) {
                it.archived = !it.archived;
            }
            Ok(Vec::new())
        }
        MediaMsg::DeleteRequested { item_ids } => {
            model.delete_confirm_ids = item_ids
                .into_iter()
                .filter(|id| model.gallery_items.iter().any(|it| &it.id == id))
                .collect();
            Ok(Vec::new())
        }
        MediaMsg::DeleteCancelled => {
            model.delete_confirm_ids.clear();
            Ok(Vec::new())
        }
        MediaMsg::DeleteConfirmed => {
            if model.delete_confirm_ids.is_empty() {
                return Ok(Vec::new());
            }
            model.op_counter = model.op_counter.saturating_add(1);
            let item_ids = std::mem::take(&mut model.delete_confirm_ids);
            Ok(vec![MediaEffect::DeleteItems {
                item_ids,
                operation_id: model.op_counter,
            }])
        }
        MediaMsg::AudioPlayTogglePressed { item_id } => {
            let path = model
                .gallery_items
                .iter()
                .find(|it| it.id == item_id)
                .map(|it| it.path.clone());
            if model.audio_playing_id.as_deref() == Some(item_id.as_str()) {
                model.audio_playing_id = None;
                Ok(vec![MediaEffect::StopAudioPlayback])
            } else if let Some(p) = path {
                model.audio_playing_id = Some(item_id.clone());
                Ok(vec![MediaEffect::ToggleAudioPlayback { item_id, path: p }])
            } else {
                Ok(Vec::new())
            }
        }
        MediaMsg::AudioStopPressed => {
            model.audio_playing_id = None;
            Ok(vec![MediaEffect::StopAudioPlayback])
        }
        MediaMsg::AudioLoopToggled(v) => {
            model.audio_loop = v;
            Ok(vec![MediaEffect::SetPlayerLoop(v)])
        }
        MediaMsg::VideoScrubChanged {
            item_id,
            seconds_milli,
        } => {
            model.video_scrub_ms = seconds_milli;
            model.op_counter = model.op_counter.saturating_add(1);
            let fx = model
                .gallery_items
                .iter()
                .find(|it| it.id == item_id)
                .map(|it| {
                    vec![MediaEffect::ExtractVideoFrame {
                        item_id,
                        path: it.path.clone(),
                        seconds_milli,
                        operation_id: model.op_counter,
                    }]
                })
                .unwrap_or_default();
            Ok(fx)
        }
        MediaMsg::PlayVideoExternalPressed { item_id } => {
            let fx = model
                .gallery_items
                .iter()
                .find(|it| it.id == item_id)
                .map(|it| vec![MediaEffect::OpenExternalPath(it.path.clone())])
                .unwrap_or_default();
            Ok(fx)
        }
        MediaMsg::ExportZipPressed => Ok(vec![MediaEffect::PromptSavePath(SavePurpose::ExportZip)]),
        other => Err(other),
    }
}
