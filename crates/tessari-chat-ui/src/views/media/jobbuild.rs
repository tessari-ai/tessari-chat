//! Pure conversion from Studio draft + model capabilities into typed engine `MediaJob`.

use tessari_chat_engine::contract::{ModelDescriptor, ModelFileSpec};
use tessari_chat_engine::job::{JobId, SeedSpec};
use tessari_chat_engine::session::{
    AudioMode, AudioRequest, MediaJob, MediaJobSpec, ModelRef, PhotoMode, PhotoRequest, VideoMode,
    VideoRequest,
};

use super::draft::DraftForm;
use super::model::{MediaStudioModel, SeedMode, StudioMode};

pub fn job_from_draft(
    draft: &DraftForm,
    mode: StudioMode,
    descriptor: &ModelDescriptor,
    job_id_str: &str,
    batch_seed: u64,
    files: Vec<ModelFileSpec>,
) -> Result<MediaJob, String> {
    let limit = mode.max_source_images();
    if limit > 0 && draft.source_images.len() > limit {
        return Err(format!(
            "{} allows at most {limit} source images, got {}",
            mode.label(),
            draft.source_images.len()
        ));
    }
    let job_id = JobId::parse(job_id_str).map_err(|e| e.to_string())?;
    let fixed_seed = match draft.seed {
        SeedMode::Fixed(s) => s,
        SeedMode::Random => batch_seed,
    };
    let seed = SeedSpec::Fixed(fixed_seed);
    let neg = if draft.turbo
        || !super::controls::supports_negative(descriptor)
        || draft.negative_prompt.trim().is_empty()
    {
        None
    } else {
        Some(draft.negative_prompt.clone())
    };

    let spec = match mode.modality() {
        super::model::ModalityTab::Images => {
            let pmode = if matches!(mode, StudioMode::EditImage | StudioMode::BatchPhotoEdit) {
                PhotoMode::ImageEdit
            } else {
                PhotoMode::TextToImage
            };
            MediaJobSpec::Photo(PhotoRequest {
                mode: pmode,
                prompt: draft.prompt.clone(),
                negative_prompt: neg,
                width: draft.width,
                height: draft.height,
                steps: draft.steps,
                cfg: draft.cfg,
                seed,
            })
        }
        super::model::ModalityTab::Videos => {
            let vmode = if mode == StudioMode::EditVideo {
                VideoMode::EditVideo
            } else {
                VideoMode::TextToVideo
            };
            let frames =
                super::controls::duration_options(&[draft.video_target_ms], draft.video_fps, 4, 1)
                    .first()
                    .map(|o| o.frames)
                    .unwrap_or(33);
            MediaJobSpec::Video(VideoRequest {
                mode: vmode,
                prompt: draft.prompt.clone(),
                negative_prompt: neg,
                width: draft.width,
                height: draft.height,
                frames,
                fps: draft.video_fps,
                steps: draft.steps,
                cfg: draft.cfg,
                seed,
            })
        }
        super::model::ModalityTab::Audios => {
            let amode = match mode {
                StudioMode::Music => AudioMode::Music,
                StudioMode::SoundEffects => AudioMode::SoundEffect,
                _ => AudioMode::Speech,
            };
            let is_speech = amode == AudioMode::Speech;
            MediaJobSpec::Audio(AudioRequest {
                mode: amode,
                text_or_prompt: draft.prompt.clone(),
                language: if is_speech || amode == AudioMode::Music {
                    Some(draft.language.clone())
                } else {
                    None
                },
                voice: if is_speech {
                    Some(draft.voice.clone())
                } else {
                    None
                },
                style_instruct: if draft.style_instruct.trim().is_empty() {
                    None
                } else {
                    Some(draft.style_instruct.clone())
                },
                duration_sec: if is_speech {
                    None
                } else {
                    Some(f64::from(draft.duration_sec))
                },
                steps: draft.steps,
                seed,
            })
        }
    };
    Ok(MediaJob {
        job_id,
        target_model: ModelRef {
            family_id: descriptor.family_id.clone(),
            model_id: descriptor.model_id.clone(),
        },
        task: mode.task_kind(),
        spec,
        files,
        runs: draft.runs,
    })
}

pub fn job_from_model(
    model: &MediaStudioModel,
    job_id_str: &str,
    batch_seed: u64,
) -> Result<MediaJob, String> {
    let row = model
        .selected_catalog_row()
        .ok_or_else(|| "no model selected".to_string())?;
    let files: Vec<ModelFileSpec> = row
        .local_paths
        .iter()
        .map(|p| ModelFileSpec {
            slot_key: "dit".to_string(),
            path: p.clone(),
            expected_sha256: None,
            expected_bytes: None,
        })
        .collect();
    job_from_draft(
        model.draft(),
        model.mode,
        &row.descriptor,
        job_id_str,
        batch_seed,
        files,
    )
}
