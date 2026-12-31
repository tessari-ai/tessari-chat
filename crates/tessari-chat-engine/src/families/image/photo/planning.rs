//! Pure job/frame list construction from `PhotoPlan` via prompt builders.

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::prompt::{
    auto_latent_size, build_photo_jobs, edit_full_prompt, generate_full_prompt, photo_slot_texts,
    validate_batch_image_count, validate_edit_image_count, PhotoJobPlanInput,
};

use super::request::{PhotoPlan, PhotoPlanMode};

/// One planned job before runtime frame-0 anchor binding.
pub(crate) struct PlannedJob {
    pub(crate) job_index: u32,
    pub(crate) full_prompt: String,
    pub(crate) base_prompt_without_style_anchor: String,
    pub(crate) scene_prompt: String,
    pub(crate) negative_text: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) input_refs: Vec<PathBuf>,
}

/// Compute packed target latent token count `(height/16) * (width/16)`.
pub(crate) fn target_tokens_for(width: u32, height: u32) -> Result<u64> {
    if width == 0 || height == 0 || !width.is_multiple_of(32) || !height.is_multiple_of(32) {
        return Err(Error::validation(
            "photo width and height must be positive multiples of 32 (even H/16 and W/16 latent tokens)",
        ));
    }
    Ok(u64::from(width / 16) * u64::from(height / 16))
}

fn header_dimensions(path: &Path) -> Result<(u32, u32)> {
    let reader = image::ImageReader::open(path)?;
    let reader = reader
        .with_guessed_format()
        .map_err(|e| Error::validation(format!("image format guess failed: {e}")))?;
    reader.into_dimensions().map_err(|e| {
        Error::validation(format!(
            "cannot read image header dimensions {}: {e}",
            path.display()
        ))
    })
}

/// Build the ordered planned jobs, validating count limits before any runner call.
pub(crate) fn build_planned_jobs(plan: &PhotoPlan) -> Result<Vec<PlannedJob>> {
    if matches!(plan.mode, PhotoPlanMode::BatchEdit) {
        validate_batch_image_count(plan.refs.len())?;
    }
    if matches!(plan.mode, PhotoPlanMode::Edit) {
        validate_edit_image_count(plan.refs.len())?;
    }
    let mode_label = plan.mode.prompt_mode_label();
    let mut out = Vec::new();

    match plan.mode {
        PhotoPlanMode::Edit => {
            let n = if plan.count == 0 {
                1usize
            } else {
                usize::try_from(plan.count.min(20)).unwrap_or(1)
            };
            target_tokens_for(plan.width, plan.height)?;
            for i in 0..n {
                let idx = u32::try_from(i).map_err(|_| Error::validation("job index overflow"))?;
                let scene = plan.scenes.get(i).map(String::as_str).unwrap_or("");
                let scene_prompt = if scene.is_empty() {
                    plan.base_prompt.clone()
                } else {
                    scene.to_string()
                };
                let p = edit_full_prompt(&scene_prompt, &plan.base_prompt, &mode_label, false);
                out.push(PlannedJob {
                    job_index: idx,
                    full_prompt: p.clone(),
                    base_prompt_without_style_anchor: p,
                    scene_prompt,
                    negative_text: plan.negative_text.clone(),
                    width: plan.width,
                    height: plan.height,
                    input_refs: plan.refs.clone(),
                });
            }
            Ok(out)
        }
        PhotoPlanMode::BatchEdit => {
            for (i, src) in plan.refs.iter().enumerate() {
                let idx = u32::try_from(i).map_err(|_| Error::validation("job index overflow"))?;
                let (ow, oh) = header_dimensions(src)?;
                let (w, h) = auto_latent_size(&plan.size_label, ow, oh);
                target_tokens_for(w, h)?;
                let scene_prompt = plan.base_prompt.clone();
                let p = edit_full_prompt(&scene_prompt, &plan.base_prompt, &mode_label, false);
                out.push(PlannedJob {
                    job_index: idx,
                    full_prompt: p.clone(),
                    base_prompt_without_style_anchor: p,
                    scene_prompt,
                    negative_text: plan.negative_text.clone(),
                    width: w,
                    height: h,
                    input_refs: vec![src.clone()],
                });
            }
            Ok(out)
        }
        _ => {
            let eff_count = if matches!(plan.mode, PhotoPlanMode::Photoshoot) && plan.count == 0 {
                20
            } else if plan.count == 0 {
                1
            } else {
                plan.count
            };
            let slots = photo_slot_texts(&mode_label, eff_count, &plan.scenes);
            let (jobs, neg_eff) = build_photo_jobs(&PhotoJobPlanInput {
                base_prompt: plan.base_prompt.clone(),
                negative_text: plan.negative_text.clone(),
                scenes: slots,
                mode: mode_label.clone(),
                style: plan.style.clone(),
                composition_variety: plan.composition_variety,
                cfg: plan.cfg,
            });
            target_tokens_for(plan.width, plan.height)?;
            for (i, j) in jobs.into_iter().enumerate() {
                let idx = u32::try_from(i).map_err(|_| Error::validation("job index overflow"))?;
                let full = generate_full_prompt(&j, &plan.base_prompt, &mode_label, None, None).0;
                out.push(PlannedJob {
                    job_index: idx,
                    full_prompt: full,
                    base_prompt_without_style_anchor: j.clone(),
                    scene_prompt: j,
                    negative_text: neg_eff.clone(),
                    width: plan.width,
                    height: plan.height,
                    input_refs: plan.refs.clone(),
                });
            }
            Ok(out)
        }
    }
}
