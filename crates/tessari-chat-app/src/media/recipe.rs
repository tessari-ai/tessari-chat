//! Pure `Artifact` + `JobRequest` -> `GalleryItem` recipe mapping and gallery file placement.

use std::path::{Path, PathBuf};

use tessari_chat_engine::contract::{Artifact, ArtifactKind, JobPayload, JobRequest, MediaMeta};
use tessari_chat_ui::views::media::manifest::{copy_export_bytes, GalleryItem};
use tessari_chat_ui::views::media::model::ModalityTab;

#[derive(Clone, Debug)]
pub(crate) struct ArtifactPlacement {
    pub path: PathBuf,
    pub thumb_path: Option<PathBuf>,
    pub poster_path: Option<PathBuf>,
    pub item_index: u32,
}

pub(crate) fn safe_stem(raw: &str) -> String {
    let s: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect();
    if s.is_empty() {
        "media-item".to_string()
    } else {
        s
    }
}

pub(crate) fn persist_artifact_files(
    art: &Artifact,
    gallery_root: &Path,
) -> Result<(PathBuf, Option<PathBuf>, Option<PathBuf>), String> {
    std::fs::create_dir_all(gallery_root).map_err(|e| e.to_string())?;
    let short_hash: String = art.sha256.chars().take(8).collect();
    let stem = format!("{}-{}", safe_stem(&art.id), short_hash);
    let ext = art
        .path
        .extension()
        .map(|e| {
            e.to_string_lossy()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .collect::<String>()
                .to_ascii_lowercase()
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "bin".to_string());
    let dest = gallery_root.join(format!("{stem}.{ext}"));
    copy_export_bytes(&art.path, &dest)?;
    let thumb = match &art.thumb_path {
        Some(tp)
            if std::fs::symlink_metadata(tp)
                .map(|m| m.is_file())
                .unwrap_or(false) =>
        {
            let td = gallery_root.join(format!("{stem}.thumb.png"));
            copy_export_bytes(tp, &td).map(|_| Some(td))?
        }
        _ => None,
    };
    if std::fs::symlink_metadata(&art.recipe_path)
        .map(|m| m.is_file())
        .unwrap_or(false)
    {
        let rd = gallery_root.join(format!("{stem}.recipe.json"));
        let _ = copy_export_bytes(&art.recipe_path, &rd);
    }
    let poster = match art.kind {
        ArtifactKind::Video => thumb.clone(),
        _ => None,
    };
    Ok((dest, thumb, poster))
}

fn ratio_secs(numer: u64, denom: u64) -> f64 {
    if denom == 0 {
        return 0.0;
    }
    let whole = numer / denom;
    let rem = numer % denom;
    let nanos = rem.saturating_mul(1_000_000_000) / denom;
    std::time::Duration::new(whole, u32::try_from(nanos).unwrap_or(0)).as_secs_f64()
}

pub(crate) fn build_gallery_item(
    art: &Artifact,
    request: &JobRequest,
    model_label: &str,
    quant_label: &str,
    place: &ArtifactPlacement,
) -> GalleryItem {
    let ms_dur = std::time::Duration::from_millis(art.duration_ms).as_secs_f64();
    let (prompt, neg, w, h, steps, cfg, dsec) = match &request.payload {
        JobPayload::Image(p) => (
            p.prompt.clone(),
            p.negative_prompt.clone(),
            p.width,
            p.height,
            p.steps,
            p.cfg,
            0.0,
        ),
        JobPayload::Video(p) => {
            let d = if p.fps > 0 {
                f64::from(p.frames) / f64::from(p.fps)
            } else {
                0.0
            };
            (
                p.prompt.clone(),
                p.negative_prompt.clone(),
                p.width,
                p.height,
                p.steps,
                p.cfg,
                d,
            )
        }
        JobPayload::Speech(p) => (p.text.clone(), None, 0, 0, 0, p.cfg_weight, ms_dur),
        JobPayload::Music(p) => (p.tags.clone(), None, 0, 0, p.steps, 0.0, p.duration_sec),
        JobPayload::Sfx(p) => (
            p.prompt.clone(),
            p.negative_prompt.clone(),
            0,
            0,
            p.steps,
            0.0,
            p.duration_sec,
        ),
    };
    let (sr, ch, exact_d) = match &art.meta {
        MediaMeta::Audio {
            sample_rate,
            channels,
            samples,
        } => (
            Some(*sample_rate),
            Some(*channels),
            if *sample_rate > 0 {
                ratio_secs(*samples, u64::from(*sample_rate))
            } else {
                dsec
            },
        ),
        _ => (None, None, dsec),
    };
    let modality = match art.kind {
        ArtifactKind::Image => ModalityTab::Images,
        ArtifactKind::Video => ModalityTab::Videos,
        ArtifactKind::Audio => ModalityTab::Audios,
    };
    GalleryItem {
        id: art.id.clone(),
        job_id: request.job_id.as_str().to_string(),
        path: place.path.clone(),
        thumb_path: place.thumb_path.clone(),
        poster_path: place.poster_path.clone(),
        prompt,
        negative_prompt: neg,
        batch_seed: art.batch_seed,
        item_seed: art.item_seed,
        item_index: place.item_index,
        width: w,
        height: h,
        steps,
        cfg,
        model_label: model_label.to_string(),
        quant_label: quant_label.to_string(),
        lora_label: "None".to_string(),
        style_text: String::new(),
        anchor_label: "None".to_string(),
        duration_sec: exact_d,
        modality,
        is_complete: true,
        pinned: false,
        archived: false,
        sample_rate: sr,
        channels: ch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tessari_chat_engine::contract::{FamilyId, ImageParams, JobPayload, JobRequest, TaskKind};
    use tessari_chat_engine::job::{JobId, SeedSpec};

    #[test]
    fn gallery_item_records_batch_seed_distinct_from_item_seed_and_audio_meta(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let art = Artifact {
            id: "shot-1".into(),
            kind: ArtifactKind::Image,
            path: PathBuf::from("src/shot-1.png"),
            thumb_path: None,
            recipe_path: PathBuf::from("src/shot-1.recipe.json"),
            batch_seed: 4242,
            item_seed: 9999,
            duration_ms: 0,
            sha256: "ab".repeat(32),
            meta: MediaMeta::Image {
                width: 1024,
                height: 1024,
            },
        };
        let req = JobRequest {
            job_id: JobId::parse("job-recipe-1")?,
            family_id: FamilyId::new("qwen-image-2.1")?,
            task: TaskKind::TextToImage,
            files: Vec::new(),
            payload: JobPayload::Image(ImageParams {
                prompt: "lighthouse".into(),
                negative_prompt: Some("blur".into()),
                width: 1024,
                height: 1024,
                steps: 8,
                cfg: 1.0,
                seed: SeedSpec::Fixed(9999),
                variations: 1,
            }),
        };
        let place = ArtifactPlacement {
            path: PathBuf::from("gallery/shot-1.png"),
            thumb_path: None,
            poster_path: None,
            item_index: 0,
        };
        let item = build_gallery_item(&art, &req, "Qwen", "Q5_K_M", &place);
        assert_eq!(item.batch_seed, 4242);
        assert_eq!(item.item_seed, 9999);
        assert_eq!(item.prompt, "lighthouse");
        assert_eq!(item.width, 1024);
        assert_eq!(item.modality, ModalityTab::Images);
        Ok(())
    }
}
