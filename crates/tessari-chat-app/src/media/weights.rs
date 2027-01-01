//! Local media weight resolution against declared `WeightSlotSpec` slots (symlink-safe, validated).

use std::path::{Path, PathBuf};

use tessari_chat_engine::contract::{
    validate_files_for_slots, FamilyId, ModelDescriptor, ModelFileSpec, WeightFormat, WeightRole,
    WeightSlotSpec,
};
use tessari_chat_engine::discovery::match_known_media_file;
use tessari_chat_types::media_models::media_models_root;

fn weight_format_for(path: &Path) -> Option<WeightFormat> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "gguf" => Some(WeightFormat::Gguf),
        "safetensors" => Some(WeightFormat::Safetensors),
        "pt" | "pth" => Some(WeightFormat::TorchPt),
        _ => None,
    }
}

fn classify_local(path: &Path) -> (Option<WeightFormat>, Option<String>) {
    let fmt = weight_format_for(path);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    (fmt, match_known_media_file(&name).map(str::to_string))
}

fn walk_weights(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            let dname = entry.file_name().to_string_lossy().into_owned();
            if dname.starts_with('.')
                || matches!(
                    dname.as_str(),
                    "db" | "engines" | "logs" | "skills" | "system-skills"
                )
            {
                continue;
            }
            walk_weights(&path, depth.saturating_sub(1), out);
        } else if ft.is_file() && weight_format_for(&path).is_some() {
            out.push(path);
        }
    }
}

pub(crate) fn candidate_weight_files(models_root: &Path, family: &FamilyId) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    walk_weights(&media_models_root(models_root), 10, &mut paths);
    walk_weights(models_root, 5, &mut paths);
    paths.sort();
    paths.dedup();
    let fid_str = family.as_str();
    paths
        .into_iter()
        .filter(|p| {
            let (_, hint) = classify_local(p);
            if let Some(h) = hint {
                return h == fid_str;
            }
            // User-placed files inside typed media sections: allow when path mentions family stem
            // and is not matched to another known family.
            p.components().any(|c| {
                let s = c.as_os_str().to_string_lossy().to_ascii_lowercase();
                !matches!(
                    s.as_str(),
                    "media" | "models" | "photo" | "video" | "audio" | "speech" | "other"
                ) && (s.contains("diffusion_models")
                    || s.contains("text_encoders")
                    || s.contains("vae")
                    || s.contains("loras")
                    || fid_matches_stem(&s, fid_str))
            })
        })
        .collect()
}

fn fid_matches_stem(path_seg: &str, fid: &str) -> bool {
    let short = fid.split('-').next().unwrap_or(fid);
    path_seg.contains(fid) || (short.len() >= 4 && path_seg.contains(short))
}

fn role_score(role: WeightRole, slot_key: &str, name_low: &str) -> i32 {
    let mut score = 0;
    if name_low.contains(slot_key) {
        score += 12;
    }
    let tokens: &[&str] = match role {
        WeightRole::Denoiser => &["dit", "denoiser", "transformer", "unet"],
        WeightRole::Vae => &["vae"],
        WeightRole::TextEncoder => &["text_encoder", "text-encoder", "t5", "clip", "qwen3", "_te"],
        WeightRole::AudioCodec => &["s3gen", "audio_codec", "codec"],
        WeightRole::Vocoder => &["vocoder", "ve."],
        WeightRole::Tokenizer => &["tokenizer", "conds"],
        WeightRole::PlannerLm => &["t3", "planner"],
        WeightRole::VisionTower => &["vision_tower", "vit"],
        WeightRole::VisionProjector => &["projector", "mmproj"],
        WeightRole::LoraAdapter => &["lora"],
        WeightRole::Other => &["conds", "weight", "model"],
    };
    for t in tokens {
        if name_low.contains(t) {
            score += 6;
        }
    }
    if name_low.contains("lora") && role != WeightRole::LoraAdapter {
        score -= 20;
    }
    if name_low.contains("vae") && role != WeightRole::Vae {
        score -= 8;
    }
    score
}

fn slot_satisfied(slot: &WeightSlotSpec, files: &[ModelFileSpec]) -> usize {
    files.iter().filter(|f| f.slot_key == slot.key).count()
}

pub(crate) fn resolve_files_for_load(
    descriptor: &ModelDescriptor,
    spec_files: &[ModelFileSpec],
    models_root: &Path,
) -> Result<Vec<ModelFileSpec>, String> {
    if !spec_files.is_empty() {
        validate_files_for_slots(&descriptor.slots, spec_files).map_err(|e| e.to_string())?;
        return Ok(spec_files.to_vec());
    }
    let candidates = candidate_weight_files(models_root, &descriptor.family_id);
    if candidates.is_empty() {
        return Err(format!(
            "No local weights found for {} under {} — use Download or place weight files in models/media.",
            descriptor.display_name,
            models_root.display()
        ));
    }

    let mut chosen: Vec<ModelFileSpec> = Vec::new();
    let mut used: Vec<PathBuf> = Vec::new();
    for slot in &descriptor.slots {
        let want_min = usize::from(slot.min_files);
        let want_max = usize::from(slot.max_files.max(slot.min_files).max(1));
        let target = want_min.max(1).min(want_max);
        let mut scored: Vec<(i32, PathBuf)> = candidates
            .iter()
            .filter(|p| !used.contains(p))
            .filter(|p| {
                weight_format_for(p)
                    .map(|f| slot.formats.contains(&f))
                    .unwrap_or(false)
            })
            .map(|p| {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                (role_score(slot.role, &slot.key, &name), p.clone())
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, p) in scored.into_iter().take(target) {
            used.push(p.clone());
            chosen.push(ModelFileSpec {
                slot_key: slot.key.clone(),
                path: p,
                expected_sha256: None,
                expected_bytes: None,
            });
        }
        if want_min > 0 && slot_satisfied(slot, &chosen) < want_min {
            break;
        }
    }
    validate_files_for_slots(&descriptor.slots, &chosen).map_err(|e| {
        format!(
            "Local weights incomplete for {} ({e}) — download missing components or add local folder.",
            descriptor.display_name
        )
    })?;
    Ok(chosen)
}

pub(crate) fn local_paths_for_family(models_root: &Path, family: &FamilyId) -> Vec<PathBuf> {
    candidate_weight_files(models_root, family)
}
