//! Shared helpers for live Qwen-Image-2.1 real-weight smoke checks (test-only).

use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::media_io::{read_recipe_png, ImageRecipe};
use crate::progress::ProgressSnapshot;
use crate::prompt::data;
use crate::CancelToken;

use super::accelerator::{
    chatrlabs_turbo_8step_with_lora, AccelerationConfig, AccelerationMode, TURBO_PROFILE_ID,
};
use super::paths::{default_media_photo_root, Qwen21ModelPaths};
use super::pipeline::{Qwen21EngineConfig, Qwen21PhotoEngine};
use super::request::{PhotoPlan, SeriesOutcome, SeriesStatus};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct SmokeManifest {
    pub name: String,
    pub png_paths: Vec<String>,
    pub thumb_paths: Vec<String>,
    pub stddevs: Vec<f64>,
    pub seeds: Vec<u64>,
    pub batch_seeds: Vec<u64>,
    pub index_in_batch: Vec<u32>,
    pub anchor_source_ids: Vec<Option<String>>,
    pub modes: Vec<String>,
    pub steps: Vec<u32>,
    pub pairwise_diffs: Vec<f64>,
    pub diff_vs_main_ref: Option<f64>,
    pub note: String,
}

pub(crate) fn smoke_root(name: &str) -> Result<PathBuf> {
    let base = std::env::var_os("TESSARI_QWEN21_SMOKE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("tessari-qwen21-smokes"));
    let dir = base.join(name);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub(crate) fn lora_path() -> PathBuf {
    default_media_photo_root()
        .join("loras")
        .join(data::TURBO_LORA)
}

pub(crate) fn default_paths() -> Result<Qwen21ModelPaths> {
    let paths = Qwen21ModelPaths::from_media_root(&default_media_photo_root());
    for p in [
        &paths.dit_gguf,
        &paths.te_safetensors,
        &paths.vae_safetensors,
        &paths.tokenizer_json,
    ] {
        if !p.is_file() {
            return Err(Error::WeightsNotFound {
                name: p.display().to_string(),
            });
        }
    }
    Ok(paths)
}

pub(crate) fn turbo_accel() -> Result<AccelerationConfig> {
    let lora = lora_path();
    if !lora.is_file() {
        return Err(Error::WeightsNotFound {
            name: lora.display().to_string(),
        });
    }
    Ok(AccelerationConfig {
        mode: AccelerationMode::Profile(chatrlabs_turbo_8step_with_lora(lora)),
        steps_override: None,
        cfg_override: None,
        lora_strength_override: None,
    })
}

pub(crate) fn render_plan(paths: &Qwen21ModelPaths, plan: PhotoPlan) -> Result<SeriesOutcome> {
    let mut engine = Qwen21PhotoEngine::load(paths, Qwen21EngineConfig::default())?;
    let cancel = CancelToken::new();
    let mut sink = |_s: ProgressSnapshot| {};
    engine.render_series(plan, &cancel, &mut sink)
}

fn open_rgb(path: &Path) -> Result<image::RgbImage> {
    image::open(path)
        .map(|img| img.to_rgb8())
        .map_err(|e| Error::validation(format!("open rgb png {}: {e}", path.display())))
}

fn luma(p: &image::Rgb<u8>) -> f64 {
    0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
}

pub(crate) fn gray_stddev(path: &Path) -> Result<f64> {
    let rgb = open_rgb(path)?;
    let count = u64::from(rgb.width())
        .checked_mul(u64::from(rgb.height()))
        .ok_or_else(|| Error::validation("pixel count overflow"))?;
    if count == 0 {
        return Err(Error::validation("zero pixel image"));
    }
    let n = count
        .to_f64()
        .ok_or_else(|| Error::validation("pixel count to f64"))?;
    let mean = rgb.pixels().map(luma).sum::<f64>() / n;
    let sq: f64 = rgb
        .pixels()
        .map(|p| {
            let d = luma(p) - mean;
            d * d
        })
        .sum();
    Ok((sq / n).sqrt())
}

pub(crate) fn mean_abs_diff(a: &Path, b: &Path) -> Result<f64> {
    let ia = open_rgb(a)?;
    let ib = open_rgb(b)?;
    if ia.dimensions() != ib.dimensions() {
        return Err(Error::validation(format!(
            "mean_abs_diff dims differ {:?} vs {:?}",
            ia.dimensions(),
            ib.dimensions()
        )));
    }
    let n = u64::from(ia.width())
        .checked_mul(u64::from(ia.height()))
        .and_then(|v| v.checked_mul(3))
        .and_then(|v| v.to_f64())
        .ok_or_else(|| Error::validation("channel count conversion"))?;
    let mut acc = 0.0f64;
    for (pa, pb) in ia.pixels().zip(ib.pixels()) {
        for c in 0usize..3 {
            acc += (f64::from(pa[c]) - f64::from(pb[c])).abs();
        }
    }
    Ok(acc / n)
}

pub(crate) fn require_completed(outcome: &SeriesOutcome, expected_items: usize) -> Result<()> {
    if outcome.status != SeriesStatus::Completed || !outcome.failures.is_empty() {
        return Err(Error::conflict(format!(
            "expected clean completed series, got status {:?} with {} failures: {:?}",
            outcome.status,
            outcome.failures.len(),
            outcome.failures
        )));
    }
    assert_eq!(outcome.items.len(), expected_items, "unexpected item count");
    for item in &outcome.items {
        assert!(
            item.path.is_file(),
            "missing main png {}",
            item.path.display()
        );
        let tp = item
            .thumb_path
            .as_ref()
            .ok_or_else(|| Error::validation("missing thumb_path in item"))?;
        assert!(tp.is_file(), "missing thumb file {}", tp.display());
        let timg = image::open(tp).map_err(|e| Error::validation(format!("open thumb: {e}")))?;
        assert!(
            timg.width().max(timg.height()) <= 256,
            "thumb max side exceeds 256"
        );
    }
    Ok(())
}

pub(crate) fn recipe_of(path: &Path) -> Result<ImageRecipe> {
    read_recipe_png(path)?.ok_or_else(|| {
        Error::validation(format!(
            "tessari recipe chunk missing in {}",
            path.display()
        ))
    })
}

pub(crate) fn check_metal_nonblank(r: &ImageRecipe, png: &Path, min_std: f64) -> Result<f64> {
    assert_eq!(r.engine.device_backend, "metal", "expected Metal backend");
    assert!(
        r.engine.synthetic_media,
        "software-generated provenance flag"
    );
    let sd = gray_stddev(png)?;
    assert!(sd >= min_std, "image stddev {sd} below threshold {min_std}");
    Ok(sd)
}

pub(crate) fn assert_turbo_recipe(r: &ImageRecipe, png: &Path, w: u32, h: u32) -> Result<f64> {
    assert_eq!((r.width, r.height), (w, h));
    assert_eq!(r.steps, 8, "Turbo profile must run 8 steps");
    assert_eq!(r.acceleration_mode, "profile");
    assert_eq!(r.accelerator_profile_id.as_deref(), Some(TURBO_PROFILE_ID));
    assert_eq!(r.loras.len(), 1, "Turbo LoRA must be recorded");
    check_metal_nonblank(r, png, 10.0)
}

pub(crate) fn summarize_series(
    name: &str,
    outcome: &SeriesOutcome,
    note: &str,
) -> Result<(SmokeManifest, Vec<ImageRecipe>)> {
    let mut m = SmokeManifest {
        name: name.to_string(),
        png_paths: Vec::new(),
        thumb_paths: Vec::new(),
        stddevs: Vec::new(),
        seeds: Vec::new(),
        batch_seeds: Vec::new(),
        index_in_batch: Vec::new(),
        anchor_source_ids: Vec::new(),
        modes: Vec::new(),
        steps: Vec::new(),
        pairwise_diffs: Vec::new(),
        diff_vs_main_ref: None,
        note: note.to_string(),
    };
    let mut recipes = Vec::with_capacity(outcome.items.len());
    for item in &outcome.items {
        let r = recipe_of(&item.path)?;
        let tp = item
            .thumb_path
            .as_ref()
            .ok_or_else(|| Error::validation("item thumb_path required"))?;
        m.png_paths.push(item.path.to_string_lossy().to_string());
        m.thumb_paths.push(tp.to_string_lossy().to_string());
        m.stddevs.push(gray_stddev(&item.path)?);
        m.seeds.push(r.seed);
        m.batch_seeds.push(r.batch_seed);
        m.index_in_batch.push(r.index_in_batch);
        m.anchor_source_ids.push(r.anchor_source_id.clone());
        m.modes.push(r.mode.clone());
        m.steps.push(r.steps);
        recipes.push(r);
    }
    Ok((m, recipes))
}

pub(crate) fn write_manifest(dir: &Path, m: &SmokeManifest) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(m)
        .map_err(|e| Error::validation(format!("serialize smoke manifest: {e}")))?;
    std::fs::write(dir.join("manifest.json"), bytes)?;
    Ok(())
}

pub(crate) fn read_manifest(path: &Path) -> Result<SmokeManifest> {
    let bytes = std::fs::read(path)?;
    serde_json::from_slice(&bytes)
        .map_err(|e| Error::validation(format!("parse manifest {}: {e}", path.display())))
}
