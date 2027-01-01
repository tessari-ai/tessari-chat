//! Capability-driven field/mode filtering and formatting helpers (pure).

use tessari_chat_engine::contract::{ModelDescriptor, TaskKind};

use super::model::{ModalityTab, StudioMode};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolutionOption {
    pub width: u32,
    pub height: u32,
    pub dims_label: String,
    pub mp_label: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurationOption {
    pub target_ms: u32,
    pub frames: u32,
    pub seconds_label: String,
    pub frames_label: String,
}

pub fn aspect_presets() -> Vec<(&'static str, u32, u32)> {
    vec![
        ("Square 1:1", 1024, 1024),
        ("Photo 4:3", 1184, 864),
        ("Landscape 3:2", 1152, 768),
        ("Widescreen 16:9", 1344, 768),
        ("Ultrawide 21:9", 1344, 576),
        ("Instagram 4:5", 1024, 1280),
        ("Story 9:16", 864, 1536),
        ("Custom", 0, 0),
    ]
}

pub fn modes_for_model(tab: ModalityTab, model: Option<&ModelDescriptor>) -> Vec<StudioMode> {
    let all = StudioMode::all_for_tab(tab);
    match model {
        None => all,
        Some(desc) => all
            .into_iter()
            .filter(|m| desc.tasks.contains(&m.task_kind()))
            .collect(),
    }
}

pub fn supports_negative(descriptor: &ModelDescriptor) -> bool {
    if !descriptor.controls.is_empty() {
        return descriptor.controls.iter().any(|c| {
            matches!(
                c.key.as_str(),
                "negative_prompt" | "negative" | "guidance_scale" | "cfg"
            )
        });
    }
    descriptor.tasks.iter().any(|t| {
        matches!(
            t,
            TaskKind::TextToImage | TaskKind::ImageEdit | TaskKind::ImageReference
        )
    })
}

pub fn mp_label(w: u32, h: u32) -> String {
    let mp = f64::from(w) * f64::from(h) / 1_000_000.0;
    format!("{mp:.1} MP")
}

pub fn gb_label(bytes: u64) -> String {
    // Decimal string parse avoids lossy `u64 as f64` cast and stays exact for byte counts.
    let raw = bytes.to_string().parse::<f64>().unwrap_or(0.0);
    format!("{:.2} GB", raw / 1_000_000_000.0)
}

fn snap_nearest(v: u32, m: u32) -> u32 {
    let m64 = u64::from(m.max(1));
    let v64 = u64::from(v);
    let n = (v64.saturating_add(m64 / 2) / m64).saturating_mul(m64);
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn snap_bounds(min_dim: u32, max_dim: u32, m: u32) -> (u32, u32) {
    let m64 = u64::from(m.max(1));
    let lo64 = u64::from(min_dim)
        .saturating_add(m64.saturating_sub(1))
        .saturating_div(m64)
        .saturating_mul(m64);
    let hi64 = u64::from(max_dim).saturating_div(m64).saturating_mul(m64);
    let lo = u32::try_from(lo64)
        .unwrap_or(u32::MAX)
        .min(u32::try_from(hi64).unwrap_or(u32::MAX));
    let hi = u32::try_from(hi64).unwrap_or(u32::MAX).max(lo);
    (lo, hi)
}

pub fn resolution_options(
    base_w: u32,
    base_h: u32,
    dim_multiple: u32,
    min_dim: u32,
    max_dim: u32,
) -> Vec<ResolutionOption> {
    let m = dim_multiple.max(1);
    let (lo, hi) = snap_bounds(min_dim, max_dim, m);
    let mut raw: Vec<(u32, u32)> = vec![(base_w, base_h)];
    for (_, w, h) in aspect_presets() {
        if w > 0 && h > 0 {
            raw.push((w, h));
        }
    }
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for (w, h) in raw {
        let ws = snap_nearest(w, m).clamp(lo, hi);
        let hs = snap_nearest(h, m).clamp(lo, hi);
        if !pairs.contains(&(ws, hs)) {
            pairs.push((ws, hs));
        }
    }
    if pairs.is_empty() {
        pairs.push((lo, lo));
    }
    pairs
        .into_iter()
        .map(|(width, height)| ResolutionOption {
            width,
            height,
            dims_label: format!("{width} × {height}"),
            mp_label: mp_label(width, height),
        })
        .collect()
}

pub fn duration_options(
    targets_ms: &[u32],
    fps: u32,
    step_frames: u32,
    offset_frames: u32,
) -> Vec<DurationOption> {
    let step = u64::from(step_frames).max(1);
    let off = u64::from(offset_frames);
    targets_ms
        .iter()
        .map(|&ms| {
            let raw = (u64::from(ms)
                .saturating_mul(u64::from(fps))
                .saturating_add(500))
                / 1000;
            let k = raw.saturating_sub(off).saturating_add(step / 2) / step;
            let frames64 = k.saturating_mul(step).saturating_add(off);
            let frames = u32::try_from(frames64).unwrap_or(u32::MAX);
            DurationOption {
                target_ms: ms,
                frames,
                seconds_label: format!("{}.{}s", ms / 1000, (ms % 1000) / 100),
                frames_label: format!("{frames} frames"),
            }
        })
        .collect()
}
