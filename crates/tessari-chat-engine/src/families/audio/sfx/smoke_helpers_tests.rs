//! Helpers for real-weight SFX smoke test (`smoke_tests.rs`).

use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;

use crate::job::SeedSpec;
use crate::progress::{ProgressSink, ProgressSnapshot};

use super::request::SfxRequest;

pub(crate) type TestRes<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) struct SilentProgress;

impl ProgressSink for SilentProgress {
    fn report(&mut self, _snapshot: ProgressSnapshot) {}
}

pub(crate) fn models_cache_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence/models_cache")
}

pub(crate) fn smokes_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence/smokes/sfx")
}

pub(crate) fn chime_request(seed: u64) -> SfxRequest {
    SfxRequest {
        prompt: "A soft electronic chime, bright and spacious".to_string(),
        negative_prompt: None,
        duration_sec: 5.0,
        steps: 8,
        guidance_scale: 1.0,
        apg_scale: 1.0,
        seed: SeedSpec::Fixed(seed),
        sampler_mode: "pingpong".to_string(),
        duration_padding_seconds: 6.0,
    }
}

pub(crate) struct ClipMetrics {
    pub(crate) duration_s: f64,
    pub(crate) sample_rate: u32,
    pub(crate) channels: u16,
    pub(crate) samples: Vec<f32>,
    pub(crate) rms: f64,
    pub(crate) peak: f64,
    pub(crate) non_clip_ratio: f64,
}

pub(crate) fn measure_wav(path: &Path, expected_sr: u32, expected_ch: u16) -> TestRes<ClipMetrics> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("open wav: {e}"))?;
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, expected_sr, "WAV sample rate mismatch");
    assert_eq!(spec.channels, expected_ch, "WAV channel count mismatch");
    let mut samples = Vec::new();
    for s in reader.samples::<f32>() {
        let v = s.map_err(|e| format!("wav sample decode: {e}"))?;
        assert!(v.is_finite(), "non-finite sample in written WAV");
        samples.push(v);
    }
    assert!(!samples.is_empty(), "empty WAV decoded");
    let ch = f64::from(spec.channels).max(1.0);
    let sr = f64::from(spec.sample_rate);
    let len_f = samples.len().to_f64().unwrap_or(0.0);
    let frames = (len_f / ch).floor();
    let duration_s = frames / sr;
    let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let rms = (sum_sq / len_f).sqrt();
    let mut peak = 0.0_f64;
    let mut non_clip = 0usize;
    for &x in &samples {
        let ax = f64::from(x.abs());
        if ax > peak {
            peak = ax;
        }
        if ax < 1.0 {
            non_clip += 1;
        }
    }
    Ok(ClipMetrics {
        duration_s,
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        samples,
        rms,
        peak,
        non_clip_ratio: non_clip.to_f64().unwrap_or(0.0) / len_f,
    })
}

pub(crate) fn pearson(a: &[f32], b: &[f32]) -> TestRes<f64> {
    assert_eq!(a.len(), b.len(), "repeat waveform length mismatch");
    let n = a.len().to_f64().unwrap_or(1.0);
    let mean_a = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mean_b = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - mean_a;
        let dy = f64::from(y) - mean_b;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va <= 1e-30 || vb <= 1e-30 {
        return Ok(0.0);
    }
    Ok(cov / (va.sqrt() * vb.sqrt()))
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0_f64, f64::max)
}
