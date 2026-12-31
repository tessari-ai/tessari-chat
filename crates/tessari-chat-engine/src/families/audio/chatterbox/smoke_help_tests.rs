//! Shared helpers for Chatterbox live TTS smoke tests (compiled only under `cfg(test)`).

use std::fs;
use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;
use serde::Serialize;

use super::sidecar::{AudioArtifact, SidecarRecord};
use crate::error::{Error, Result};
use crate::media_io::sha256_file_hex;

pub(crate) const C03_TEXT: &str = "Привет! Это проверка нашего движка на Расте.";
pub(crate) const SHORT_RU_TEXT: &str = "Привет! Это проверка.";
pub(crate) const ORIGIN_REF_WAV: &str = "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/research/2026-12-29/sources/audio-cpp/webui/native/demo_voices/demo_1_man.wav";

pub(crate) fn smoke_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap_or_else(|| Path::new("."))
        .join(".bgv/projects/tessari-chat/reports/goal-021-evidence/smokes/chatterbox")
}

pub(crate) fn ref_wav_copy() -> Result<PathBuf> {
    let src = PathBuf::from(ORIGIN_REF_WAV);
    if !src.is_file() {
        return Err(Error::WeightsNotFound {
            name: src.display().to_string(),
        });
    }
    let dst_dir = smoke_root().join("ref_voice");
    fs::create_dir_all(&dst_dir)?;
    let dst = dst_dir.join("ref_voice.wav");
    let src_sha = sha256_file_hex(&src)?;
    let need_copy = !dst.is_file() || sha256_file_hex(&dst)? != src_sha;
    if need_copy {
        fs::copy(&src, &dst)?;
    }
    Ok(dst)
}

pub(crate) fn clean_own_dir(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    let root_canon = fs::canonicalize(smoke_root())?;
    let canon = fs::canonicalize(dir)?;
    if !canon.starts_with(&root_canon) || canon == root_canon {
        return Err(Error::validation(
            "refusing to clean directory outside dedicated smoke root",
        ));
    }
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if name.starts_with(".tmp_") || ext == "wav" || ext == "json" {
                fs::remove_file(&p)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn only_wav_in(dir: &Path) -> Result<PathBuf> {
    let mut wavs = Vec::new();
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("wav") {
            wavs.push(p);
        }
    }
    if wavs.len() != 1 {
        return Err(Error::validation(format!(
            "expected exactly 1 WAV in {}, found {}",
            dir.display(),
            wavs.len()
        )));
    }
    Ok(wavs.remove(0))
}

pub(crate) fn read_hound_mono_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| Error::validation(format!("hound open failed: {e}")))?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate == 0 {
        return Err(Error::validation(
            "hound readback expected mono non-zero sr",
        ));
    }
    let mut out = Vec::with_capacity(usize::try_from(reader.duration()).unwrap_or(0));
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                let v = s.map_err(|e| Error::validation(format!("hound f32 sample: {e}")))?;
                if !v.is_finite() {
                    return Err(Error::validation("hound read non-finite sample"));
                }
                out.push(v);
            }
        }
        hound::SampleFormat::Int if spec.bits_per_sample <= 16 => {
            for s in reader.samples::<i16>() {
                let v = s.map_err(|e| Error::validation(format!("hound i16 sample: {e}")))?;
                out.push(f32::from(v) / 32_768.0);
            }
        }
        hound::SampleFormat::Int => {
            return Err(Error::validation(
                "unexpected >16-bit int WAV in f32 test helper",
            ));
        }
    }
    Ok((out, spec.sample_rate))
}

pub(crate) fn pearson(a: &[f32], b: &[f32]) -> Result<f64> {
    let n = a.len().min(b.len());
    if n < 16 {
        return Err(Error::validation("too few samples for Pearson correlation"));
    }
    let nf = n.to_f64().unwrap_or(1.0);
    let ma = a[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / nf;
    let mb = b[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / nf;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for i in 0..n {
        let da = f64::from(a[i]) - ma;
        let db = f64::from(b[i]) - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let denom = (va * vb).sqrt();
    if denom <= 1e-18 {
        return Err(Error::validation("zero variance waveform in Pearson"));
    }
    Ok(cov / denom)
}

pub(crate) fn norm_rms_diff(a: &[f32], b: &[f32]) -> Result<f64> {
    let n = a.len().min(b.len());
    if n < 16 {
        return Err(Error::validation("too few samples for norm rms diff"));
    }
    let nf = n.to_f64().unwrap_or(1.0);
    let mut sa = 0.0f64;
    let mut sb = 0.0f64;
    let mut sd = 0.0f64;
    for i in 0..n {
        let da = f64::from(a[i]);
        let db = f64::from(b[i]);
        sa += da * da;
        sb += db * db;
        sd += (da - db) * (da - db);
    }
    let rms_ref = (sa.max(sb) / nf).sqrt();
    Ok((sd / nf).sqrt() / rms_ref.max(1e-12))
}

pub(crate) fn cosine(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() || a.is_empty() {
        return Err(Error::validation("cosine length mismatch"));
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    Ok(dot / (na * nb).sqrt().max(1e-18))
}

pub(crate) fn write_pretty_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| Error::validation(format!("json serialize failed: {e}")))?;
    fs::write(path, bytes)?;
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ClipCheckSummary {
    pub wav_path: String,
    pub sidecar_path: String,
    pub sr: u32,
    pub samples: usize,
    pub duration_s: f64,
    pub rms: f64,
    pub peak: f32,
    pub non_clip_ratio: f64,
    pub used_voice_ref: bool,
    pub consent_confirmed: bool,
    pub sha256_wav: String,
}

pub(crate) fn verify_clip_and_sidecar(
    art: &AudioArtifact,
    expect_ref: bool,
    expected_ref_sha: Option<&str>,
) -> Result<ClipCheckSummary> {
    if art.sidecar_path != art.path.with_extension("json") {
        return Err(Error::validation("sidecar path is not sibling <stem>.json"));
    }
    let (samples, sr) = read_hound_mono_f32(&art.path)?;
    if sr != 24_000 || samples.is_empty() {
        return Err(Error::validation("smoke WAV sample rate or length wrong"));
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(Error::validation("smoke WAV contains non-finite samples"));
    }
    let n = samples.len();
    let nf = n.to_f64().unwrap_or(1.0);
    let duration_s = nf / f64::from(sr);
    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let rms = (samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum::<f64>()
        / nf)
        .sqrt();
    let nc_count = samples.iter().filter(|s| s.abs() < 0.99).count();
    let non_clip_ratio = nc_count.to_f64().unwrap_or(0.0) / nf;

    if duration_s < 1.0 || duration_s > 25.0 {
        return Err(Error::validation(format!(
            "duration {duration_s} outside [1, 25]"
        )));
    }
    if peak <= 0.01 || peak > 1.5 {
        return Err(Error::validation(format!(
            "peak {peak} outside (0.01, 1.5]"
        )));
    }
    if non_clip_ratio < 0.99 || rms <= 0.01 {
        return Err(Error::validation(format!(
            "non_clip_ratio {non_clip_ratio} or rms {rms} below floor"
        )));
    }

    let raw_json = fs::read(&art.sidecar_path)?;
    let rec: SidecarRecord = serde_json::from_slice(&raw_json)
        .map_err(|e| Error::validation(format!("sidecar schema parse failed: {e}")))?;
    let actual_sha = sha256_file_hex(&art.path)?;
    if rec.sha256_wav != actual_sha
        || rec.sha256_wav != art.sha256
        || rec.sample_rate != 24_000
        || rec.channels != 1
        || !rec.synthetic_media
        || rec.used_voice_ref != expect_ref
        || rec.consent_confirmed != expect_ref
        || rec.voice_ref_sha256.as_deref() != expected_ref_sha
        || !rec.licence.contains("Chatterbox")
        || !rec.model_attribution.contains("Resemble")
    {
        return Err(Error::validation("sidecar provenance fields mismatch"));
    }

    Ok(ClipCheckSummary {
        wav_path: art.path.display().to_string(),
        sidecar_path: art.sidecar_path.display().to_string(),
        sr,
        samples: n,
        duration_s,
        rms,
        peak,
        non_clip_ratio,
        used_voice_ref: rec.used_voice_ref,
        consent_confirmed: rec.consent_confirmed,
        sha256_wav: rec.sha256_wav,
    })
}
