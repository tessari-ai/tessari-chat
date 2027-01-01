//! Shared helpers for ignored real-weight Qwen3-TTS smoke tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::Device;
use serde_json::{json, Value};

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::sidecar::AudioArtifact;
use crate::families::audio::wav_io;
use crate::progress::{ProgressSnapshot, Stage};
use crate::weights::gguf::PackedGguf;
use crate::weights::StrictLoadTracker;

use super::keymap::ecapa_expected_keys;
use super::melbank::compute_qwen3_speaker_mel;
use super::pipeline::{Qwen3TtsEngine, Qwen3TtsRequest};
use super::sidecar::{sha256_bytes_hex, sha256_file_hex, Qwen3TtsSidecar};
use super::speaker::{encode_ecapa_features, EcapaConfig};
use super::weights::load_ecapa_weights;
use super::Qwen3TtsConfig;

pub(super) fn ev_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence")
}

pub(super) fn prepare_smokes_dir() -> Result<PathBuf> {
    let dir = ev_root().join("smokes/qwen3_tts");
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub(super) fn spec_json() -> Result<Value> {
    let bytes = fs::read(ev_root().join("w008_spec.json"))?;
    serde_json::from_slice(&bytes).map_err(|e| Error::validation(format!("spec json parse: {e}")))
}

pub(super) fn verified_gguf_entry(
    spec: &Value,
    local_filename: &str,
) -> Result<(PathBuf, String, Value)> {
    let cache_dir = spec["models_cache_dir"]
        .as_str()
        .ok_or_else(|| Error::validation("spec missing models_cache_dir"))?;
    let path = PathBuf::from(cache_dir).join(local_filename);
    if !path.is_file() {
        return Err(Error::WeightsNotFound {
            name: path.display().to_string(),
        });
    }
    let arr = spec["downloads"]
        .as_array()
        .ok_or_else(|| Error::validation("spec downloads missing"))?;
    let entry = arr
        .iter()
        .find(|e| e.get("local_filename").and_then(Value::as_str) == Some(local_filename))
        .cloned()
        .ok_or_else(|| Error::validation("download entry not found in spec"))?;
    let expected_sha = entry["sha256_lfs_oid"]
        .as_str()
        .ok_or_else(|| Error::validation("spec entry missing sha256_lfs_oid"))?;
    let actual_sha = sha256_file_hex(&path)?;
    if actual_sha != expected_sha {
        return Err(Error::validation(
            "GGUF file sha256 differs from w008_spec LFS oid",
        ));
    }
    Ok((path, actual_sha, entry))
}

pub(super) fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let ma = a.iter().take(n).map(|&v| f64::from(v)).sum::<f64>() / nf;
    let mb = b.iter().take(n).map(|&v| f64::from(v)).sum::<f64>() / nf;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for (&x, &y) in a.iter().take(n).zip(b.iter().take(n)) {
        let dx = f64::from(x) - ma;
        let dy = f64::from(y) - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va <= 0.0 || vb <= 0.0 {
        return 0.0;
    }
    cov / (va * vb).sqrt()
}

pub(super) fn overlap_max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub(super) fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot / (na * nb).sqrt()
}

pub(super) fn read_sidecar_json(art: &AudioArtifact) -> Result<Qwen3TtsSidecar> {
    let bytes = fs::read(&art.sidecar_path)?;
    serde_json::from_slice(&bytes).map_err(|e| Error::validation(format!("sidecar parse: {e}")))
}

pub(super) fn write_metrics(path: &Path, value: &Value) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| Error::validation(format!("metrics serialize: {e}")))?;
    fs::write(path, bytes)?;
    Ok(())
}

pub(super) fn run_and_record(
    eng: &mut Qwen3TtsEngine,
    req: &Qwen3TtsRequest,
    name: &str,
    kind: &str,
    clips: &mut serde_json::Map<String, Value>,
) -> Result<(Vec<f32>, Qwen3TtsSidecar)> {
    let t0 = Instant::now();
    let mut progress_n = 0usize;
    let mut sink = |_: ProgressSnapshot| {
        progress_n += 1;
    };
    let art = eng.generate_qwen3(req, &CancelToken::new(), &mut sink)?;
    let wall_s = t0.elapsed().as_secs_f64();
    if !art.path.is_file() || !art.sidecar_path.is_file() {
        return Err(Error::validation("committed WAV or sidecar missing"));
    }
    let sc = read_sidecar_json(&art)?;
    let file_sha = sha256_bytes_hex(&fs::read(&art.path)?);
    if sc.sha256_wav != art.sha256 || art.sha256 != file_sha {
        return Err(Error::validation(
            "committed WAV sha256 mismatch with sidecar/artifact",
        ));
    }
    if !sc.synthetic_media {
        return Err(Error::validation("sidecar synthetic_media must be true"));
    }
    if eng.last_phase_stats.talker_resident_during_codec_decode != 0 {
        return Err(Error::validation(
            "talker resident during codec decode != 0",
        ));
    }
    let samples = wav_io::read_wav(&art.path)?.samples;
    clips.insert(
        name.to_string(),
        json!({
            "kind": kind,
            "wav_path": art.path.to_string_lossy(),
            "sidecar_path": art.sidecar_path.to_string_lossy(),
            "reported_sha256": art.sha256,
            "sample_rate": art.sample_rate,
            "channels": art.channels,
            "duration_sec_reported": art.duration_sec,
            "frames": eng.last_phase_stats.frame_count,
            "wall_s": wall_s,
            "progress_events": progress_n,
            "phase_stats": eng.last_phase_stats,
            "sidecar_snapshot": sc,
        }),
    );
    Ok((samples, sc))
}

pub(super) fn smoke_cancel_guard_checks(
    eng: &mut Qwen3TtsEngine,
    base_req: &Qwen3TtsRequest,
    root: &Path,
) -> Result<(bool, bool)> {
    let pre_dir = root.join(format!("cancel_pre_{}", uuid::Uuid::new_v4().simple()));
    eng.set_output_dir(pre_dir.clone());
    let tok_pre = CancelToken::new();
    tok_pre.cancel();
    let r_pre = eng.generate_qwen3(base_req, &tok_pre, &mut |_: ProgressSnapshot| {});
    let pre_ok = matches!(r_pre, Err(Error::Cancelled)) && !pre_dir.exists();

    let mid_dir = root.join(format!("cancel_mid_{}", uuid::Uuid::new_v4().simple()));
    eng.set_output_dir(mid_dir.clone());
    let tok_mid = CancelToken::new();
    let cb = tok_mid.clone();
    let mut sink = move |snap: ProgressSnapshot| {
        if snap.stage == Stage::PlanningCodes && snap.step == Some(0) {
            cb.cancel();
        }
    };
    let r_mid = eng.generate_qwen3(base_req, &tok_mid, &mut sink);
    let mid_files = if mid_dir.exists() {
        fs::read_dir(&mid_dir)?.count()
    } else {
        0
    };
    let mid_ok = matches!(r_mid, Err(Error::Cancelled)) && mid_files == 0;
    eng.set_output_dir(root.to_path_buf());
    if !pre_ok || !mid_ok {
        return Err(Error::validation(
            "real-weight cancel left files or wrong error",
        ));
    }
    Ok((pre_ok, mid_ok))
}

pub(super) fn speaker_cosines(
    packed: &PackedGguf,
    cfg: &Qwen3TtsConfig,
    ref_pcm: (&[f32], u32),
    clone_wav: &Path,
    other_pcm: (&[f32], u32),
    dev: &Device,
) -> Result<(f64, f64, f64)> {
    let enc = cfg
        .speaker_encoder_config
        .as_ref()
        .ok_or_else(|| Error::validation("config missing speaker_encoder_config"))?;
    let ecfg = EcapaConfig {
        embedding_dim: enc.enc_dim,
        ..Default::default()
    };
    let expected = ecapa_expected_keys();
    let mut tracker = StrictLoadTracker::new(expected.clone(), expected);
    let ew = load_ecapa_weights(packed.gguf_source(), &ecfg, &mut tracker, dev)?;
    tracker.finish(&[])?;

    let ref_mel = compute_qwen3_speaker_mel(ref_pcm.0, ref_pcm.1, dev)?;
    let ref_emb = encode_ecapa_features(&ew, &ecfg, &ref_mel)?;
    drop(ref_mel);

    let clone_pcm = wav_io::read_wav(clone_wav)?;
    let clone_mel = compute_qwen3_speaker_mel(&clone_pcm.samples, clone_pcm.sample_rate, dev)?;
    let clone_emb = encode_ecapa_features(&ew, &ecfg, &clone_mel)?;
    drop(clone_mel);

    let other_mel = compute_qwen3_speaker_mel(other_pcm.0, other_pcm.1, dev)?;
    let other_emb = encode_ecapa_features(&ew, &ecfg, &other_mel)?;
    drop(other_mel);
    drop(ew);

    let c1 = cosine(&clone_emb, &ref_emb);
    let c2 = cosine(&other_emb, &ref_emb);
    let c3 = cosine(&clone_emb, &other_emb);
    Ok((c1, c2, c3))
}

pub(super) fn model_info_for(
    variant: super::TtsModelType,
    model_name: &str,
    sha: &str,
    entry: &Value,
) -> Result<super::Qwen3TtsModelInfo> {
    let url = entry["url"]
        .as_str()
        .ok_or_else(|| Error::validation("entry url missing"))?
        .to_string();
    let repo = entry["upstream_repo"]
        .as_str()
        .unwrap_or("Qwen/Qwen3-TTS-12Hz");
    Ok(super::Qwen3TtsModelInfo {
        variant,
        model_name: model_name.to_string(),
        source_repo: "audio-cpp/audio.cpp-gguf".to_string(),
        source_url: url,
        weights_sha256: sha.to_string(),
        attribution: format!("Qwen3-TTS by Qwen (upstream {repo}, Apache-2.0)"),
        licence: "Apache-2.0".to_string(),
    })
}
