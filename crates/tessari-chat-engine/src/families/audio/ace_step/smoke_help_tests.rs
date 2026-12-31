//! Shared helpers for explicit offline ACE-Step 1.5 Turbo live music smoke tests.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::config::{AceStepPaths, KeyScale};
use super::pipeline::{AceStepMusicEngine, MusicBackend};
use super::request::MusicRequest;
use super::sidecar::MusicSidecarRecord;
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::job::SeedSpec;
use crate::progress::{ProgressSnapshot, Stage};

const EVIDENCE_DIR: &str =
    "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence";

pub(crate) struct ClipMetrics {
    pub(crate) sample_rate: u32,
    pub(crate) channels: u16,
    pub(crate) duration_s: f64,
    pub(crate) rms: f64,
    pub(crate) peak: f64,
    pub(crate) non_clip_ratio: f64,
    pub(crate) envelope_ratio: f64,
    pub(crate) wav_sha256: String,
}

fn to_f64_usize(n: usize) -> Result<f64> {
    num_traits::ToPrimitive::to_f64(&n).ok_or_else(|| Error::validation("usize to f64 conversion"))
}

pub(crate) fn analyze_wav_and_sidecar(wav_path: &Path, sidecar_path: &Path) -> Result<ClipMetrics> {
    let mut reader = hound::WavReader::open(wav_path)
        .map_err(|e| Error::validation(format!("open wav: {e}")))?;
    let spec = reader.spec();
    if spec.sample_format != hound::SampleFormat::Float {
        return Err(Error::validation("expected float32 WAV format"));
    }
    let mut samples = Vec::new();
    for s in reader.samples::<f32>() {
        let v = s.map_err(|e| Error::validation(format!("read wav sample: {e}")))?;
        if !v.is_finite() {
            return Err(Error::validation("non-finite sample in wav"));
        }
        samples.push(f64::from(v));
    }
    if samples.is_empty() || spec.sample_rate == 0 {
        return Err(Error::validation("empty wav or zero sample rate"));
    }
    let n = samples.len();
    let mean_sq = samples.iter().map(|x| x * x).sum::<f64>() / to_f64_usize(n)?;
    let rms = mean_sq.sqrt();
    let peak = samples.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let non_clip = samples.iter().filter(|&&v| v.abs() < 0.99).count();
    let non_clip_ratio = to_f64_usize(non_clip)? / to_f64_usize(n)?;
    let frames = n / usize::from(spec.channels);
    let frame_rms: Vec<f64> = samples
        .chunks_exact(usize::from(spec.channels))
        .map(|fr| (fr.iter().map(|x| x * x).sum::<f64>() / f64::from(spec.channels)).sqrt())
        .collect();
    let win = usize::try_from(spec.sample_rate).map_err(|_| Error::validation("sr conv"))?;
    let mut win_rms: Vec<f64> = Vec::new();
    if win > 0 {
        for ch in frame_rms.chunks_exact(win) {
            win_rms.push((ch.iter().map(|x| x * x).sum::<f64>() / to_f64_usize(ch.len())?).sqrt());
        }
    }
    let envelope_ratio = if win_rms.is_empty() {
        0.0
    } else {
        win_rms.sort_by(|a, b| a.total_cmp(b));
        let mid = win_rms.len() / 2;
        let med = if win_rms.len() % 2 == 1 {
            win_rms[mid]
        } else {
            0.5 * (win_rms[mid - 1] + win_rms[mid])
        };
        if med > 1e-12 {
            win_rms[win_rms.len() - 1] / med
        } else {
            0.0
        }
    };
    let duration_s = to_f64_usize(frames)? / f64::from(spec.sample_rate);

    let bytes =
        std::fs::read(wav_path).map_err(|e| Error::validation(format!("read wav bytes: {e}")))?;
    let sha = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    let rec: MusicSidecarRecord = serde_json::from_slice(
        &std::fs::read(sidecar_path)
            .map_err(|e| Error::validation(format!("read sidecar: {e}")))?,
    )
    .map_err(|e| Error::validation(format!("parse sidecar json: {e}")))?;
    if !rec.licence.contains("apache-2.0")
        || rec.model_attribution.is_empty()
        || rec.attribution != rec.model_attribution
        || !rec.synthetic_media
        || rec.sha256_wav != sha
        || rec.sample_rate != spec.sample_rate
        || rec.channels != spec.channels
    {
        return Err(Error::validation("sidecar metadata or sha256_wav mismatch"));
    }

    Ok(ClipMetrics {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        duration_s,
        rms,
        peak,
        non_clip_ratio,
        envelope_ratio,
        wav_sha256: sha,
    })
}

fn spec_json() -> Result<Value> {
    let s = std::fs::read_to_string(Path::new(EVIDENCE_DIR).join("ace_step_spec.json"))
        .map_err(|e| Error::validation(format!("read spec: {e}")))?;
    serde_json::from_str(&s).map_err(|e| Error::validation(format!("parse spec: {e}")))
}

pub(crate) fn run_live_case(
    subdir: &str,
    strict_music: bool,
    duration_override: Option<f64>,
    steps_override: Option<u32>,
) -> Result<()> {
    let spec = spec_json()?;
    let pre = &spec["smokes_pre_registered"];
    let cfg = match subdir {
        "en_synthpop" => &pre["en"],
        "ru_ballad" => &pre["ru"],
        "probe_short" => &pre["en"],
        _ => return Err(Error::validation("unknown smoke subdir")),
    };
    let seed = cfg["seed"]
        .as_u64()
        .ok_or_else(|| Error::validation("seed missing"))?;
    let bpm = cfg["bpm"]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| Error::validation("bpm missing"))?;
    let steps = steps_override.unwrap_or_else(|| {
        cfg["steps"]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(8)
    });
    let duration_sec =
        duration_override.unwrap_or_else(|| cfg["duration_sec"].as_f64().unwrap_or(15.0));

    let req = MusicRequest {
        tags: cfg["tags"]
            .as_str()
            .ok_or_else(|| Error::validation("tags missing"))?
            .to_string(),
        lyrics: cfg["lyrics"]
            .as_str()
            .ok_or_else(|| Error::validation("lyrics missing"))?
            .to_string(),
        language: cfg["language"]
            .as_str()
            .ok_or_else(|| Error::validation("language missing"))?
            .to_string(),
        bpm: Some(bpm),
        keyscale: Some(KeyScale::parse(
            cfg["keyscale"]
                .as_str()
                .ok_or_else(|| Error::validation("keyscale missing"))?,
        )?),
        timesignature: cfg["timesignature"]
            .as_str()
            .ok_or_else(|| Error::validation("timesignature missing"))?
            .to_string(),
        duration_sec,
        steps,
        seed: SeedSpec::Fixed(seed),
        ..MusicRequest::default()
    };

    let base_dir: PathBuf = Path::new(EVIDENCE_DIR).join("smokes/ace_step").join(subdir);
    std::fs::create_dir_all(&base_dir)
        .map_err(|e| Error::validation(format!("create smoke dir: {e}")))?;
    let paths = AceStepPaths {
        output_dir: base_dir.clone(),
        ..AceStepPaths::default()
    };
    let mut engine = AceStepMusicEngine::new(paths)?;
    engine.set_output_dir(base_dir.clone());

    let cancel = CancelToken::new();
    let stages_seen = std::cell::RefCell::new(Vec::new());
    let t0 = Instant::now();
    let mut snaps_text: Vec<String> = Vec::new();
    let gen_res = {
        let mut prog = |s: ProgressSnapshot| {
            stages_seen.borrow_mut().push(s.stage);
            snaps_text.push(format!(
                "{:?}:step={:?}/total={:?}",
                s.stage, s.step, s.total_steps
            ));
        };
        engine.generate(&req, &cancel, &mut prog)
    };
    let trace_json = json!({"snaps": snaps_text});
    let _ = std::fs::write(
        base_dir.join("progress_trace.json"),
        serde_json::to_string_pretty(&trace_json).unwrap_or_default(),
    );
    let art = gen_res?;
    let wall_sec = t0.elapsed().as_secs_f64();

    let m = analyze_wav_and_sidecar(&art.path, &art.sidecar_path)?;
    let exp = &pre["expected_wav"];
    let th = &pre["verifier_thresholds_from_plan"];
    if m.sample_rate != exp["sr"].as_u64().unwrap_or(48_000) as u32
        || m.channels != exp["channels"].as_u64().unwrap_or(2) as u16
    {
        return Err(Error::validation("WAV sample rate or channel mismatch"));
    }
    let exp_dur = if strict_music {
        exp["expected_duration_s"].as_f64().unwrap_or(duration_sec)
    } else {
        duration_sec
    };
    let dur_rel = ((m.duration_s - exp_dur) / exp_dur).abs();
    let dur_tol = exp["duration_rel_tolerance_max"].as_f64().unwrap_or(0.15);
    let rms_min = if strict_music {
        th["rms_min"].as_f64().unwrap_or(0.005)
    } else {
        0.001
    };
    let peak_min = th["peak_min_exclusive"].as_f64().unwrap_or(0.01);
    let peak_max = th["peak_max"].as_f64().unwrap_or(1.5);
    let nc_min = th["non_clip_ratio_min"].as_f64().unwrap_or(0.98);
    let env_min = th["envelope_max1s_over_median1s_min"]
        .as_f64()
        .unwrap_or(1.3);
    let sr_dur_ok = m.sample_rate
        == u32::try_from(exp["sr"].as_u64().unwrap_or(48_000)).unwrap_or(48_000)
        && m.channels == u16::try_from(exp["channels"].as_u64().unwrap_or(2)).unwrap_or(2)
        && dur_rel <= dur_tol
        && m.rms > rms_min;
    let music_ok = !strict_music
        || (m.peak > peak_min
            && m.peak <= peak_max
            && m.non_clip_ratio >= nc_min
            && m.envelope_ratio > env_min);
    let stages = stages_seen.borrow();
    let stages_ok = [Stage::PlanningCodes, Stage::Sampling, Stage::Done]
        .iter()
        .all(|st| stages.contains(st));
    let all_ok = sr_dur_ok && music_ok && stages_ok;
    let manifest = json!({
        "label": subdir, "wav_path": art.path, "sidecar_path": art.sidecar_path, "seed": seed,
        "steps": steps, "duration_sec": duration_sec, "strict_music_thresholds_applied": strict_music,
        "wall_sec": wall_sec, "sample_rate": m.sample_rate, "channels": m.channels, "duration_s": m.duration_s,
        "duration_rel_error": dur_rel, "rms": m.rms, "peak": m.peak, "non_clip_ratio": m.non_clip_ratio,
        "envelope_max1s_over_median1s": m.envelope_ratio, "sha256_wav": m.wav_sha256, "licence": "apache-2.0",
        "synthetic_media": true, "all_checks_passed": all_ok,
    });
    let txt = serde_json::to_string_pretty(&manifest)
        .map_err(|e| Error::validation(format!("ser: {e}")))?;
    std::fs::write(base_dir.join("manifest.json"), format!("{txt}\n"))
        .map_err(|e| Error::validation(format!("write: {e}")))?;
    if !all_ok {
        return Err(Error::validation(format!(
            "smoke threshold failure: sr={} ch={} dur_s={} dur_rel={dur_rel} rms={} peak={} non_clip={} env_ratio={} stages_ok={stages_ok}",
            m.sample_rate, m.channels, m.duration_s, m.rms, m.peak, m.non_clip_ratio, m.envelope_ratio
        )));
    }
    Ok(())
}
