//! Four live real-weight Chatterbox TTS smokes (`#[ignore]`, run explicitly by wrapper or filter).

use std::fs;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use serde::Serialize;

use super::pipeline::{ChatterboxPaths, ChatterboxTtsEngine};
use super::request::TtsRequest;
use super::smoke_help_tests::{
    clean_own_dir, norm_rms_diff, only_wav_in, pearson, read_hound_mono_f32, ref_wav_copy,
    smoke_root, verify_clip_and_sidecar, write_pretty_json, C03_TEXT, SHORT_RU_TEXT,
};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::job::SeedSpec;
use crate::media_io::sha256_file_hex;
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};

#[test]
#[ignore = "live Chatterbox real weights (run via wrapper or --ignored chatterbox_smoke)"]
fn chatterbox_smoke_ru_default() -> Result<()> {
    let paths = ChatterboxPaths::default_local()?;
    let out_dir = smoke_root().join("ru_default");
    clean_own_dir(&out_dir)?;
    let mut eng = ChatterboxTtsEngine::load(&paths, None)?;
    eng.set_output_dir(out_dir.clone());

    let req = TtsRequest::default_voice(C03_TEXT, "ru").with_seed(SeedSpec::Fixed(42));
    let cancel = CancelToken::new();
    let mut stages: Vec<String> = Vec::new();
    let mut sink = |s: ProgressSnapshot| {
        let tag = format!("{:?}", s.stage);
        if stages.last() != Some(&tag) {
            stages.push(tag);
        }
    };
    let t0 = std::time::Instant::now();
    let art = eng.generate(&req, &cancel, &mut sink)?;
    let wall_s = t0.elapsed().as_secs_f64();

    let summary = verify_clip_and_sidecar(&art, false, None)?;
    assert_eq!(only_wav_in(&out_dir)?, art.path);
    write_pretty_json(
        &out_dir.join("manifest.json"),
        &serde_json::json!({
            "label": "ru_default",
            "wall_s": wall_s,
            "summary": summary,
            "stages_observed": stages,
        }),
    )?;
    Ok(())
}

#[test]
#[ignore = "live Chatterbox real weights voice clone with explicit consent"]
fn chatterbox_smoke_ru_voice_clone() -> Result<()> {
    // Public sample voice asset demo_1_man.wav from local research samples; explicit test consent.
    let ref_copy = ref_wav_copy()?;
    let ref_sha = sha256_file_hex(&ref_copy)?;
    let paths = ChatterboxPaths::default_local()?;
    let out_dir = smoke_root().join("ru_voice_clone");
    clean_own_dir(&out_dir)?;
    let mut eng = ChatterboxTtsEngine::load(&paths, None)?;
    eng.set_output_dir(out_dir.clone());

    let req = TtsRequest::default_voice(C03_TEXT, "ru")
        .with_ref_audio(ref_copy.clone(), true)
        .with_seed(SeedSpec::Fixed(42));
    let cancel = CancelToken::new();
    let mut sink = |_: ProgressSnapshot| {};
    let t0 = std::time::Instant::now();
    let art = eng.generate(&req, &cancel, &mut sink)?;
    let wall_s = t0.elapsed().as_secs_f64();

    let summary = verify_clip_and_sidecar(&art, true, Some(&ref_sha))?;
    let default_wav = only_wav_in(&smoke_root().join("ru_default"))?;
    let (a, sr_a) = read_hound_mono_f32(&art.path)?;
    let (b, sr_b) = read_hound_mono_f32(&default_wav)?;
    assert_eq!(sr_a, sr_b);
    let n = a.len().min(b.len());
    let nf = num_traits::ToPrimitive::to_f64(&n).unwrap_or(1.0);
    let mean_abs_diff = a[..n]
        .iter()
        .zip(b[..n].iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .sum::<f64>()
        / nf;
    let corr_default = pearson(&a, &b).unwrap_or(0.0);
    if mean_abs_diff <= 0.01 && corr_default >= 0.98 {
        return Err(Error::validation(
            "voice clone waveform indistinguishable from default voice",
        ));
    }

    write_pretty_json(
        &out_dir.join("manifest.json"),
        &serde_json::json!({
            "label": "ru_voice_clone",
            "wall_s": wall_s,
            "ref_wav": ref_copy.display().to_string(),
            "ref_sha256": ref_sha,
            "mean_abs_diff_vs_default": mean_abs_diff,
            "pearson_vs_default": corr_default,
            "summary": summary,
        }),
    )?;
    Ok(())
}

#[derive(Serialize)]
struct SeedMetrics {
    same_seed_corr: f64,
    exact_equal: bool,
    control_corr: f64,
    control_norm_rms_diff: f64,
    duration_a_s: f64,
    duration_b_s: f64,
    duration_c_s: f64,
    seed_a_wav: String,
    seed_b_wav: String,
    seed_c_wav: String,
}

#[test]
#[ignore = "live Chatterbox same-seed reproducibility and different-seed control"]
fn chatterbox_smoke_seed_repeatability() -> Result<()> {
    let paths = ChatterboxPaths::default_local()?;
    let base = smoke_root().join("seed_repeat");
    let runs = base.join("runs");
    clean_own_dir(&base)?;
    clean_own_dir(&runs)?;

    let mut eng = ChatterboxTtsEngine::load(&paths, None)?;
    eng.set_output_dir(runs.clone());
    eng.warmup()?;
    let mut sink = |_: ProgressSnapshot| {};

    let art_a = eng.generate(
        &TtsRequest::default_voice(SHORT_RU_TEXT, "ru").with_seed(SeedSpec::Fixed(42)),
        &CancelToken::new(),
        &mut sink,
    )?;
    let art_b = eng.generate(
        &TtsRequest::default_voice(SHORT_RU_TEXT, "ru").with_seed(SeedSpec::Fixed(42)),
        &CancelToken::new(),
        &mut sink,
    )?;
    let art_c = eng.generate(
        &TtsRequest::default_voice(SHORT_RU_TEXT, "ru").with_seed(SeedSpec::Fixed(43)),
        &CancelToken::new(),
        &mut sink,
    )?;

    verify_clip_and_sidecar(&art_a, false, None)?;
    verify_clip_and_sidecar(&art_b, false, None)?;
    verify_clip_and_sidecar(&art_c, false, None)?;

    let sa = base.join("seed_a.wav");
    let sb = base.join("seed_b.wav");
    let sc = base.join("seed_c.wav");
    fs::copy(&art_a.path, &sa)?;
    fs::copy(&art_b.path, &sb)?;
    fs::copy(&art_c.path, &sc)?;
    assert_eq!(sha256_file_hex(&sa)?, art_a.sha256);
    assert_eq!(sha256_file_hex(&sb)?, art_b.sha256);

    let (a, sra) = read_hound_mono_f32(&sa)?;
    let (b, srb) = read_hound_mono_f32(&sb)?;
    let (c, src) = read_hound_mono_f32(&sc)?;
    assert_eq!(sra, 24_000);
    assert_eq!(srb, 24_000);
    assert_eq!(src, 24_000);

    let corr_ab = pearson(&a, &b)?;
    let exact_eq = a == b;
    let corr_ac = pearson(&a, &c)?;
    let nrms_ac = norm_rms_diff(&a, &c)?;
    if corr_ab < 0.99 {
        return Err(Error::validation(format!(
            "same-seed correlation {corr_ab} < 0.99"
        )));
    }
    if corr_ac >= 0.99 && nrms_ac <= 0.05 {
        return Err(Error::validation(
            "different seed control did not change waveform",
        ));
    }

    let metrics = SeedMetrics {
        same_seed_corr: corr_ab,
        exact_equal: exact_eq,
        control_corr: corr_ac,
        control_norm_rms_diff: nrms_ac,
        duration_a_s: num_traits::ToPrimitive::to_f64(&a.len()).unwrap_or(0.0) / 24_000.0,
        duration_b_s: num_traits::ToPrimitive::to_f64(&b.len()).unwrap_or(0.0) / 24_000.0,
        duration_c_s: num_traits::ToPrimitive::to_f64(&c.len()).unwrap_or(0.0) / 24_000.0,
        seed_a_wav: sa.display().to_string(),
        seed_b_wav: sb.display().to_string(),
        seed_c_wav: sc.display().to_string(),
    };
    write_pretty_json(&base.join("seed_metrics.json"), &metrics)?;
    Ok(())
}

struct CancelOnTokenStepSink {
    cancel: CancelToken,
    threshold: u32,
    observed_step: Arc<AtomicU32>,
}

impl ProgressSink for CancelOnTokenStepSink {
    fn report(&mut self, snapshot: ProgressSnapshot) {
        if let Some(k) = snapshot.step {
            if snapshot.stage == Stage::PlanningCodes || snapshot.stage == Stage::Sampling {
                self.observed_step.store(k, Ordering::Relaxed);
                if k >= self.threshold {
                    self.cancel.cancel();
                }
            }
        }
    }
}

#[test]
#[ignore = "live Chatterbox cancellation mid-run via public progress sink"]
fn chatterbox_smoke_cancel_midrun() -> Result<()> {
    let paths = ChatterboxPaths::default_local()?;
    let base = smoke_root().join("cancel_midrun");
    let out_dir = base.join("out");
    clean_own_dir(&out_dir)?;

    let mut eng = ChatterboxTtsEngine::load(&paths, None)?;
    eng.set_output_dir(out_dir.clone());
    let req = TtsRequest::default_voice(SHORT_RU_TEXT, "ru")
        .with_seed(SeedSpec::Fixed(42))
        .with_max_new_tokens(80);

    let cancel = CancelToken::new();
    let token_for_call = cancel.clone();
    let observed = Arc::new(AtomicU32::new(0));
    let mut sink = CancelOnTokenStepSink {
        cancel,
        threshold: 3,
        observed_step: observed.clone(),
    };

    let res = eng.generate(&req, &token_for_call, &mut sink);
    let err = match res {
        Err(e) => e,
        Ok(_) => {
            return Err(Error::conflict(
                "expected Cancelled error but synthesis completed",
            ))
        }
    };
    if !matches!(err, Error::Cancelled)
        || err.code() != "cancelled"
        || !matches!(err.category(), crate::error::ErrorCategory::Conflict)
    {
        return Err(Error::validation(
            "unexpected error variant/code/category for cancellation",
        ));
    }

    let mut wav_count = 0usize;
    let mut json_count = 0usize;
    for entry in fs::read_dir(&out_dir)? {
        let p = entry?.path();
        if p.is_file() {
            match p.extension().and_then(|s| s.to_str()) {
                Some("wav") => wav_count += 1,
                Some("json") => json_count += 1,
                _ => {}
            }
        }
    }
    let step_seen = observed.load(Ordering::Relaxed);
    if wav_count != 0 || json_count != 0 || step_seen < 3 {
        return Err(Error::validation(
            "cancel test found leftover files or did not reach step 3",
        ));
    }
    write_pretty_json(
        &base.join("cancel_meta.json"),
        &serde_json::json!({
            "code": err.code(),
            "category": "conflict",
            "variant_is_cancelled": true,
            "observed_planning_step": step_seen,
            "wav_count": wav_count,
            "sidecar_count": json_count,
            "out_dir": out_dir.display().to_string(),
        }),
    )?;
    Ok(())
}
