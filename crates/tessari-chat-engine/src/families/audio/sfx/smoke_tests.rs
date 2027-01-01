//! Real-weight Metal smoke for SFX 5s chime (`smoke_sfx_chime_5s`, GOAL-021 C08).

use std::time::Instant;

use candle_core::Device;
use num_traits::ToPrimitive;

use crate::cancel::CancelToken;
use crate::families::audio::qwen3_tts::{sha256_bytes_hex, sha256_file_hex};

use super::config::StableAudioConfig;
use super::engine::SfxEngine;
use super::sampler::plan_latent_shape;
use super::sidecar::SfxSidecarRecord;
use super::smoke_helpers_tests::{
    chime_request, max_abs_diff, measure_wav, models_cache_dir, pearson, smokes_dir,
    SilentProgress, TestRes,
};

#[test]
#[ignore = "real-weight SFX 3x5s Metal smoke with repeat and diff-seed control (GOAL-021 C08)"]
fn smoke_sfx_chime_5s() -> TestRes<()> {
    let dev = crate::metal_device(0)?;
    assert!(
        matches!(dev, Device::Metal(_)),
        "Metal device required for SFX smoke"
    );
    let gguf = models_cache_dir().join("stable-audio-3-small-sfx-q8_0.gguf");
    assert!(gguf.is_file(), "SFX GGUF missing at {}", gguf.display());
    let t_sha0 = Instant::now();
    let sha = sha256_file_hex(&gguf)?;
    assert_eq!(
        sha, "bfe435d2c5841868a7025433929ee250e51e491be369a279f341221539c71841",
        "SFX GGUF sha256 mismatch before smoke launch"
    );
    println!(
        "SFX_SMOKE_PRECHECK sha256 verified in {:.2}s",
        t_sha0.elapsed().as_secs_f64()
    );

    let out_dir = smokes_dir();
    std::fs::create_dir_all(&out_dir)?;
    for entry in std::fs::read_dir(&out_dir)? {
        let p = entry?.path();
        if p.is_file() {
            std::fs::remove_file(&p)?;
        }
    }

    let cfg = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    let plan5 = plan_latent_shape(&cfg, 5.0, 6.0)?;
    assert_eq!(
        plan5.latent_tokens, 120,
        "planned latent tokens for 5s must be 120"
    );
    assert_eq!(
        plan5.audio_sample_size, 491_520,
        "planned padded audio samples for 5s must be 491520"
    );

    let mut eng = SfxEngine::new(gguf.clone(), Some(dev))?;
    eng.set_output_dir(out_dir.clone());
    let cancel = CancelToken::new();
    let mut prog = SilentProgress;
    let mut runs: Vec<serde_json::Value> = Vec::new();
    let mut waveforms: Vec<Vec<f32>> = Vec::new();
    let mut durations: Vec<f64> = Vec::new();
    let mut wall_secs: Vec<f64> = Vec::new();
    let expected_ch = cfg.audio_channels.to_u16().ok_or("channels u16")?;

    for (label, seed) in [
        ("main_seed42", 42u64),
        ("repeat_seed42", 42u64),
        ("control_seed43", 43u64),
    ] {
        let t0 = Instant::now();
        let art = eng.generate(&chime_request(seed), &cancel, &mut prog)?;
        let wall_s = t0.elapsed().as_secs_f64();
        assert!(
            art.path.is_file() && art.sidecar_path.is_file(),
            "{label} wav/sidecar must exist"
        );
        assert_eq!(art.channels, expected_ch, "channels must be stereo");
        assert_eq!(
            art.sample_rate, cfg.sample_rate,
            "sample rate must match config"
        );

        let m = measure_wav(&art.path, cfg.sample_rate, expected_ch)?;
        let text = std::fs::read_to_string(&art.sidecar_path)?;
        let side: SfxSidecarRecord = serde_json::from_str(&text)?;
        assert_eq!(
            side.sha256_wav,
            sha256_file_hex(&art.path)?,
            "{label} sidecar sha256 mismatch"
        );
        assert_eq!(
            side.sha256_wav,
            sha256_bytes_hex(&std::fs::read(&art.path)?)
        );
        assert!(
            side.attribution.contains("Stability AI"),
            "attribution present"
        );
        assert!(
            side.licence.contains("Stability AI Community License"),
            "licence string"
        );
        assert!(
            side.licence_notice.contains("1,000,000"),
            "licence notice revenue note"
        );
        assert!(side.synthetic_media, "synthetic_media flag true");
        assert!(!side.prompt.is_empty(), "sidecar prompt recorded");
        assert_eq!(side.seed, seed, "sidecar seed recorded");
        let one_frame = 1.0 / f64::from(cfg.sample_rate);
        assert!(
            (side.duration_sec - m.duration_s).abs() <= one_frame,
            "{label} sidecar duration equals WAV duration within 1 frame"
        );

        assert!(
            (4.25..=5.75).contains(&m.duration_s),
            "{label} duration {} outside 4.25..=5.75s",
            m.duration_s
        );
        assert!(m.rms > 1e-4, "{label} waveform silent rms={}", m.rms);
        assert!(m.peak <= 1.0, "{label} peak {} exceeds 1.0", m.peak);
        assert!(
            m.non_clip_ratio >= 0.98,
            "{label} non_clip {} < 0.98",
            m.non_clip_ratio
        );

        println!(
            "SFX_SMOKE_RUN label={label} wall_s={wall_s:.2} duration_s={:.4} rms={:.5} peak={:.4} non_clip={:.4}",
            m.duration_s, m.rms, m.peak, m.non_clip_ratio
        );
        wall_secs.push(wall_s);
        durations.push(m.duration_s);
        waveforms.push(m.samples);
        runs.push(serde_json::json!({
            "label": label,
            "seed": seed,
            "wav_path": art.path.display().to_string(),
            "sidecar_path": art.sidecar_path.display().to_string(),
            "sha256_wav": side.sha256_wav,
            "duration_s": m.duration_s,
            "sidecar_duration_s": side.duration_sec,
            "sample_rate": m.sample_rate,
            "channels": m.channels,
            "rms": m.rms,
            "peak": m.peak,
            "non_clip_ratio": m.non_clip_ratio,
            "wall_s": wall_s,
        }));
    }

    let corr42 = pearson(&waveforms[0], &waveforms[1])?;
    let repeat_max_abs_diff = max_abs_diff(&waveforms[0], &waveforms[1]);
    let diff_seed_max_abs_diff = max_abs_diff(&waveforms[0], &waveforms[2]);
    println!(
        "SFX_SMOKE_CONTROL corr_seed42={corr42:.6} repeat_max_abs_diff={repeat_max_abs_diff:.6} diff_seed_max_abs_diff={diff_seed_max_abs_diff:.6}"
    );

    for entry in std::fs::read_dir(&out_dir)? {
        let name = entry?.file_name().to_string_lossy().to_string();
        assert!(
            !name.starts_with(".tmp_"),
            "leftover temp file in output dir: {name}"
        );
    }
    assert!(
        (durations[0] - 5.0).abs() <= 0.75,
        "never default 120s duration"
    );
    assert!(corr42 >= 0.99, "seed 42 repeat correlation {corr42} < 0.99");
    assert!(
        diff_seed_max_abs_diff > 1e-4,
        "different seed max_abs_diff {diff_seed_max_abs_diff} <= 1e-4"
    );

    let report = serde_json::json!({
        "smoke": "smoke_sfx_chime_5s",
        "all_pass": true,
        "device": "Metal",
        "gguf_sha256": sha,
        "prompt": "A soft electronic chime, bright and spacious",
        "requested_duration_sec": 5.0,
        "latent_sample_size": plan5.latent_tokens,
        "audio_sample_size": plan5.audio_sample_size,
        "repeat_corr_seed42": corr42,
        "repeat_max_abs_diff_seed42": repeat_max_abs_diff,
        "diff_seed_max_abs_diff_42_vs_43": diff_seed_max_abs_diff,
        "wall_secs": wall_secs,
        "runs": runs,
    });
    let metrics_path = out_dir.join("smoke_sfx_metrics.json");
    std::fs::write(&metrics_path, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("SFX_SMOKE_OK wrote {}", metrics_path.display());
    Ok(())
}
