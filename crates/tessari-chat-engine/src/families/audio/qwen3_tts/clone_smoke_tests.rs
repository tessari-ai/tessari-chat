//! Ignored real-weight Base voice clone smoke on Metal (GOAL-021 C08).

use std::fs;
use std::path::{Path, PathBuf};

use candle_core::Device;

use super::pipeline::{Qwen3TtsEngine, Qwen3TtsPaths, Qwen3TtsRequest};
use super::sidecar::sha256_bytes_hex;
use super::smoke_helpers_tests::{
    model_info_for, overlap_max_abs_diff, prepare_smokes_dir, run_and_record, speaker_cosines,
    spec_json, verified_gguf_entry, write_metrics,
};
use super::{Qwen3TtsConfig, TtsModelType};
use crate::families::audio::wav_io;
use crate::job::SeedSpec;
use crate::weights::gguf::PackedGguf;

#[test]
#[ignore = "real-weight Base x_vector_only clone on Metal + ECAPA speaker differential + seed control (GOAL-021 C08)"]
fn smoke_qwen3_tts_base_clone() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dev = crate::metal_device(0)?;
    assert!(
        matches!(dev, Device::Metal(_)),
        "Metal device required for Base smoke"
    );
    let spec = spec_json()?;
    let rules = &spec["step4_smoke_rules"]["base_clone_rules"];
    let (gguf_path, sha, entry) =
        verified_gguf_entry(&spec, "qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf")?;
    let smokes = prepare_smokes_dir()?;
    let info = model_info_for(TtsModelType::Base, "Qwen3-TTS 1.7B Base", &sha, &entry)?;
    let mut eng = Qwen3TtsEngine::new(
        Qwen3TtsPaths {
            model_gguf: gguf_path.clone(),
        },
        info,
        smokes.clone(),
        Some(dev.clone()),
    )?;

    let b_src = rules["ref_wav_source"]
        .as_str()
        .ok_or("missing ref_wav_source")?;
    let pcm_b = wav_io::read_wav(Path::new(b_src))?;
    if pcm_b.sample_rate != 24000 || pcm_b.samples.len() < 192000 {
        return Err(format!(
            "unexpected b.wav sr/len: {} / {}",
            pcm_b.sample_rate,
            pcm_b.samples.len()
        )
        .into());
    }
    let ref_slice = &pcm_b.samples[..192000];
    let ref_prep_path = smokes.join("base_ref_0_8s_f32.wav");
    wav_io::write_wav_f32(&ref_prep_path, ref_slice, 24000)?;
    let ref_prep_sha = sha256_bytes_hex(&fs::read(&ref_prep_path)?);

    let other_src = rules["other_speaker_wav_source"]
        .as_str()
        .ok_or("missing other_speaker_wav_source")?;
    let pcm_o = wav_io::read_wav(Path::new(other_src))?;
    let n_other = pcm_o
        .samples
        .len()
        .min(usize::try_from(pcm_o.sample_rate)?.saturating_mul(8));
    let other_slice = &pcm_o.samples[..n_other];

    let req = Qwen3TtsRequest {
        text: rules["text"].as_str().ok_or("text missing")?.to_string(),
        language: "en".to_string(),
        speaker: None,
        instruct: None,
        voice_ref: Some(ref_prep_path.clone()),
        reference_text: None,
        consent_confirmed: true,
        seed: SeedSpec::Fixed(42),
        max_new_tokens: 512,
        ..Qwen3TtsRequest::default()
    };
    assert!(
        req.x_vector_only_mode,
        "x_vector_only_mode must remain default true"
    );
    assert!(
        req.reference_text.is_none(),
        "reference_text must be None (no ASR)"
    );

    let mut clips = serde_json::Map::new();
    let (wav1, sc1) = run_and_record(
        &mut eng,
        &req,
        "base_clone_seed42",
        "base_clone",
        &mut clips,
    )?;
    if sc1.mode != "x_vector_only_base_clone"
        || !sc1.used_voice_ref
        || !sc1.x_vector_only
        || !sc1.consent_confirmed
        || sc1.voice_ref_sha256.as_deref() != Some(ref_prep_sha.as_str())
    {
        return Err(format!("Base sidecar contract mismatch: {sc1:?}").into());
    }
    if eng.last_phase_stats.ecapa_resident_during_talker != 0 {
        return Err("ecapa resident during talker != 0".into());
    }

    let req2 = Qwen3TtsRequest {
        seed: SeedSpec::Fixed(43),
        ..req.clone()
    };
    let (wav2, _) = run_and_record(
        &mut eng,
        &req2,
        "base_clone_seed43_control",
        "base_clone_control",
        &mut clips,
    )?;
    let diff_overlap = overlap_max_abs_diff(&wav1, &wav2);
    let differs = diff_overlap > 1e-3 || wav1.len() != wav2.len();
    if !differs {
        return Err("seed=43 control waveform did not differ from seed=42".into());
    }

    let packed = PackedGguf::open(&gguf_path)?;
    let cfg = Qwen3TtsConfig::from_json_bytes(packed.sidecar("config.json")?)?;
    let clone_wav = clips["base_clone_seed42"]["wav_path"]
        .as_str()
        .map(PathBuf::from)
        .ok_or("missing clone wav path in clips")?;
    let (c_ref, c_other, c_co) = speaker_cosines(
        &packed,
        &cfg,
        (ref_slice, 24000),
        &clone_wav,
        (other_slice, pcm_o.sample_rate),
        &dev,
    )?;
    drop(packed);
    let rule_pass = c_ref > 0.0 && c_ref > c_other;
    if !rule_pass {
        return Err(
            format!("speaker cosine rule failed: clone_ref={c_ref}, other_ref={c_other}").into(),
        );
    }

    write_metrics(
        &smokes.join("smoke_base_clone_metrics.json"),
        &serde_json::json!({
            "model": "base",
            "weights_sha256": sha,
            "weights_sha_matches_spec": true,
            "device": "metal",
            "variant": "Base",
            "x_vector_only_mode_default": true,
            "reference_text": null,
            "ref_prepared_wav_path": ref_prep_path.to_string_lossy(),
            "ref_prepared_sha256": ref_prep_sha,
            "ref_source_slice_seconds": [0.0, 8.0],
            "other_speaker_slice_seconds": [0.0, 8.0],
            "clips": clips,
            "speaker_similarity": {
                "clone_ref_cosine": c_ref,
                "other_ref_cosine": c_other,
                "clone_other_cosine": c_co,
                "pre_registered_rule": "clone_ref_cosine > 0.0 AND clone_ref_cosine > other_ref_cosine",
                "rule_passed": rule_pass,
            },
            "diff_seed_control": {
                "overlap_max_abs_diff": diff_overlap,
                "len_seed42": wav1.len(),
                "len_seed43": wav2.len(),
                "differs": differs,
            },
            "phase_unload_ok": true,
            "observed_child_pids": [],
            "all_smoke_assertions_passed": true,
        }),
    )?;
    Ok(())
}
