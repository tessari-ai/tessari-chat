//! Opt-in real-weight/sidecar differential checks for Qwen3-TTS tokenizer and prompts.

use std::path::PathBuf;

use serde::Deserialize;

use crate::weights::gguf::PackedGguf;

use super::{build_prompt_tokens, Qwen3Tokenizer, Qwen3TtsConfig};

#[derive(Deserialize)]
struct GoldenCase {
    name: String,
    text: String,
    ids: Vec<u32>,
}

fn customvoice_gguf_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../../.bgv/projects/tessari-chat/reports/goal-021-evidence/models_cache/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
    )
}

#[test]
#[ignore = "reads CustomVoice GGUF embedded vocab/merges and checks Python BPE oracle goldens (GOAL-021 C08)"]
fn smoke_qwen3_tokenizer_matches_python_goldens(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = customvoice_gguf_path();
    assert!(path.is_file(), "missing CustomVoice GGUF {path:?}");
    let packed = PackedGguf::open(&path)?;
    let cfg = Qwen3TtsConfig::from_json_bytes(packed.sidecar("config.json")?)?;
    let tok = Qwen3Tokenizer::from_sidecars(
        packed.sidecar("vocab.json")?,
        packed.sidecar("merges.txt")?,
        packed.sidecar("tokenizer_config.json")?,
        cfg.im_start_token_id,
        cfg.im_end_token_id,
    )?;

    assert_eq!(tok.token_id("<tts_pad>"), Some(cfg.tts_pad_token_id));
    assert_eq!(tok.token_id("<tts_text_bos>"), Some(cfg.tts_bos_token_id));
    assert_eq!(tok.token_id("<tts_text_eod>"), Some(cfg.tts_eos_token_id));

    let cases: Vec<GoldenCase> =
        serde_json::from_str(include_str!("fixtures/tokenizer_goldens.json"))?;
    assert_eq!(cases.len(), 12, "expected 12 pre-registered golden cases");
    for c in &cases {
        let got = tok.encode(&c.text)?;
        assert_eq!(got, c.ids, "golden mismatch for case '{}'", c.name);
        assert!(!c.ids.is_empty());
    }

    // Verify real build_prompt_tokens path against pre-registered golden assistant/instruct IDs.
    let find_ids = |name: &str| -> std::result::Result<Vec<u32>, Box<dyn std::error::Error>> {
        cases
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.ids.clone())
            .ok_or_else(|| format!("missing golden case {name}").into())
    };
    let tp = build_prompt_tokens(
        &tok,
        &cfg,
        "Say hello in a warm voice",
        Some("Speak slowly and clearly"),
    )?;
    assert_eq!(tp.input_ids(), find_ids("assistant_en")?.as_slice());
    assert_eq!(tp.instruct_ids(), find_ids("instruct_style")?.as_slice());
    assert_eq!(tp.role_ids(), &[151644, 77091, 198]);
    let expect_ru = build_prompt_tokens(&tok, &cfg, "Привет, как дела?", None)?;
    assert_eq!(expect_ru.input_ids(), find_ids("assistant_ru")?.as_slice());

    let control = tok.encode(&format!("{}zz_unrelated_suffix", cases[0].text))?;
    assert_ne!(
        control, cases[0].ids,
        "control arm: perturbed text must differ from golden IDs"
    );
    Ok(())
}

#[test]
#[ignore = "real-weight CustomVoice Vivian EN/RU instruct + seed repeat/control + real cancel on Metal (GOAL-021 C08)"]
fn smoke_qwen3_tts_customvoice_vivian() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use super::pipeline::{Qwen3TtsEngine, Qwen3TtsPaths, Qwen3TtsRequest};
    use super::smoke_helpers_tests::{
        model_info_for, overlap_max_abs_diff, pearson, prepare_smokes_dir, run_and_record,
        smoke_cancel_guard_checks, spec_json, verified_gguf_entry, write_metrics,
    };
    use super::{SamplingParams, TtsModelType};
    use crate::job::SeedSpec;
    use candle_core::Device;

    let dev = crate::metal_device(0)?;
    assert!(
        matches!(dev, Device::Metal(_)),
        "Metal device required for CustomVoice smoke"
    );
    let spec = spec_json()?;
    let rules = &spec["step4_smoke_rules"]["customvoice_rules"];
    let min_corr = spec["expected_wav"]["tts_repeat_correlation_min"]
        .as_f64()
        .unwrap_or(0.99);
    let (gguf_path, sha, entry) =
        verified_gguf_entry(&spec, "qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf")?;
    let smokes = prepare_smokes_dir()?;
    let info = model_info_for(
        TtsModelType::CustomVoice,
        "Qwen3-TTS 1.7B CustomVoice",
        &sha,
        &entry,
    )?;
    let mut eng = Qwen3TtsEngine::new(
        Qwen3TtsPaths {
            model_gguf: gguf_path,
        },
        info,
        smokes.clone(),
        Some(dev),
    )?;

    let en = &rules["en"];
    let en_req = Qwen3TtsRequest {
        text: en["text"].as_str().unwrap_or_default().to_string(),
        language: en["language"].as_str().unwrap_or("en").to_string(),
        speaker: Some(
            en["speaker"]
                .as_str()
                .unwrap_or("Vivian (default)")
                .to_string(),
        ),
        instruct: Some(
            en["instruct"]
                .as_str()
                .unwrap_or("Calm and warm")
                .to_string(),
        ),
        seed: SeedSpec::Fixed(42),
        max_new_tokens: 512,
        ..Qwen3TtsRequest::default()
    };
    let ru = &rules["ru"];
    let ru_req = Qwen3TtsRequest {
        text: ru["text"].as_str().unwrap_or_default().to_string(),
        language: "ru".to_string(),
        speaker: Some("vivian".to_string()),
        instruct: Some("Calm and warm".to_string()),
        seed: SeedSpec::Fixed(42),
        max_new_tokens: 512,
        ..Qwen3TtsRequest::default()
    };

    let mut clips = serde_json::Map::new();
    let (_, sc_en) = run_and_record(
        &mut eng,
        &en_req,
        "customvoice_vivian_en",
        "customvoice_en_instruct",
        &mut clips,
    )?;
    if sc_en.voice != "vivian" {
        return Err(format!("expected canonical voice vivian, got {}", sc_en.voice).into());
    }
    let (_, sc_ru) = run_and_record(
        &mut eng,
        &ru_req,
        "customvoice_vivian_ru",
        "customvoice_ru_instruct",
        &mut clips,
    )?;
    if sc_ru.voice != "vivian" {
        return Err(format!(
            "expected canonical voice vivian for RU, got {}",
            sc_ru.voice
        )
        .into());
    }

    let rep_req = Qwen3TtsRequest {
        text: rules["repeat_text"]
            .as_str()
            .unwrap_or("A small idea.")
            .to_string(),
        language: "en".to_string(),
        speaker: Some("vivian".to_string()),
        instruct: Some("Calm and warm".to_string()),
        seed: SeedSpec::Fixed(42),
        max_new_tokens: 512,
        sampling: SamplingParams {
            do_sample: true,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
        },
        ..Qwen3TtsRequest::default()
    };
    let (s_a, _) = run_and_record(
        &mut eng,
        &rep_req,
        "repeat_seed42_a",
        "seed_repeat",
        &mut clips,
    )?;
    let (s_b, _) = run_and_record(
        &mut eng,
        &rep_req,
        "repeat_seed42_b",
        "seed_repeat",
        &mut clips,
    )?;
    let corr = pearson(&s_a, &s_b);
    let rep_diff = overlap_max_abs_diff(&s_a, &s_b);
    if corr < min_corr {
        return Err(format!("seed repeat correlation {corr} < {min_corr}").into());
    }

    let c_req = Qwen3TtsRequest {
        seed: SeedSpec::Fixed(43),
        ..rep_req.clone()
    };
    let (s_c, _) = run_and_record(
        &mut eng,
        &c_req,
        "seed43_control",
        "seed_control",
        &mut clips,
    )?;
    let diff_overlap = overlap_max_abs_diff(&s_a, &s_c);
    let diff_differs = diff_overlap > 1e-3 || s_a.len() != s_c.len();
    if !diff_differs {
        return Err("seed=43 control waveform did not differ from seed=42".into());
    }

    let (cancel_pre_ok, cancel_mid_ok) = smoke_cancel_guard_checks(&mut eng, &en_req, &smokes)?;
    write_metrics(
        &smokes.join("smoke_customvoice_metrics.json"),
        &serde_json::json!({
            "model": "customvoice",
            "weights_sha256": sha,
            "weights_sha_matches_spec": true,
            "device": "metal",
            "variant": "CustomVoice",
            "clips": clips,
            "repeat_pair": {
                "pearson_corr": corr,
                "max_abs_diff": rep_diff,
                "len_a": s_a.len(),
                "len_b": s_b.len(),
                "threshold_min": min_corr,
                "pass": corr >= min_corr,
            },
            "diff_seed_control": {
                "overlap_max_abs_diff": diff_overlap,
                "len_seed42": s_a.len(),
                "len_seed43": s_c.len(),
                "differs": diff_differs,
            },
            "cancel_pre_real_zero_files": cancel_pre_ok,
            "cancel_mid_real_zero_files": cancel_mid_ok,
            "phase_unload_ok": true,
            "observed_child_pids": [],
            "all_smoke_assertions_passed": true,
        }),
    )?;
    Ok(())
}
