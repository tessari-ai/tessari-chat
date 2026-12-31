//! Golden prompt string, tokenizer ID, request validation and UI control specs unit tests.

use std::path::Path;

use serde_json::Value;

use super::config::{
    latent_frames_for_seconds, KeyScale, KEYS, LANGUAGES, MODEL_LICENSE, MODEL_LICENSE_ATTRIBUTION,
    TIMESIGNATURES,
};
use super::prompt::{build_prompts, tokenize_prompt_set};
use super::request::{ace_step_control_specs, MusicRequest};
use super::tokenize::PromptTokenizer;
use crate::error::ErrorCategory;
use crate::job::SeedSpec;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/ace_step_prompt_cases.json")).unwrap()
}

fn req_from_json(v: &Value) -> MusicRequest {
    let keyscale = v["keyscale"].as_str().map(|s| KeyScale::parse(s).unwrap());
    MusicRequest {
        tags: v["tags"].as_str().unwrap().to_string(),
        lyrics: v["lyrics"].as_str().unwrap().to_string(),
        language: v["language"].as_str().unwrap().to_string(),
        bpm: v["bpm"].as_u64().map(|n| n as u32),
        keyscale,
        timesignature: v["timesignature"].as_str().unwrap().to_string(),
        duration_sec: v["duration_sec"].as_f64().unwrap(),
        steps: v["steps"].as_u64().unwrap() as u32,
        seed: SeedSpec::Fixed(v["seed"].as_u64().unwrap()),
        generate_audio_codes: v["generate_audio_codes"].as_bool().unwrap(),
        cfg_scale: v["cfg_scale"].as_f64().unwrap(),
        temperature: v["temperature"].as_f64().unwrap(),
        top_p: v["top_p"].as_f64().unwrap(),
        top_k: v["top_k"].as_u64().unwrap() as usize,
        min_p: v["min_p"].as_f64().unwrap(),
        cfg: 1.0,
    }
}

#[test]
fn ace_step_prompt_golden_10_cases_strings_exact() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 10);
    let mut exact = 0usize;
    for c in cases {
        let req = req_from_json(&c["request"]);
        let seed = req.seed.resolve_batch_seed().unwrap();
        let set = build_prompts(&req, seed).unwrap();
        assert_eq!(set.lm_prompt, c["prompts"]["lm_prompt"].as_str().unwrap());
        assert_eq!(
            set.lm_prompt_negative,
            c["prompts"]["lm_prompt_negative"].as_str().unwrap()
        );
        assert_eq!(set.lyrics, c["prompts"]["lyrics"].as_str().unwrap());
        assert_eq!(set.qwen3_06b, c["prompts"]["qwen3_06b"].as_str().unwrap());
        exact += 1;
    }
    assert_eq!(exact, 10);
}

#[test]
fn ace_step_tokenizer_40_golden_id_lists_exact() {
    let tok = PromptTokenizer::load(Path::new(
        "/opt/work/llms/image-generators/ComfyUI/comfy/text_encoders/qwen25_tokenizer",
    ))
    .unwrap();
    let f = fixture();
    let mut exact_lists = 0usize;
    for c in f["cases"].as_array().unwrap() {
        let set = build_prompts(
            &req_from_json(&c["request"]),
            c["request"]["seed"].as_u64().unwrap(),
        )
        .unwrap();
        let ids = tokenize_prompt_set(&tok, &set).unwrap();
        let four = [
            ("lm_prompt", ids.lm_prompt_ids),
            ("lm_prompt_negative", ids.lm_prompt_negative_ids),
            ("lyrics", ids.lyrics_ids),
            ("qwen3_06b", ids.qwen3_06b_ids),
        ];
        for (key, got) in four {
            let expected: Vec<u32> = c["token_ids"][key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(
                got, expected,
                "token ids mismatch on {} for {key}",
                c["name"]
            );
            exact_lists += 1;
        }
    }
    assert_eq!(exact_lists, 40);
}

#[test]
fn ace_step_prompt_edge_cases_bpm_none_and_cfg1() {
    let f = fixture();
    for c in f["edge_cases"].as_array().unwrap() {
        let req = req_from_json(&c["request"]);
        let seed = req.seed.resolve_batch_seed().unwrap();
        let set = build_prompts(&req, seed).unwrap();
        assert_eq!(set.lm_prompt, c["prompts"]["lm_prompt"].as_str().unwrap());
        assert_eq!(
            set.lm_prompt_negative,
            c["prompts"]["lm_prompt_negative"].as_str().unwrap()
        );
        assert_eq!(set.lyrics, c["prompts"]["lyrics"].as_str().unwrap());
        assert_eq!(set.qwen3_06b, c["prompts"]["qwen3_06b"].as_str().unwrap());
    }
}

#[test]
fn ace_step_prompt_keyscale_none_omits_cot_and_na_cap() {
    let f = fixture();
    let c9 = &f["cases"][8];
    assert!(c9["request"]["keyscale"].is_null());
    let req = req_from_json(&c9["request"]);
    let set = build_prompts(&req, 2024).unwrap();
    assert!(set.qwen3_06b.contains("- keyscale: N/A"));
    assert!(!set.lm_prompt.contains("keyscale:"));
}

#[test]
fn ace_step_keyscale_15_music_keys_accepted_and_invalid_refused() {
    assert_eq!(KeyScale::parse("C major").unwrap().as_str(), "C major");
    assert_eq!(KEYS.len(), 15);
    for k in KEYS {
        assert_eq!(KeyScale::parse(k).unwrap().to_string(), k);
        assert_eq!(KeyScale::try_from(k).unwrap().as_str(), k);
    }
    for bad in ["H major", "C dorian", "", "unspecified"] {
        let err = KeyScale::parse(bad).unwrap_err();
        assert_eq!(err.category(), ErrorCategory::Validation);
        assert_eq!(err.code(), "validation");
    }
}

#[test]
fn ace_step_request_bpm_boundaries_and_none() {
    let mut r = MusicRequest::default();
    r.validate().unwrap();
    r.bpm = Some(10);
    r.validate().unwrap();
    r.bpm = Some(300);
    r.validate().unwrap();
    r.bpm = None;
    r.validate().unwrap();
    for bad in [Some(9), Some(301), Some(0)] {
        r.bpm = bad;
        let err = r.validate().unwrap_err();
        assert_eq!(err.category(), ErrorCategory::Validation);
    }
}

#[test]
fn ace_step_request_duration_bounds_and_nonfinite_refused() {
    let mut r = MusicRequest {
        duration_sec: 1.0,
        ..MusicRequest::default()
    };
    r.validate().unwrap();
    r.duration_sec = 240.0;
    r.validate().unwrap();
    for bad in [0.0, -1.0, 240.1, f64::NAN, f64::INFINITY] {
        r.duration_sec = bad;
        assert_eq!(
            r.validate().unwrap_err().category(),
            ErrorCategory::Validation
        );
    }
}

#[test]
fn ace_step_request_timesignature_and_language_allowlists() {
    let mut r = MusicRequest::default();
    r.validate().unwrap();
    assert_eq!(LANGUAGES.len(), 51);
    assert!(LANGUAGES.contains(&"ru") && LANGUAGES.contains(&"en"));
    for ts in TIMESIGNATURES {
        r.timesignature = ts.to_string();
        r.validate().unwrap();
    }
    for lang in LANGUAGES {
        r.language = lang.to_string();
        r.validate().unwrap();
    }
    r.timesignature = "5".to_string();
    assert_eq!(
        r.validate().unwrap_err().category(),
        ErrorCategory::Validation
    );
    r.timesignature = "4".to_string();
    r.language = "xx".to_string();
    assert_eq!(
        r.validate().unwrap_err().category(),
        ErrorCategory::Validation
    );
}

#[test]
fn ace_step_request_steps_and_text_and_planner_ranges() {
    let mut r = MusicRequest::default();
    r.validate().unwrap();
    r.steps = 1;
    r.validate().unwrap();
    r.steps = 200;
    r.validate().unwrap();
    for bad_steps in [0, 201] {
        r.steps = bad_steps;
        assert_eq!(
            r.validate().unwrap_err().category(),
            ErrorCategory::Validation
        );
    }
    r.steps = 8;
    r.tags = "a".repeat(4001);
    assert_eq!(
        r.validate().unwrap_err().category(),
        ErrorCategory::Validation
    );
    r.tags = String::new();
    r.cfg_scale = -0.5;
    assert_eq!(
        r.validate().unwrap_err().category(),
        ErrorCategory::Validation
    );
}

#[test]
fn ace_step_control_specs_exact_nine_keys_and_valid() {
    let specs = ace_step_control_specs();
    let keys: Vec<&str> = specs.iter().map(|s| s.key.as_str()).collect();
    assert_eq!(
        keys,
        vec![
            "tags",
            "lyrics",
            "language",
            "bpm",
            "keyscale",
            "timesignature",
            "duration_sec",
            "steps",
            "seed"
        ]
    );
    for s in &specs {
        s.validate().unwrap();
    }
}

#[test]
fn ace_step_latent_frames_basic_before_constants_check() {
    assert_eq!(latent_frames_for_seconds(1.0).unwrap(), 25);
    assert_eq!(MODEL_LICENSE, "apache-2.0");
    assert!(MODEL_LICENSE_ATTRIBUTION.contains("Comfy-Org/ACE-Step-1.5"));
    assert!(MODEL_LICENSE_ATTRIBUTION.contains("ACE-Music/acestep-v15-turbo-shift3"));
}
