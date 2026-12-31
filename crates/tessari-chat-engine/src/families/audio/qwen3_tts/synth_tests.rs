//! Unit tests for Qwen3-TTS request rules and typed sidecar build.

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::Error;
use crate::job::SeedSpec;

use super::pipeline::{Qwen3TtsModelInfo, Qwen3TtsPaths, Qwen3TtsRequest};
use super::sidecar::{OutputMeta, Qwen3TtsSidecar};
use super::tensor_tests::{is_val, Res};
use super::{TextConditioningMode, TtsModelType};

pub(super) struct TempDirGuard(pub(super) PathBuf);

impl TempDirGuard {
    pub(super) fn new(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!("q3_d_{tag}_{}", uuid::Uuid::new_v4().simple())))
    }
    pub(super) fn make(&self) -> Res<&Path> {
        fs::create_dir_all(&self.0)?;
        Ok(&self.0)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn file_count(p: &Path) -> usize {
    fs::read_dir(p).map(|it| it.count()).unwrap_or(0)
}

pub(super) fn info(variant: TtsModelType) -> Qwen3TtsModelInfo {
    Qwen3TtsModelInfo {
        variant,
        model_name: "Qwen3-TTS 1.7B".to_string(),
        source_repo: "audio-cpp/audio.cpp-gguf".to_string(),
        source_url: "https://huggingface.co/audio-cpp/audio.cpp-gguf".to_string(),
        weights_sha256: "a".repeat(64),
        attribution: "Qwen3-TTS by Qwen — Apache-2.0".to_string(),
        licence: "Apache-2.0".to_string(),
    }
}

pub(super) fn meta() -> OutputMeta {
    OutputMeta {
        voice: "vivian".to_string(),
        instruct: None,
        language: "ru".to_string(),
        seed: 42,
        model: "Qwen3-TTS 1.7B".to_string(),
        variant: "custom_voice".to_string(),
        source_repo: "audio-cpp/audio.cpp-gguf".to_string(),
        source_url: "https://huggingface.co/audio-cpp/audio.cpp-gguf".to_string(),
        weights_sha256: "b".repeat(64),
        attribution: "Qwen3-TTS by Qwen — Apache-2.0".to_string(),
        licence: "Apache-2.0".to_string(),
        consent_confirmed: false,
        voice_ref_sha256: None,
    }
}

pub(super) fn paths_dummy() -> Qwen3TtsPaths {
    Qwen3TtsPaths {
        model_gguf: PathBuf::from("/nonexistent/dummy_model.gguf"),
    }
}

pub(super) fn cv_req() -> Qwen3TtsRequest {
    Qwen3TtsRequest {
        text: "Привет".to_string(),
        language: "ru".to_string(),
        speaker: Some("Vivian (default)".to_string()),
        seed: SeedSpec::Fixed(7),
        ..Qwen3TtsRequest::default()
    }
}

#[test]
fn synth_request_defaults_and_validation_rules() -> Res<()> {
    let d = Qwen3TtsRequest::default();
    assert!(d.x_vector_only_mode);
    assert_eq!(d.text_conditioning_mode, TextConditioningMode::Prefill);
    assert!(d.sampling.do_sample);
    assert!((d.sampling.temperature - 0.9).abs() < 1e-6);
    assert_eq!(d.sampling.top_k, 50);
    assert!((d.sampling.repetition_penalty - 1.05).abs() < 1e-6);

    let ok = cv_req();
    assert!(ok.validate_for_variant(TtsModelType::CustomVoice).is_ok());
    let mut bad_spk = ok.clone();
    bad_spk.speaker = Some("not_a_real_speaker".to_string());
    assert!(matches!(
        bad_spk.validate_for_variant(TtsModelType::CustomVoice),
        Err(Error::Unsupported { .. })
    ));
    let mut ref_on_cv = ok.clone();
    ref_on_cv.voice_ref = Some(PathBuf::from("/tmp/ref.wav"));
    ref_on_cv.consent_confirmed = true;
    assert!(matches!(
        ref_on_cv.validate_for_variant(TtsModelType::CustomVoice),
        Err(Error::Unsupported { .. })
    ));
    let mut icl = ok.clone();
    icl.x_vector_only_mode = false;
    assert!(matches!(
        icl.validate_for_variant(TtsModelType::CustomVoice),
        Err(Error::Unsupported { .. })
    ));

    let base = Qwen3TtsRequest {
        text: "clone this".to_string(),
        language: "en".to_string(),
        speaker: None,
        voice_ref: Some(PathBuf::from("/tmp/ref.wav")),
        reference_text: None,
        x_vector_only_mode: true,
        consent_confirmed: true,
        ..Qwen3TtsRequest::default()
    };
    assert!(
        base.validate_for_variant(TtsModelType::Base).is_ok(),
        "Base x_vector default accepts reference_text=None without ASR"
    );
    let mut base_spk = base.clone();
    base_spk.speaker = Some("Vivian".to_string());
    assert!(matches!(
        base_spk.validate_for_variant(TtsModelType::Base),
        Err(Error::Unsupported { .. })
    ));
    let mut base_icl = base.clone();
    base_icl.x_vector_only_mode = false;
    assert!(matches!(
        base_icl.validate_for_variant(TtsModelType::Base),
        Err(Error::Unsupported { .. })
    ));
    let mut no_consent = base;
    no_consent.consent_confirmed = false;
    assert!(is_val(no_consent.validate_for_variant(TtsModelType::Base)));
    Ok(())
}

#[test]
fn synth_sidecar_build_fields_and_synthetic_flag() -> Res<()> {
    let s = Qwen3TtsSidecar::build(&meta(), 24000, 4800, &"d".repeat(64))?;
    assert_eq!(s.voice, "vivian");
    assert_eq!(s.sample_rate, 24000);
    assert_eq!(s.channels, 1);
    assert!(s.synthetic_media);
    assert!((s.duration_s - 0.2).abs() < 1e-9);
    assert_eq!(s.seed, 42);
    assert_eq!(s.sha256_wav, "d".repeat(64));
    let v = serde_json::to_value(&s)?;
    for k in [
        "voice",
        "instruct",
        "language",
        "seed",
        "sample_rate",
        "channels",
        "duration_s",
        "model",
        "variant",
        "source_repo",
        "source_url",
        "weights_sha256",
        "attribution",
        "licence",
        "synthetic_media",
        "consent_confirmed",
        "voice_ref_sha256",
        "sha256_wav",
    ] {
        assert!(v.get(k).is_some(), "missing sidecar field {k}");
    }
    assert_eq!(v["synthetic_media"], serde_json::json!(true));
    assert_eq!(v["channels"], serde_json::json!(1));
    let back: Qwen3TtsSidecar = serde_json::from_value(v)?;
    assert_eq!(back, s);
    Ok(())
}
