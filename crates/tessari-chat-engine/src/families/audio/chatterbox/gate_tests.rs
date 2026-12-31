//! Non-ignored unit tests for consent gate, language/param validation and ref caps/hashes.

use std::fs;

use candle_core::Device;

use super::harness::{count_ext_files, TempDirGuard};
use super::pipeline::{ChatterboxPaths, ChatterboxTtsEngine};
use super::request::TtsRequest;
use super::sidecar::SidecarRecord;
use crate::cancel::CancelToken;
use crate::error::ErrorCategory;
use crate::progress::ProgressSnapshot;

#[test]
fn chatterbox_consent_gate_refuses_without_flag() {
    let td = TempDirGuard::new("consent");
    let nonexistent = td.path().join("must_never_be_read_nonexistent.wav");
    assert!(!nonexistent.exists());

    let req = TtsRequest::default_voice("Привет", "ru").with_ref_audio(&nonexistent, false);
    let err = req
        .validate()
        .expect_err("non-consented ref must be refused");
    assert_eq!(
        err.category(),
        ErrorCategory::Validation,
        "consent category"
    );
    assert!(
        err.to_string().to_lowercase().contains("consent"),
        "consent refusal message must mention consent, got: {err}"
    );

    let out_dir = td.path().join("out");
    let mut eng = ChatterboxTtsEngine::load(
        &ChatterboxPaths::default_local().expect("paths"),
        Some(Device::Cpu),
    )
    .expect("engine handle loads lazily without weights");
    eng.set_output_dir(out_dir.clone());
    let mut sink = |_s: ProgressSnapshot| {};
    let gerr = eng
        .generate(&req, &CancelToken::new(), &mut sink)
        .expect_err("engine must refuse without consent");
    assert_eq!(gerr.category(), ErrorCategory::Validation);
    assert!(gerr.to_string().to_lowercase().contains("consent"));
    assert_eq!(count_ext_files(&out_dir, "wav"), 0);
    assert_eq!(count_ext_files(&out_dir, "json"), 0);
    assert_eq!(
        eng.resident_bytes(),
        0,
        "no weights loaded on consent refusal"
    );

    assert!(TtsRequest::default_voice("Привет", "ru").validate().is_ok());
    let ref_wav = td.path().join("ref.wav");
    super::super::wav_io::write_wav_f32(&ref_wav, &[0.1f32, -0.1, 0.2, -0.2], 24_000)
        .expect("ref wav");
    let ok_req = TtsRequest::default_voice("Привет", "ru").with_ref_audio(&ref_wav, true);
    assert!(ok_req.validate().is_ok());
}

#[test]
fn chatterbox_tts_req_language_and_params_validation() {
    let base = TtsRequest::default_voice("Проверка текста.", "ru");
    assert!(base.validate().is_ok());

    for bad_lang in ["xx", "zz", ""] {
        let mut r = base.clone();
        r.speech.language = bad_lang.to_string();
        let e = r.validate().expect_err("unsupported language refused");
        assert_eq!(e.category(), ErrorCategory::Validation);
    }
    let mut zh = base.clone();
    zh.speech.language = "zh".to_string();
    assert!(
        zh.validate().is_ok(),
        "zh is in supported language set (tokenizer rejects zh explicitly later)"
    );

    let mut empty_t = base.clone();
    empty_t.speech.text = "   ".to_string();
    assert_eq!(
        empty_t.validate().expect_err("empty refused").category(),
        ErrorCategory::Validation
    );

    let mut bad_temp = base.clone();
    bad_temp.speech.temperature = 0.0;
    assert_eq!(
        bad_temp.validate().expect_err("temp refused").category(),
        ErrorCategory::Validation
    );

    let mut bad_cfg = base.clone();
    bad_cfg.speech.cfg_weight = -0.1;
    assert_eq!(
        bad_cfg.validate().expect_err("cfg refused").category(),
        ErrorCategory::Validation
    );

    let mut bad_ex = base.clone();
    bad_ex.speech.exaggeration = -1.0;
    assert_eq!(
        bad_ex.validate().expect_err("ex refused").category(),
        ErrorCategory::Validation
    );

    let mut named_voice = base;
    named_voice.speech.voice = Some("nonexistent_preset".to_string());
    assert_eq!(
        named_voice
            .validate()
            .expect_err("voice preset refused")
            .category(),
        ErrorCategory::Validation
    );
}

#[test]
fn chatterbox_tts_req_reference_file_cap_sparse_guard() {
    let td = TempDirGuard::new("cap");
    let cap = super::super::wav_io::MAX_AUDIO_FILE_BYTES;

    let exact_path = td.path().join("exact_cap.wav");
    let f = fs::File::create(&exact_path).expect("create sparse");
    f.set_len(cap).expect("set len exact cap");
    drop(f);
    let ok_req = TtsRequest::default_voice("Проверка", "ru").with_ref_audio(&exact_path, true);
    assert!(
        ok_req.validate().is_ok(),
        "file at exact cap passes size precheck"
    );

    let over_path = td.path().join("over_cap.wav");
    let f2 = fs::File::create(&over_path).expect("create sparse over");
    f2.set_len(cap + 1).expect("set len over cap");
    drop(f2);
    let over_req = TtsRequest::default_voice("Проверка", "ru").with_ref_audio(&over_path, true);
    let e = over_req
        .validate()
        .expect_err("file over 100 MiB cap refused before reading");
    assert_eq!(e.category(), ErrorCategory::Validation);
}

#[test]
fn chatterbox_tts_req_sidecar_consent_and_ref_hash_semantics() {
    let td = TempDirGuard::new("consent_rec");
    let ref_wav = td.path().join("ref.wav");
    let pcm = vec![0.2f32, -0.2, 0.1, -0.1, 0.3, -0.3];
    super::super::wav_io::write_wav_f32(&ref_wav, &pcm, 24_000).expect("write ref");
    let ref_sha = crate::media_io::sha256_file_hex(&ref_wav).expect("ref sha");

    let default_req = TtsRequest::default_voice("Привет", "ru");
    assert!(!default_req.consent_confirmed);
    let d_rec = SidecarRecord::from_request(&default_req, 5, 1.0, "abc", None);
    assert!(!d_rec.consent_confirmed);
    assert!(!d_rec.used_voice_ref);
    assert!(d_rec.voice_ref_sha256.is_none());
    assert!(d_rec.synthetic_media);
    assert_eq!(d_rec.seed, 5);

    let clone_req = TtsRequest::default_voice("Привет", "ru").with_ref_audio(&ref_wav, true);
    let c_rec = SidecarRecord::from_request(&clone_req, 5, 1.0, "wavhash", Some(ref_sha.clone()));
    assert!(
        c_rec.consent_confirmed,
        "consent_confirmed=true must be recorded true when ref used with consent"
    );
    assert!(c_rec.used_voice_ref);
    assert_eq!(c_rec.voice_ref_sha256.as_deref(), Some(ref_sha.as_str()));

    let r_with_flag = TtsRequest {
        consent_confirmed: true,
        ..TtsRequest::default_voice("Привет", "ru")
    };
    let f_rec = SidecarRecord::from_request(&r_with_flag, 9, 1.0, "h", None);
    assert!(f_rec.consent_confirmed && !f_rec.used_voice_ref);
    assert_eq!(f_rec.seed, 9);
}
