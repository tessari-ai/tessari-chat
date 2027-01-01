//! Unit tests for lazy Qwen3 engine cancellation and backend adapter.

use std::fs;
use std::sync::{Arc, Mutex};

use crate::cancel::CancelToken;
use crate::error::Error;
use crate::families::audio::chatterbox::pipeline::TtsBackend;
use crate::families::audio::chatterbox::request::TtsRequest;
use crate::job::SeedSpec;
use crate::progress::ProgressSnapshot;

use super::pipeline::{Qwen3TtsEngine, Qwen3TtsRequest};
use super::sidecar::{sha256_bytes_hex, Qwen3TtsSidecar};
use super::synth_tests::{cv_req, file_count, info, paths_dummy, TempDirGuard};
use super::tensor_tests::Res;
use super::TtsModelType;

#[test]
fn synth_engine_pre_cancel_and_mid_stage_cancel_leave_zero_files() -> Res<()> {
    let calls_pre = Arc::new(Mutex::new(0usize));
    let c1 = Arc::clone(&calls_pre);
    let td1 = TempDirGuard::new("precancel");
    let dir1 = td1.make()?.to_path_buf();
    let mut eng1 = Qwen3TtsEngine::new_with_fake(
        paths_dummy(),
        info(TtsModelType::CustomVoice),
        dir1.clone(),
        move |_, _, _| {
            let mut g = c1
                .lock()
                .map_err(|_| Error::validation("fake counter lock poisoned"))?;
            *g = g.saturating_add(1);
            Ok((vec![0.1f32; 2400], 24000))
        },
    );
    let tok = CancelToken::new();
    tok.cancel();
    let r1 = eng1.generate_qwen3(&cv_req(), &tok, &mut |_: ProgressSnapshot| {});
    assert!(
        matches!(r1, Err(Error::Cancelled)),
        "expected pre-cancel Cancelled, got {r1:?}"
    );
    let pre_calls = *calls_pre
        .lock()
        .map_err(|_| Error::validation("fake counter lock poisoned"))?;
    assert_eq!(pre_calls, 0, "fake stage must not run on pre-cancel");
    assert_eq!(file_count(&dir1), 0);

    let td2 = TempDirGuard::new("midcancel");
    let dir2 = td2.make()?.to_path_buf();
    let mut eng2 = Qwen3TtsEngine::new_with_fake(
        paths_dummy(),
        info(TtsModelType::CustomVoice),
        dir2.clone(),
        |_, cancel, _| {
            cancel.cancel();
            Ok((vec![0.2f32; 2400], 24000))
        },
    );
    let tok2 = CancelToken::new();
    let r2 = eng2.generate_qwen3(&cv_req(), &tok2, &mut |_: ProgressSnapshot| {});
    assert!(
        matches!(r2, Err(Error::Cancelled)),
        "cancel during fake talker stage must yield Cancelled even if stage returns Ok"
    );
    assert_eq!(
        file_count(&dir2),
        0,
        "zero final or tmp files after mid-stage cancel"
    );

    let td3 = TempDirGuard::new("midcancel_err");
    let dir3 = td3.make()?.to_path_buf();
    let mut eng3 = Qwen3TtsEngine::new_with_fake(
        paths_dummy(),
        info(TtsModelType::CustomVoice),
        dir3.clone(),
        |_, cancel, _| {
            cancel.cancel();
            cancel.check()?;
            Ok((vec![0.2f32; 2400], 24000))
        },
    );
    let r3 = eng3.generate_qwen3(
        &cv_req(),
        &CancelToken::new(),
        &mut |_: ProgressSnapshot| {},
    );
    assert!(matches!(r3, Err(Error::Cancelled)));
    assert_eq!(file_count(&dir3), 0);
    Ok(())
}

#[test]
fn synth_validate_request_refuses_invalid_before_weights_load() -> Res<()> {
    let td = TempDirGuard::new("lazy_val");
    let dir = td.make()?.to_path_buf();
    let mut eng = Qwen3TtsEngine::new(
        paths_dummy(),
        info(TtsModelType::CustomVoice),
        dir.clone(),
        Some(candle_core::Device::Cpu),
    )?;
    let mut bad_spk = cv_req();
    bad_spk.speaker = Some("unknown_person_xyz".to_string());
    assert!(matches!(
        eng.validate_request(&bad_spk),
        Err(Error::Unsupported { .. })
    ));
    assert!(matches!(
        eng.generate_qwen3(&bad_spk, &CancelToken::new(), &mut |_: ProgressSnapshot| {}),
        Err(Error::Unsupported { .. })
    ));
    let mut icl = cv_req();
    icl.x_vector_only_mode = false;
    assert!(matches!(
        eng.validate_request(&icl),
        Err(Error::Unsupported { .. })
    ));
    assert!(matches!(
        eng.generate_qwen3(&icl, &CancelToken::new(), &mut |_: ProgressSnapshot| {}),
        Err(Error::Unsupported { .. })
    ));
    assert_eq!(file_count(&dir), 0);
    Ok(())
}

#[test]
fn synth_base_clone_commit_and_common_tts_backend_mapping() -> Res<()> {
    let td = TempDirGuard::new("base_fake");
    let dir = td.make()?.to_path_buf();
    let ref_path = dir.join("ref_input.wav");
    let ref_bytes = b"RIFF-test-reference-wav-bytes".to_vec();
    fs::write(&ref_path, &ref_bytes)?;

    let base = Qwen3TtsRequest {
        text: "hello clone".to_string(),
        language: "en".to_string(),
        speaker: None,
        voice_ref: Some(ref_path.clone()),
        reference_text: None,
        x_vector_only_mode: true,
        consent_confirmed: true,
        seed: SeedSpec::Fixed(99),
        ..Qwen3TtsRequest::default()
    };
    let mut eng = Qwen3TtsEngine::new_with_fake(
        paths_dummy(),
        info(TtsModelType::Base),
        dir.clone(),
        |_, _, _| Ok((vec![0.05f32; 4800], 24000)),
    );
    let art = eng.generate_qwen3(&base, &CancelToken::new(), &mut |_: ProgressSnapshot| {})?;
    assert!(
        art.sidecar_path.is_file(),
        "committed sidecar file must exist"
    );
    let sc: Qwen3TtsSidecar = serde_json::from_slice(&fs::read(&art.sidecar_path)?)?;
    assert_eq!(
        sc.voice_ref_sha256.as_deref(),
        Some(sha256_bytes_hex(&ref_bytes).as_str())
    );
    assert_eq!(sc.sha256_wav, art.sha256);
    assert!(sc.synthetic_media);
    assert_eq!(sc.seed, 99);
    assert_eq!(sc.mode, "x_vector_only_base_clone");
    assert!(sc.used_voice_ref && sc.x_vector_only);

    let seen = Arc::new(Mutex::new(None));
    let seen_c = Arc::clone(&seen);
    let td2 = TempDirGuard::new("cv_map");
    let dir2 = td2.make()?.to_path_buf();
    let mut eng_cv = Qwen3TtsEngine::new_with_fake(
        paths_dummy(),
        info(TtsModelType::CustomVoice),
        dir2,
        move |req: &Qwen3TtsRequest, _, _| {
            let mut g = seen_c
                .lock()
                .map_err(|_| Error::validation("fake seen lock poisoned"))?;
            *g = Some(req.clone());
            Ok((vec![0.1f32; 2400], 24000))
        },
    );
    let mut treq = TtsRequest::default_voice("Привет", "ru");
    treq.speech.voice = Some("Vivian (default)".to_string());
    treq.speech.style_instruct = Some("warm voice".to_string());
    treq.speech.seed = SeedSpec::Fixed(77);
    let a2 = <Qwen3TtsEngine as TtsBackend>::generate(
        &mut eng_cv,
        &treq,
        &CancelToken::new(),
        &mut |_: ProgressSnapshot| {},
    )?;
    let sc2: Qwen3TtsSidecar = serde_json::from_slice(&fs::read(&a2.sidecar_path)?)?;
    let captured = seen
        .lock()
        .map_err(|_| Error::validation("fake seen lock poisoned"))?
        .clone()
        .ok_or_else(|| Error::validation("fake backend captured request missing"))?;
    assert_eq!(captured.text, "Привет");
    assert_eq!(captured.language, "ru");
    assert_eq!(captured.instruct.as_deref(), Some("warm voice"));
    assert_eq!(sc2.seed, 77);
    assert_eq!(sc2.voice, "vivian");
    Ok(())
}
