//! Non-ignored unit tests for staged rename sidecar WAV output, non-finite guard, cancellation and plugin.

use std::cell::Cell;
use std::fs;

use candle_core::{Device, Tensor};

use super::harness::{count_ext_files, total_files, TempDirGuard};
use super::pipeline::{run_cancellable_stages, ChatterboxPaths, ChatterboxTtsEngine};
use super::request::TtsRequest;
use super::sidecar::{allocate_output_paths, write_audio_outputs, SidecarRecord};
use crate::cancel::CancelToken;
use crate::error::{Error, ErrorCategory};
use crate::job::SeedSpec;
use crate::progress::{ProgressSnapshot, Stage};

#[test]
fn chatterbox_tts_req_nonfinite_refusal_and_path_safety() {
    let td = TempDirGuard::new("paths");
    let out_dir = td.path().join("out");
    fs::create_dir_all(&out_dir).expect("mkdir out");
    let cancel = CancelToken::new();

    let (wav_p, json_p) = allocate_output_paths(&out_dir).expect("allocate paths ok");
    let stem = wav_p
        .file_stem()
        .expect("stem")
        .to_str()
        .expect("utf8 stem");
    assert!(uuid::Uuid::parse_str(stem).is_ok(), "stem is UUID: {stem}");
    assert!(!stem.contains('/') && !stem.contains(".."));
    assert_eq!(
        wav_p
            .parent()
            .expect("parent")
            .canonicalize()
            .expect("canon wav"),
        out_dir.canonicalize().expect("canon out")
    );
    assert_eq!(
        json_p
            .parent()
            .expect("parent")
            .canonicalize()
            .expect("canon json"),
        out_dir.canonicalize().expect("canon out")
    );

    let rec = SidecarRecord::from_request(
        &TtsRequest::default_voice("../../etc/passwd", "ru"),
        42,
        0.5,
        "placeholder",
        None,
    );
    let samples = vec![0.05f32; 12_000];
    let art =
        write_audio_outputs(&out_dir, &samples, 24_000, rec, &cancel).expect("finite write ok");
    assert!(art.path.exists() && art.sidecar_path.exists());

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = samples.clone();
        bad[10] = bad_val;
        let r2 = SidecarRecord::from_request(
            &TtsRequest::default_voice("test", "ru"),
            42,
            0.5,
            "x",
            None,
        );
        assert!(write_audio_outputs(&out_dir, &bad, 24_000, r2, &cancel).is_err());
    }
    assert_eq!(
        count_ext_files(&out_dir, "wav"),
        1,
        "no extra WAV written on non-finite refusal"
    );
    assert_eq!(
        count_ext_files(&out_dir, "json"),
        1,
        "no extra JSON written on non-finite refusal"
    );
}

#[test]
fn chatterbox_tts_req_sidecar_fields_and_wav_sha() {
    let td = TempDirGuard::new("sidecar");
    let out_dir = td.path().join("out");
    let req = TtsRequest::default_voice("Проверка сайдкара.", "ru").with_seed(SeedSpec::Fixed(77));
    let cancel = CancelToken::new();
    let rec = SidecarRecord::from_request(&req, 77, 0.5, "will_be_overwritten", None);
    let art = write_audio_outputs(&out_dir, &vec![0.03f32; 12_000], 24_000, rec, &cancel)
        .expect("write ok");

    assert_eq!(art.sample_rate, 24_000);
    assert_eq!(art.channels, 1);
    assert!((art.duration_sec - 0.5).abs() < 1e-9);
    let disk_sha = crate::media_io::sha256_file_hex(&art.path).expect("sha on disk");
    assert_eq!(art.sha256, disk_sha);

    let json_txt = fs::read_to_string(&art.sidecar_path).expect("read sidecar");
    let parsed: SidecarRecord = serde_json::from_str(&json_txt).expect("parse typed sidecar");
    assert_eq!(parsed.sample_rate, 24_000);
    assert_eq!(parsed.channels, 1);
    assert_eq!(parsed.text, "Проверка сайдкара.");
    assert_eq!(parsed.language, "ru");
    assert_eq!(parsed.seed, 77);
    assert_eq!(parsed.generator, "tessari-chat-engine");
    assert!(parsed.synthetic_media);
    assert!(!parsed.used_voice_ref);
    assert!(parsed.voice_ref_sha256.is_none());
    assert!(!parsed.consent_confirmed);
    assert_eq!(parsed.sha256_wav, disk_sha);
    assert!(
        !parsed.licence.is_empty()
            && !parsed.model.is_empty()
            && !parsed.model_attribution.is_empty()
    );
    assert!(parsed.duration_ms > 0);

    let names: Vec<String> = fs::read_dir(&out_dir)
        .expect("rd")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names.len(),
        2,
        "exactly 1 WAV + 1 sidecar JSON, got {names:?}"
    );
    assert!(names
        .iter()
        .all(|n| n.ends_with(".wav") || n.ends_with(".json")));
}

#[test]
fn chatterbox_tts_req_cancel_stages_and_engine_write_zero_files() {
    let cancel_ok = CancelToken::new();
    let tok_calls = Cell::new(0usize);
    let flow_calls = Cell::new(0usize);
    let wav_calls = Cell::new(0usize);
    let mut sink = |_s: ProgressSnapshot| {};
    let out_ctrl = run_cancellable_stages(
        &cancel_ok,
        &mut sink,
        |_c, _p| {
            tok_calls.set(tok_calls.get() + 1);
            Ok(vec![10i64, 20])
        },
        |_t, _c, _p| {
            flow_calls.set(flow_calls.get() + 1);
            Tensor::zeros((1, 80, 4), candle_core::DType::F32, &Device::Cpu).map_err(Error::from)
        },
        |_m, _c, _p| {
            wav_calls.set(wav_calls.get() + 1);
            Ok(vec![0.01f32; 240])
        },
    )
    .expect("non-cancelled stages succeed");
    assert_eq!(out_ctrl.len(), 240);
    assert_eq!(
        (tok_calls.get(), flow_calls.get(), wav_calls.get()),
        (1, 1, 1)
    );

    let cancel_tok = CancelToken::new();
    let flow_after_tok = Cell::new(0usize);
    let res_tok = run_cancellable_stages(
        &cancel_tok,
        &mut sink,
        |c, _p| {
            c.cancel();
            Ok(vec![1])
        },
        |_t, _c, _p| {
            flow_after_tok.set(flow_after_tok.get() + 1);
            Tensor::zeros((1, 80, 4), candle_core::DType::F32, &Device::Cpu).map_err(Error::from)
        },
        |_m, _c, _p| Ok(vec![0.01f32; 240]),
    );
    assert!(
        matches!(res_tok, Err(Error::Cancelled)),
        "token cancel -> Error::Cancelled"
    );
    assert_eq!(flow_after_tok.get(), 0);

    let cancel_flow = CancelToken::new();
    let wav_after_flow = Cell::new(0usize);
    let res_flow = {
        let mut progress_sink = |s: ProgressSnapshot| {
            if s.stage == Stage::Sampling && s.step == Some(3) {
                cancel_flow.cancel();
            }
        };
        run_cancellable_stages(
            &cancel_flow,
            &mut progress_sink,
            |_c, _p| Ok(vec![1, 2, 3]),
            |_t, _c, p| {
                for k in 1..=10u32 {
                    p.report(ProgressSnapshot::steps(
                        Stage::Sampling,
                        k,
                        10,
                        "flow step",
                    )?);
                    if cancel_flow.is_cancelled() {
                        return Err(Error::Cancelled);
                    }
                }
                Tensor::zeros((1, 80, 4), candle_core::DType::F32, &Device::Cpu)
                    .map_err(Error::from)
            },
            |_m, _c, _p| {
                wav_after_flow.set(wav_after_flow.get() + 1);
                Ok(vec![0.01f32; 240])
            },
        )
    };
    assert!(
        matches!(res_flow, Err(Error::Cancelled)),
        "flow cancel -> Error::Cancelled"
    );
    assert_eq!(wav_after_flow.get(), 0);

    let td = TempDirGuard::new("cancel_real");
    let mut eng = ChatterboxTtsEngine::load(
        &ChatterboxPaths::default_local().expect("paths"),
        Some(Device::Cpu),
    )
    .expect("lazy engine handle");
    eng.set_output_dir(td.path().join("out"));
    let pre_cancel = CancelToken::new();
    pre_cancel.cancel();
    let req = TtsRequest::default_voice("Привет", "ru");
    let err = eng
        .generate(&req, &pre_cancel, &mut sink)
        .expect_err("pre-cancelled engine generate returns Cancelled");
    assert!(matches!(err, Error::Cancelled));
    assert_eq!(err.code(), "cancelled");
    assert_eq!(err.category(), ErrorCategory::Conflict);
    assert_eq!(total_files(&td.path().join("out")), 0);
    assert_eq!(eng.resident_bytes(), 0);
}
