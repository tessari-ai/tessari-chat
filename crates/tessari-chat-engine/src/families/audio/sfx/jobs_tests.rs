//! Cluster SFX-G lazy ModelInstance guards and job-request mapper tests.

use std::path::PathBuf;
use std::time::Instant;

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::contract::{
    FamilyId, JobPayload, JobRequest, RuntimeCapabilities, SpeechParams, TaskKind,
};
use crate::error::Error;
use crate::families::audio::qwen3_tts::{qwen3_request_from_job, Qwen3Instance, TtsModelType};
use crate::job::{JobId, SeedSpec};
use crate::registry::ModelInstance;

use super::descriptor::SFX_FAMILY_ID;
use super::glue_tests::ok_val;
use super::instance::{sfx_request_from_job, SfxInstance};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn valid_sfx_params(dur: f64) -> crate::contract::SfxParams {
    crate::contract::SfxParams {
        prompt: "laser zap".to_string(),
        negative_prompt: Some("static".to_string()),
        duration_sec: dur,
        steps: 8,
        seed: SeedSpec::Fixed(7),
    }
}

fn valid_speech_params() -> SpeechParams {
    SpeechParams {
        text: "Привет мир".to_string(),
        language: "ru".to_string(),
        voice: Some("ryan".to_string()),
        style_instruct: Some("soft and slow".to_string()),
        exaggeration: 0.5,
        cfg_weight: 0.5,
        temperature: 0.8,
        seed: SeedSpec::Fixed(42),
    }
}

fn mk_job(family: &str, task: TaskKind, payload: JobPayload) -> Res<JobRequest> {
    Ok(JobRequest {
        job_id: JobId::new(),
        family_id: FamilyId::new(family)?,
        task,
        files: Vec::new(),
        payload,
    })
}

fn caps_for(tasks: Vec<TaskKind>) -> RuntimeCapabilities {
    RuntimeCapabilities {
        available_tasks: tasks,
        max_batch: 1,
        supports_cancel: true,
    }
}

#[test]
fn sfx_instance_rejects_wrong_requests_fast_without_loading() -> Res<()> {
    let fid = FamilyId::new(SFX_FAMILY_ID)?;
    let mut inst = SfxInstance::new_lazy(
        fid.clone(),
        caps_for(vec![TaskKind::SoundEffect]),
        vec![],
        Device::Cpu,
    );
    assert!(inst.engine_not_loaded());

    let wrong_fam = mk_job(
        "qwen3-tts-base",
        TaskKind::SoundEffect,
        JobPayload::Sfx(valid_sfx_params(5.0)),
    )?;
    let wrong_payload = mk_job(
        SFX_FAMILY_ID,
        TaskKind::SoundEffect,
        JobPayload::Speech(valid_speech_params()),
    )?;
    let wrong_task = mk_job(
        SFX_FAMILY_ID,
        TaskKind::TextToSpeech,
        JobPayload::Speech(valid_speech_params()),
    )?;

    assert!(matches!(
        inst.validate_runtime_request(&wrong_fam),
        Err(Error::Validation { .. })
    ));
    assert!(matches!(
        inst.validate_runtime_request(&wrong_payload),
        Err(Error::Validation { .. })
    ));
    assert!(matches!(
        inst.validate_runtime_request(&wrong_task),
        Err(Error::Unsupported { .. })
    ));

    let cancel = CancelToken::new();
    let mut prog = |_s: crate::progress::ProgressSnapshot| {};
    let t0 = Instant::now();
    let r1 = inst.run(&wrong_fam, &cancel, &mut prog);
    let r2 = inst.run(&wrong_payload, &cancel, &mut prog);
    let r3 = inst.run(&wrong_task, &cancel, &mut prog);
    let elapsed = t0.elapsed();

    assert!(
        matches!(r1, Err(Error::Validation { .. })),
        "wrong family run must fail Validation"
    );
    assert!(
        matches!(r2, Err(Error::Validation { .. })),
        "wrong payload run must fail Validation"
    );
    assert!(
        matches!(r3, Err(Error::Unsupported { .. })),
        "wrong task run must fail Unsupported"
    );
    assert!(
        elapsed.as_millis() < 50,
        "refusal must happen fast (<50ms), took {elapsed:?}"
    );
    assert_eq!(inst.resident_bytes(), 0);
    assert!(inst.engine_not_loaded());
    Ok(())
}

#[test]
fn qwen3_instance_rejects_wrong_requests_fast_without_loading() -> Res<()> {
    let fid = FamilyId::new("qwen3-tts-customvoice")?;
    let mut inst = Qwen3Instance::new_lazy(
        fid,
        caps_for(vec![TaskKind::TextToSpeech]),
        PathBuf::from("/nonexistent/qwen3.gguf"),
        TtsModelType::CustomVoice,
        Device::Cpu,
    );
    assert!(inst.engine_not_loaded());

    let wrong_fam = mk_job(
        SFX_FAMILY_ID,
        TaskKind::TextToSpeech,
        JobPayload::Speech(valid_speech_params()),
    )?;
    let wrong_payload = mk_job(
        "qwen3-tts-customvoice",
        TaskKind::TextToSpeech,
        JobPayload::Sfx(valid_sfx_params(5.0)),
    )?;
    let wrong_task = mk_job(
        "qwen3-tts-customvoice",
        TaskKind::SoundEffect,
        JobPayload::Sfx(valid_sfx_params(5.0)),
    )?;

    assert!(matches!(
        inst.validate_runtime_request(&wrong_fam),
        Err(Error::Validation { .. })
    ));
    assert!(matches!(
        inst.validate_runtime_request(&wrong_payload),
        Err(Error::Validation { .. })
    ));
    assert!(matches!(
        inst.validate_runtime_request(&wrong_task),
        Err(Error::Unsupported { .. })
    ));

    let cancel = CancelToken::new();
    let mut prog = |_s: crate::progress::ProgressSnapshot| {};
    let t0 = Instant::now();
    let r1 = inst.run(&wrong_fam, &cancel, &mut prog);
    let r2 = inst.run(&wrong_payload, &cancel, &mut prog);
    let r3 = inst.run(&wrong_task, &cancel, &mut prog);
    assert!(matches!(r1, Err(Error::Validation { .. })));
    assert!(matches!(r2, Err(Error::Validation { .. })));
    assert!(matches!(r3, Err(Error::Unsupported { .. })));
    assert!(t0.elapsed().as_millis() < 50);
    assert_eq!(inst.resident_bytes(), 0);
    assert!(inst.engine_not_loaded());
    Ok(())
}

#[test]
fn sfx_request_from_job_maps_duration_prompt_and_seed() -> Res<()> {
    for d in [5.0f64, 10.0] {
        let job = mk_job(
            SFX_FAMILY_ID,
            TaskKind::SoundEffect,
            JobPayload::Sfx(valid_sfx_params(d)),
        )?;
        let req = ok_val(sfx_request_from_job(&job))?;
        assert_eq!(req.duration_sec, d);
        assert_ne!(req.duration_sec, 120.0);
        assert_eq!(req.prompt, "laser zap");
        assert_eq!(req.negative_prompt.as_deref(), Some("static"));
        assert!(matches!(req.seed, SeedSpec::Fixed(7)));
    }
    let bad = mk_job(
        SFX_FAMILY_ID,
        TaskKind::SoundEffect,
        JobPayload::Speech(valid_speech_params()),
    )?;
    assert!(matches!(
        sfx_request_from_job(&bad),
        Err(Error::Validation { .. })
    ));
    Ok(())
}

#[test]
fn qwen3_request_from_job_maps_fields_and_refuses_clone() -> Res<()> {
    let job = mk_job(
        "qwen3-tts-customvoice",
        TaskKind::TextToSpeech,
        JobPayload::Speech(valid_speech_params()),
    )?;
    let req = ok_val(qwen3_request_from_job(&job))?;
    assert_eq!(req.text, "Привет мир");
    assert_eq!(req.language, "ru");
    assert_eq!(req.speaker.as_deref(), Some("ryan"));
    assert_eq!(req.instruct.as_deref(), Some("soft and slow"));
    assert!(matches!(req.seed, SeedSpec::Fixed(42)));
    assert_eq!(req.seed.resolve_batch_seed()?, 42);
    assert!(!req.consent_confirmed);
    assert!(req.voice_ref.is_none());

    let clone_job = mk_job(
        "qwen3-tts-base",
        TaskKind::VoiceClone,
        JobPayload::Speech(valid_speech_params()),
    )?;
    assert!(matches!(
        qwen3_request_from_job(&clone_job),
        Err(Error::Validation { .. })
    ));
    let wrong_payload = mk_job(
        "qwen3-tts-customvoice",
        TaskKind::TextToSpeech,
        JobPayload::Sfx(valid_sfx_params(5.0)),
    )?;
    assert!(matches!(
        qwen3_request_from_job(&wrong_payload),
        Err(Error::Validation { .. })
    ));
    Ok(())
}
