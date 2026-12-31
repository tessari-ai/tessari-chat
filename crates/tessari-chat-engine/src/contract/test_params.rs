use super::*;
use crate::job::{JobId, SeedSpec};

fn valid_image() -> ImageParams {
    ImageParams {
        prompt: "a lighthouse at dusk".into(),
        negative_prompt: None,
        width: 1024,
        height: 1280,
        steps: 8,
        cfg: 1.0,
        seed: SeedSpec::Fixed(42),
        variations: 1,
    }
}

#[test]
fn image_params_validate_ranges() {
    assert!(valid_image().validate().is_ok());
    let mut p = valid_image();
    p.prompt = "  ".into();
    assert!(p.validate().is_err());
    p = valid_image();
    p.width = 1023; // not multiple of 8
    assert!(p.validate().is_err());
    p = valid_image();
    p.height = 0;
    assert!(p.validate().is_err());
    p = valid_image();
    p.steps = 0;
    assert!(p.validate().is_err());
    p = valid_image();
    p.cfg = f64::NAN;
    assert!(p.validate().is_err());
    p = valid_image();
    p.variations = 0;
    assert!(p.validate().is_err());
    p.variations = 51;
    assert!(p.validate().is_err());
}

#[test]
fn video_speech_music_sfx_validation() {
    let v = VideoParams {
        prompt: "ocean waves".into(),
        negative_prompt: None,
        width: 512,
        height: 512,
        frames: 33,
        fps: 16,
        steps: 8,
        cfg: 1.0,
        seed: SeedSpec::Fixed(1),
    };
    assert!(v.validate().is_ok());
    assert!(VideoParams {
        fps: 0,
        ..v.clone()
    }
    .validate()
    .is_err());
    assert!(VideoParams {
        frames: 0,
        ..v.clone()
    }
    .validate()
    .is_err());
    assert!(VideoParams { width: 513, ..v }.validate().is_err());

    let s = SpeechParams {
        text: "Привет".into(),
        language: "ru".into(),
        voice: None,
        style_instruct: None,
        exaggeration: 0.5,
        cfg_weight: 0.5,
        temperature: 0.8,
        seed: SeedSpec::Fixed(42),
    };
    assert!(s.validate().is_ok());
    assert!(SpeechParams {
        text: String::new(),
        ..s.clone()
    }
    .validate()
    .is_err());
    assert!(SpeechParams {
        temperature: 0.0,
        ..s.clone()
    }
    .validate()
    .is_err());
    assert!(SpeechParams {
        cfg_weight: -0.1,
        ..s
    }
    .validate()
    .is_err());

    let m = MusicParams {
        tags: "synthpop".into(),
        lyrics: String::new(),
        language: "ru".into(),
        duration_sec: 15.0,
        bpm: Some(110),
        keyscale: None,
        timesignature: Some("4".into()),
        steps: 8,
        seed: SeedSpec::Fixed(1),
    };
    assert!(m.validate().is_ok());
    assert!(MusicParams {
        tags: " ".into(),
        ..m.clone()
    }
    .validate()
    .is_err());
    assert!(MusicParams {
        duration_sec: 0.0,
        ..m.clone()
    }
    .validate()
    .is_err());
    assert!(MusicParams {
        duration_sec: f64::NAN,
        ..m
    }
    .validate()
    .is_err());

    let fx = SfxParams {
        prompt: "chime".into(),
        negative_prompt: None,
        duration_sec: 5.0,
        steps: 20,
        seed: SeedSpec::Fixed(1),
    };
    assert!(fx.validate().is_ok());
    assert!(SfxParams {
        duration_sec: -2.0,
        ..fx
    }
    .validate()
    .is_err());
}

#[test]
fn payload_modality_and_job_request_cross_checks() {
    assert_eq!(JobPayload::Image(valid_image()).modality(), Modality::Image);
    assert_eq!(
        JobPayload::Sfx(SfxParams {
            prompt: "x".into(),
            negative_prompt: None,
            duration_sec: 5.0,
            steps: 8,
            seed: SeedSpec::Fixed(1)
        })
        .modality(),
        Modality::Audio
    );
    let fam = FamilyId::new("test-img").unwrap();
    let desc = ModelDescriptor::minimal_for_test(
        fam.clone(),
        Modality::Image,
        vec![TaskKind::TextToImage],
    );
    let req = JobRequest {
        job_id: JobId::new(),
        family_id: fam,
        task: TaskKind::TextToImage,
        files: vec![],
        payload: JobPayload::Image(valid_image()),
    };
    assert!(req.validate_against(&desc).is_ok());

    let mismatched_family = JobRequest {
        family_id: FamilyId::new("other-family").unwrap(),
        ..req.clone()
    };
    assert!(mismatched_family.validate_against(&desc).is_err());
    let mismatched_task = JobRequest {
        task: TaskKind::TextToMusic,
        payload: JobPayload::Music(MusicParams {
            tags: "pop".into(),
            lyrics: String::new(),
            language: "en".into(),
            duration_sec: 15.0,
            bpm: None,
            keyscale: None,
            timesignature: None,
            steps: 8,
            seed: SeedSpec::Fixed(1),
        }),
        ..req.clone()
    };
    assert!(mismatched_task.validate_against(&desc).is_err());
    let unsupported_task = JobRequest {
        task: TaskKind::ImageEdit,
        payload: JobPayload::Image(ImageParams { ..valid_image() }),
        ..req.clone()
    };
    assert!(
        unsupported_task.validate_against(&desc).is_err(),
        "task not in descriptor.tasks rejected"
    );
}
