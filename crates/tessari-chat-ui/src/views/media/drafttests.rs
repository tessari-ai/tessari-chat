//! Media Studio pure unit tests (drafttests).

use std::path::PathBuf;

use tessari_chat_engine::contract::Modality;
use tessari_chat_engine::contract::TaskKind;
use tessari_chat_engine::fit::FitLevel;

use super::controls;
use super::draft as draft_mod;
use super::effects::MediaEffect;
use super::jobbuild;
use super::messages::MediaMsg;
use super::model::*;
use super::testsupport as ts;
use super::update::update;

#[test]
fn recipe_restore_uses_batch_seed_not_image_seed() {
    let mut item = super::manifest::GalleryItem::new_artifact(
        "it-1",
        PathBuf::from("/tmp/it-1.png"),
        ModalityTab::Images,
    );
    item.batch_seed = 4242;
    item.item_seed = 4245;
    item.prompt = "restored prompt".to_string();
    item.width = 1184;
    item.height = 864;
    let mut m = ts::ready_image(FitLevel::Good);
    m.gallery_items = vec![item];
    update(
        &mut m,
        MediaMsg::ReuseSettingsPressed {
            item_id: "it-1".to_string(),
        },
    );
    assert_eq!(
        m.draft().seed,
        SeedMode::Fixed(4242),
        "must restore batch_seed not derived item_seed"
    );
    assert_eq!(m.draft().prompt, "restored prompt");
    assert_eq!(m.draft().width, 1184);
}

#[test]
fn audio_loop_never_enters_job_payload() {
    let row = ts::make_row(
        "chatterbox",
        Modality::Audio,
        vec![TaskKind::TextToSpeech],
        false,
        FitLevel::Good,
        Vec::new(),
    );
    let mut m = ts::ready_model(row);
    m.audio_loop = false;
    let j1 = jobbuild::job_from_model(&m, "job-loop-1", 555).expect("job 1");
    m.audio_loop = true;
    let j2 = jobbuild::job_from_model(&m, "job-loop-1", 555).expect("job 2");
    assert_eq!(
        j1, j2,
        "player Loop toggle must not alter job payload at all"
    );
    let ser = serde_json::to_string(&j1).expect("serialize job");
    assert!(
        !ser.contains("\"loop\""),
        "job JSON must never contain loop field"
    );
}

#[test]
fn turbo_and_capability_filter_negative_and_seed_lock() {
    let mut m = ts::ready_image(FitLevel::Good);
    m.draft_mut().steps = 24;
    m.draft_mut().cfg = 3.5;
    update(&mut m, MediaMsg::TurboToggled(true));
    assert_eq!(m.draft().steps, 8);
    assert!((m.draft().cfg - 1.0).abs() < f64::EPSILON);
    m.draft_mut().negative_prompt = "blurry".into();
    let j = jobbuild::job_from_model(&m, "job-turbo", 99).expect("turbo job");
    match j.spec {
        tessari_chat_engine::session::MediaJobSpec::Photo(p) => {
            assert_eq!(p.steps, 8);
            assert!(
                p.negative_prompt.is_none(),
                "Turbo CFG 1 must not send negative prompt"
            );
        }
        _ => panic!("expected photo job"),
    }
    update(&mut m, MediaMsg::TurboToggled(false));
    assert_eq!(
        m.draft().steps,
        24,
        "disabling Turbo restores pre-turbo steps"
    );
    update(&mut m, MediaMsg::SeedLockToggled);
    assert!(
        matches!(m.draft().seed, SeedMode::Fixed(_)),
        "locking seed pins fixed seed"
    );
    update(&mut m, MediaMsg::SeedLockToggled);
    assert_eq!(
        m.draft().seed,
        SeedMode::Random,
        "unlocking returns to Random seed mode"
    );
}

#[test]
fn local_only_download_never_emits_download_effect() {
    let mut m = ts::ready_image(FitLevel::Good);
    let fid_local = m.catalog[0].descriptor.family_id.as_str().to_string();
    let fx = update(
        &mut m,
        MediaMsg::DownloadModelPressed {
            family_id: fid_local,
            quant_idx: 0,
        },
    );
    assert!(
        !fx.iter()
            .any(|e| matches!(e, MediaEffect::StartModelDownload(_))),
        "LocalOnly quant must never download"
    );
    assert!(
        m.inline_error.is_some(),
        "LocalOnly refusal must explain via text"
    );

    let mut remote_m = ts::ready_model(ts::make_row(
        "qwen-remote",
        Modality::Image,
        vec![TaskKind::TextToImage],
        true,
        FitLevel::Good,
        Vec::new(),
    ));
    let rfid_local = remote_m.catalog[0]
        .descriptor
        .family_id
        .as_str()
        .to_string();
    let rfx = update(
        &mut remote_m,
        MediaMsg::DownloadModelPressed {
            family_id: rfid_local,
            quant_idx: 0,
        },
    );
    assert!(
        rfx.iter()
            .any(|e| matches!(e, MediaEffect::StartModelDownload(_))),
        "RemoteDownload quant emits download effect"
    );
}

#[test]
fn local_only_quant_with_stale_download_url_still_never_downloads() {
    let mut m = ts::ready_image(FitLevel::Good);
    m.catalog[0].installed_locally = false;
    m.catalog[0].quants[0].download_url = Some("org/repo/weights-q5.gguf".to_string());
    assert!(!m.catalog[0].installed_locally);
    assert_eq!(
        m.catalog[0].quants[0].source_kind,
        tessari_chat_engine::catalog::QuantSourceKind::LocalOnly
    );
    assert!(m.catalog[0].quants[0].download_url.is_some());
    let fid_local = m.catalog[0].descriptor.family_id.as_str().to_string();
    let fx = update(
        &mut m,
        MediaMsg::DownloadModelPressed {
            family_id: fid_local,
            quant_idx: 0,
        },
    );
    assert!(
        !fx.iter()
            .any(|e| matches!(e, MediaEffect::StartModelDownload(_))),
        "LocalOnly quant must never download even if stale download_url present"
    );
    assert!(m.inline_error.is_some());
}

#[test]
fn field_not_listed_by_model_controls_not_sent() {
    let controls_no_neg = ts::simple_controls(&["steps", "speaker"]);
    let row = ts::make_row(
        "custom-no-neg",
        Modality::Audio,
        vec![TaskKind::TextToSpeech],
        false,
        FitLevel::Good,
        controls_no_neg,
    );
    assert!(!controls::supports_negative(&row.descriptor));
    let mut m = ts::ready_model(row);
    m.mode = StudioMode::SoundEffects;
    m.draft_mut().negative_prompt = "should-not-leak".into();
    let j = jobbuild::job_from_model(&m, "job-neg-filter", 12).expect("audio job");
    let ser = serde_json::to_string(&j).expect("serialize audio job");
    assert!(
        !ser.contains("should-not-leak"),
        "negative not supported by model controls must not be sent"
    );
    assert_eq!(
        draft_mod::disabled_reason(&ts::ready_image(FitLevel::Good)),
        None
    );
}
