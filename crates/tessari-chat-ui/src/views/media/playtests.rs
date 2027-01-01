//! Window coverage for audio playback/loop and video scrub controls via fake port.

use gpui::TestAppContext;
use tessari_chat_engine::fit::FitLevel;

use super::effects::MediaEffect;
use super::model::ModalityTab;
use super::{testsupport as ts, windowhelp as wh};

#[gpui::test]
fn audio_viewer_controls_emit_player_effects_without_jobs(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("paudio");
    let mut item = wh::sample_item("aud1", &dir, ModalityTab::Audios, 50, 51);
    item.sample_rate = Some(24_000);
    item.channels = Some(1);
    item.duration_sec = 3.5;
    let mut m = ts::ready_image(FitLevel::Good);
    m.gallery_items = vec![item.clone()];
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![item]);
    wh::click(vtc, "media-open-aud1");

    assert!(vtc.debug_bounds("media-audio-play").is_some());
    assert!(vtc.debug_bounds("media-audio-loop").is_some());
    assert!(vtc.debug_bounds("media-audio-meta").is_some());

    rec.clear();
    wh::click(vtc, "media-audio-play");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.audio_playing_id.clone()),
        Some("aud1".to_string())
    );
    assert!(rec.effects().iter().any(
        |e| matches!(e, MediaEffect::ToggleAudioPlayback { item_id, .. } if item_id == "aud1")
    ));

    rec.clear();
    wh::click(vtc, "media-audio-loop");
    assert!(view.read_with(vtc, |v, _| v.media.model.audio_loop));
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::SetPlayerLoop(true))));
    assert!(!rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::SubmitJob { .. })));

    rec.clear();
    wh::click(vtc, "media-audio-play");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.audio_playing_id.clone()),
        None
    );
    assert!(rec
        .effects()
        .iter()
        .any(|e| matches!(e, MediaEffect::StopAudioPlayback)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn video_viewer_scrub_controls_emit_frame_effects(cx: &mut TestAppContext) {
    let (view, vtc, rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("pvideo");
    let mut item = wh::sample_item("vid1", &dir, ModalityTab::Videos, 60, 61);
    item.duration_sec = 2.0;
    let mut m = ts::ready_image(FitLevel::Good);
    m.gallery_items = vec![item.clone()];
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![item]);
    wh::click(vtc, "media-open-vid1");

    for sel in [
        "media-video-poster",
        "media-scrub-back",
        "media-scrub-fwd",
        "media-play-external",
        "media-video-time",
    ] {
        assert!(vtc.debug_bounds(sel).is_some(), "{sel} rendered");
    }

    rec.clear();
    wh::click(vtc, "media-scrub-fwd");
    assert_eq!(
        view.read_with(vtc, |v, _| v.media.model.video_scrub_ms),
        500
    );
    assert!(rec.effects().iter().any(
        |e| matches!(e, MediaEffect::ExtractVideoFrame { item_id, seconds_milli: 500, .. } if item_id == "vid1")
    ));

    rec.clear();
    wh::click(vtc, "media-scrub-back");
    assert_eq!(view.read_with(vtc, |v, _| v.media.model.video_scrub_ms), 0);
    assert!(rec.effects().iter().any(
        |e| matches!(e, MediaEffect::ExtractVideoFrame { item_id, seconds_milli: 0, .. } if item_id == "vid1")
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn download_zip_effect_recorded_and_helper_observes_state(cx: &mut TestAppContext) {
    use super::effects::SavePurpose;
    use super::messages::MediaMsg;

    let (view, vtc, rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("pzip");
    let item = wh::sample_item("z1", &dir, ModalityTab::Images, 90, 91);
    let mut m = ts::ready_image(FitLevel::Good);
    m.gallery_items = vec![item.clone()];
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![item]);
    assert!(vtc.debug_bounds("media-download-all-zip").is_some());
    assert!(!rec.has_download_or_export());

    rec.clear();
    view.update(vtc, |v, cx| {
        v.apply_media_async(
            MediaMsg::SavePathPicked {
                purpose: SavePurpose::ExportZip,
                path: dir.join("all.zip"),
            },
            cx,
        )
    });
    assert!(rec.has_download_or_export());
    assert!(rec.effects().iter().any(
        |e| matches!(e, MediaEffect::BuildZip { item_ids, .. } if item_ids == &vec!["z1".to_string()])
    ));

    let _ = std::fs::remove_dir_all(&dir);
}
