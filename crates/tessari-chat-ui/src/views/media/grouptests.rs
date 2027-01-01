//! GPUI window tests for typed media section/role groups in the model picker (T-045).

use gpui::TestAppContext;
use tessari_chat_engine::contract::TaskKind;
use tessari_chat_engine::fit::FitLevel;
use tessari_chat_types::media_models::{MediaModelRole, MediaModelSection};

use super::model::{CatalogRow, ModalityTab, NewMediaItem, StudioMode};
use super::{newmedia, sections, testsupport as ts, windowhelp as wh};

fn row_with(family: &str, task: TaskKind) -> CatalogRow {
    ts::make_row(
        family,
        task.modality(),
        vec![task],
        false,
        FitLevel::Good,
        Vec::new(),
    )
}

#[gpui::test]
fn model_picker_renders_typed_section_and_role_groups_two_states_in_window(
    cx: &mut TestAppContext,
) {
    let (view, vtc, _rec) = wh::mount_rec(cx);

    let mut audio_model = ts::ready_model(row_with("chatterbox-ui", TaskKind::TextToSpeech));
    audio_model.modality = ModalityTab::Audios;
    audio_model.mode = StudioMode::TextToSpeech;
    audio_model.catalog = vec![
        row_with("chatterbox-ui", TaskKind::TextToSpeech),
        row_with("ace-step-ui", TaskKind::TextToMusic),
        row_with("stable-audio-sfx-ui", TaskKind::SoundEffect),
    ];
    wh::set_model(&view, vtc, audio_model);
    vtc.simulate_accessibility_activation();
    vtc.run_until_parked();
    wh::draw(vtc);
    wh::draw(vtc);
    assert!(vtc.update(|w, _| w.is_a11y_active()));

    assert!(
        vtc.debug_bounds("media-section-group-speech").is_some(),
        "Speech section group container must render on Audios + TextToSpeech"
    );
    assert!(
        vtc.debug_bounds("media-section-group-audio").is_some(),
        "Audio section group container must render alongside Speech"
    );
    let j = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    for needle in [
        "Speech",
        "Speech weights",
        "Music model",
        "Sound effects model",
    ] {
        assert!(j.contains(needle), "live a11y tree must expose {needle:?}");
    }

    let mut video_model = ts::ready_model(row_with("wan2-1-ui", TaskKind::TextToVideo));
    video_model.modality = ModalityTab::Videos;
    video_model.mode = StudioMode::CreateVideo;
    video_model.catalog = vec![row_with("wan2-1-ui", TaskKind::TextToVideo)];
    wh::set_model(&view, vtc, video_model);
    wh::draw(vtc);
    assert!(
        vtc.debug_bounds("media-section-group-video").is_some(),
        "Video section group must render on Videos tab"
    );
    assert!(vtc.debug_bounds("media-section-group-speech").is_none());
    assert!(vtc.debug_bounds("media-section-group-audio").is_none());

    let mut image_model = ts::ready_model(row_with("qwen-photo-ui", TaskKind::TextToImage));
    image_model.modality = ModalityTab::Images;
    image_model.mode = StudioMode::CreateImages;
    image_model.catalog = vec![
        row_with("qwen-photo-ui", TaskKind::TextToImage),
        row_with("wan2-1-ui", TaskKind::TextToVideo),
    ];
    wh::set_model(&view, vtc, image_model);
    wh::draw(vtc);
    assert!(
        vtc.debug_bounds("media-section-group-photo").is_some(),
        "Photo section group must render on Images tab"
    );
    assert!(
        vtc.debug_bounds("media-section-group-video").is_none(),
        "Video row must not leak into Images section groups (Video proven Some above)"
    );
}

fn expected_item_pair(item: NewMediaItem) -> (MediaModelSection, MediaModelRole) {
    match item {
        NewMediaItem::Photo => (MediaModelSection::Photo, MediaModelRole::DiffusionModel),
        NewMediaItem::Video => (MediaModelSection::Video, MediaModelRole::DiffusionModel),
        NewMediaItem::Voice => (MediaModelSection::Speech, MediaModelRole::SpeechWeights),
        NewMediaItem::Music => (MediaModelSection::Audio, MediaModelRole::MusicCheckpoint),
        NewMediaItem::SoundEffects => (MediaModelSection::Audio, MediaModelRole::SfxCheckpoint),
    }
}

#[gpui::test]
fn new_media_item_window_clicks_surface_expected_section_group_first(cx: &mut TestAppContext) {
    let (view, vtc, _rec) = wh::mount_rec(cx);
    let mut m = ts::ready_model(row_with("qwen-photo-ui", TaskKind::TextToImage));
    m.catalog = vec![
        row_with("qwen-photo-ui", TaskKind::TextToImage),
        row_with("wan2-1-ui", TaskKind::TextToVideo),
        row_with("chatterbox-ui", TaskKind::TextToSpeech),
        row_with("ace-step-ui", TaskKind::TextToMusic),
        row_with("stable-audio-sfx-ui", TaskKind::SoundEffect),
    ];
    wh::set_model(&view, vtc, m);

    for item in NewMediaItem::all() {
        let menu_open = view.update(vtc, |v, _| v.media.model.new_media_open());
        if !menu_open {
            wh::click(vtc, "new-media-trigger");
        }
        wh::click(vtc, newmedia::item_selector(item));

        let (tab, mode) = view.update(vtc, |v, _| (v.media.model.modality, v.media.model.mode));
        assert_eq!(tab, item.target_tab(), "tab after clicking {item:?}");
        assert_eq!(mode, item.target_mode(), "mode after clicking {item:?}");

        let (sec, role) = sections::placement_for_new_media_item(item);
        assert_eq!(
            (sec, role),
            expected_item_pair(item),
            "typed placement of {item:?}"
        );
        assert!(role.fits_section(sec));
        assert_eq!(sec, sections::section_for_mode(mode));

        let sel = sections::section_group_selector(sec);
        let Some(tb) = vtc.debug_bounds(sel) else {
            panic!("expected top section group selector {sel} rendered for {item:?}");
        };
        for other in sections::section_order(tab, mode) {
            if other == sec {
                continue;
            }
            if let Some(ob) = vtc.debug_bounds(sections::section_group_selector(other)) {
                assert!(
                    f32::from(tb.origin.y) <= f32::from(ob.origin.y),
                    "{sec:?} group must render at or above {other:?} group ({:?} vs {:?})",
                    f32::from(tb.origin.y),
                    f32::from(ob.origin.y)
                );
            }
        }
    }
}
