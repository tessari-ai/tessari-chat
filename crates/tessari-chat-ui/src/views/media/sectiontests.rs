//! Pure unit tests for typed media section/role placement and grouping (T-045).

use std::collections::HashSet;

use tessari_chat_engine::catalog::ModelCatalogRegistry;
use tessari_chat_engine::contract::{ModelDescriptor, TaskKind as T};
use tessari_chat_engine::fit::FitLevel;
use tessari_chat_types::media_models::{MediaModelRole as R, MediaModelSection as S};

use super::model::{CatalogRow, ModalityTab as Tab, NewMediaItem, StudioMode as M};
use super::{sections, testsupport as ts};

fn row_with(family: &str, task: T) -> CatalogRow {
    ts::make_row(
        family,
        task.modality(),
        vec![task],
        false,
        FitLevel::Good,
        Vec::new(),
    )
}

fn row_from_desc(d: &ModelDescriptor, base: &CatalogRow) -> CatalogRow {
    CatalogRow {
        descriptor: d.clone(),
        ..base.clone()
    }
}

#[test]
fn task_and_mode_mappings_cover_all_11_tasks_and_modes_with_fits_section() {
    let expected = [
        (T::TextToImage, S::Photo, R::DiffusionModel),
        (T::ImageEdit, S::Photo, R::DiffusionModel),
        (T::ImageReference, S::Photo, R::DiffusionModel),
        (T::ImageTransform, S::Photo, R::DiffusionModel),
        (T::TextToVideo, S::Video, R::DiffusionModel),
        (T::VideoEdit, S::Video, R::DiffusionModel),
        (T::TextToSpeech, S::Speech, R::SpeechWeights),
        (T::VoiceClone, S::Speech, R::SpeechWeights),
        (T::VoiceDesign, S::Speech, R::SpeechWeights),
        (T::TextToMusic, S::Audio, R::MusicCheckpoint),
        (T::SoundEffect, S::Audio, R::SfxCheckpoint),
    ];
    assert_eq!(expected.len(), 11);
    for (task, sec, role) in expected {
        let got_s = sections::section_for_task(task);
        let got_r = sections::checkpoint_role_for_task(task);
        assert_eq!(got_s, sec, "task {task:?}");
        assert_eq!(got_r, role, "checkpoint role for {task:?}");
        assert!(role.fits_section(sec), "{role:?} must fit {sec:?}");
    }

    let cr = sections::CHECKPOINT_ROLES;
    assert_eq!(cr.len(), 4);
    assert_eq!(
        cr,
        [
            R::DiffusionModel,
            R::SpeechWeights,
            R::MusicCheckpoint,
            R::SfxCheckpoint
        ]
    );

    let modes: Vec<M> = Tab::all().into_iter().flat_map(M::all_for_tab).collect();
    assert_eq!(modes.len(), 11);
    for (i, m) in modes.iter().enumerate() {
        assert!(!modes[..i].contains(m), "duplicate studio mode {m:?}");
        let pair = sections::typed_placement_for_mode(*m);
        assert_eq!(
            pair,
            (
                sections::section_for_mode(*m),
                sections::checkpoint_role_for_mode(*m)
            )
        );
        assert_eq!(pair.0, sections::section_for_task(m.task_kind()));
        assert_eq!(pair.1, sections::checkpoint_role_for_task(m.task_kind()));
        assert!(pair.1.fits_section(pair.0));
    }
    for (mode, sec, role) in [
        (M::Photoshoot, S::Photo, R::DiffusionModel),
        (M::TextToSpeech, S::Speech, R::SpeechWeights),
        (M::Music, S::Audio, R::MusicCheckpoint),
        (M::SoundEffects, S::Audio, R::SfxCheckpoint),
    ] {
        assert_eq!(
            sections::typed_placement_for_mode(mode),
            (sec, role),
            "mode {mode:?}"
        );
    }
    assert!(!R::SpeechWeights.fits_section(S::Audio));
    assert!(!R::MusicCheckpoint.fits_section(S::Speech));
}

#[test]
fn new_media_items_map_to_expected_typed_sections_and_roles() {
    let cases = [
        (NewMediaItem::Photo, S::Photo, R::DiffusionModel),
        (NewMediaItem::Video, S::Video, R::DiffusionModel),
        (NewMediaItem::Voice, S::Speech, R::SpeechWeights),
        (NewMediaItem::Music, S::Audio, R::MusicCheckpoint),
        (NewMediaItem::SoundEffects, S::Audio, R::SfxCheckpoint),
    ];
    assert_eq!(cases.len(), NewMediaItem::all().len());
    for (item, sec, role) in cases {
        assert_eq!(
            sections::placement_for_new_media_item(item),
            (sec, role),
            "item {item:?}"
        );
        assert!(role.fits_section(sec));
        assert_eq!(item.target_mode().modality(), item.target_tab());
        assert_eq!(
            sections::typed_placement_for_mode(item.target_mode()),
            (sec, role)
        );
    }
}

#[test]
fn catalog_sections_partition_scrambled_rows_without_cross_section_leaks() {
    let rows = vec![
        row_with("ace-step-music", T::TextToMusic),
        row_with("wan-video", T::TextToVideo),
        row_with("chatterbox-tts", T::TextToSpeech),
        row_with("stable-audio-sfx", T::SoundEffect),
        row_with("qwen-photo", T::TextToImage),
    ];
    let speech_g = (S::Speech, vec![(R::SpeechWeights, vec![2])]);
    let audio_g = (
        S::Audio,
        vec![(R::MusicCheckpoint, vec![0]), (R::SfxCheckpoint, vec![3])],
    );

    let got_tts = sections::catalog_sections(&rows, Tab::Audios, M::TextToSpeech);
    assert_eq!(got_tts, vec![speech_g.clone(), audio_g.clone()]);
    let got_music = sections::catalog_sections(&rows, Tab::Audios, M::Music);
    assert_eq!(got_music, vec![audio_g, speech_g]);
    let got_img = sections::catalog_sections(&rows, Tab::Images, M::CreateImages);
    assert_eq!(
        got_img,
        vec![(S::Photo, vec![(R::DiffusionModel, vec![4])])]
    );
    let got_vid = sections::catalog_sections(&rows, Tab::Videos, M::CreateVideo);
    assert_eq!(
        got_vid,
        vec![(S::Video, vec![(R::DiffusionModel, vec![1])])]
    );

    for (tab, mode, want) in [
        (Tab::Audios, M::TextToSpeech, vec![S::Speech, S::Audio]),
        (Tab::Audios, M::Music, vec![S::Audio, S::Speech]),
        (Tab::Audios, M::SoundEffects, vec![S::Audio, S::Speech]),
        (Tab::Images, M::CreateImages, vec![S::Photo]),
        (Tab::Videos, M::CreateVideo, vec![S::Video]),
    ] {
        assert_eq!(
            sections::section_order(tab, mode),
            want,
            "section_order {tab:?} {mode:?}"
        );
    }
}

#[test]
fn builtin_catalog_descriptors_have_valid_placement_disjoint_groups_and_no_empty_tasks_loss() {
    let registry = ModelCatalogRegistry::builtin().expect("builtin catalog");
    let descs = registry.descriptors();
    assert!(!descs.is_empty(), "builtin catalog non-empty");
    let base_row = row_with("base-photo", T::TextToImage);
    let rows: Vec<CatalogRow> = descs.iter().map(|d| row_from_desc(d, &base_row)).collect();

    for r in &rows {
        let p = sections::descriptor_typed_placement(&r.descriptor);
        assert!(p.is_some(), "builtin descriptor placement Some");
        if let (Some((sec, role)), Some(first_task)) = (p, r.descriptor.tasks.first().copied()) {
            assert!(role.fits_section(sec));
            assert_eq!(sec, sections::section_for_task(first_task));
            assert_eq!(role, sections::checkpoint_role_for_task(first_task));
        }
    }

    let tab_modes = [
        (Tab::Images, M::CreateImages),
        (Tab::Videos, M::CreateVideo),
        (Tab::Audios, M::TextToSpeech),
        (Tab::Audios, M::Music),
    ];
    let mut seen_sections = HashSet::new();
    for (tab, mode) in tab_modes {
        let groups = sections::catalog_sections(&rows, tab, mode);
        let order = sections::section_order(tab, mode);
        assert!(groups.iter().all(|(s, _)| order.contains(s)));
        assert!(groups.iter().all(|(_, rg)| !rg.is_empty()));

        let mut raw_indices: Vec<usize> = Vec::new();
        let mut seen_secs_in_tab = HashSet::new();
        let mut seen_pairs_in_tab: HashSet<(S, R)> = HashSet::new();
        for (sec, rg) in &groups {
            assert!(
                seen_secs_in_tab.insert(*sec),
                "section {sec:?} group duplicated"
            );
            for (role, idxs) in rg {
                assert!(
                    seen_pairs_in_tab.insert((*sec, *role)),
                    "role {role:?} repeated in {sec:?}"
                );
                assert!(!idxs.is_empty(), "role group must not be empty");
                for &i in idxs {
                    raw_indices.push(i);
                    let row = rows.get(i);
                    assert!(row.is_some(), "group row index {i} in bounds");
                    if let Some(r) = row {
                        assert_eq!(
                            sections::descriptor_typed_placement(&r.descriptor),
                            Some((*sec, *role))
                        );
                    }
                }
            }
            seen_sections.insert(*sec);
        }
        let mut unique_set = HashSet::new();
        for &i in &raw_indices {
            assert!(unique_set.insert(i), "row index {i} placed more than once");
        }
        let mut got_sorted = raw_indices.clone();
        got_sorted.sort_unstable();
        let in_order = |r: &CatalogRow| {
            sections::descriptor_typed_placement(&r.descriptor)
                .map(|(s, _)| order.contains(&s))
                .unwrap_or(false)
        };
        let mut expected_indices: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| in_order(r))
            .map(|(i, _)| i)
            .collect();
        expected_indices.sort_unstable();
        assert_eq!(
            got_sorted, expected_indices,
            "exact partition coverage {tab:?}/{mode:?}"
        );
    }

    for sec in [S::Photo, S::Speech, S::Audio] {
        assert!(seen_sections.contains(&sec), "builtin section {sec:?} seen");
    }
    let audio_groups = sections::catalog_sections(&rows, Tab::Audios, M::TextToSpeech);
    assert!(audio_groups.iter().any(|(s, _)| *s == S::Speech));
    let has_sfx_group = audio_groups.iter().any(|(s, rg)| {
        *s == S::Audio
            && rg
                .iter()
                .any(|(r, idxs)| *r == R::SfxCheckpoint && !idxs.is_empty())
    });
    assert!(
        has_sfx_group,
        "builtin Audio section carries SfxCheckpoint group"
    );

    let Some(first_row) = rows.first() else {
        panic!("rows non-empty");
    };
    let mut empty_desc = first_row.descriptor.clone();
    empty_desc.tasks.clear();
    assert_eq!(sections::descriptor_typed_placement(&empty_desc), None);
    let mut empty_row = first_row.clone();
    empty_row.descriptor = empty_desc;
    assert!(sections::catalog_sections(&[empty_row], Tab::Images, M::CreateImages).is_empty());
}
