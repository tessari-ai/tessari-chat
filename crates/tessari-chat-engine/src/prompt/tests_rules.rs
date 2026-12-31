//! Pinned unit tests for rules, limits, presets, slots and mode classifiers.

use super::*;
use crate::prompt::data;

#[test]
fn table_counts_are_exact_and_templates_pinned() {
    assert_eq!(data::COMPOSITION_RULES.len(), 10);
    assert_eq!(data::PHOTOSHOOT_SHOTS.len(), 20);
    assert_eq!(data::VIDEO_COMPOSITION_RULES.len(), 9);
    assert_eq!(data::VIDEO_COMPOSITION_LABELS.len(), 9);
    assert_eq!(data::MUSIC_KEYS.len(), 15);
    assert_eq!(data::SIZES.len(), 8);
    assert_eq!(data::VIDEO_SIZES.len(), 4);
    assert_eq!(data::VIDEO_DURATIONS.len(), 3);
    assert_eq!(data::VIDEO_EDIT_SIZES.len(), 6);

    assert!(data::SHOT_POSE_HEAD.starts_with("SHOT POSE AND ACTION (highest priority"));
    assert!(data::SHOT_POSE_HEAD.ends_with(": "));
    assert!(data::ANCHOR_IDENTITY_PREFIX.starts_with("Take ONLY the woman's identity"));
    assert!(data::ANCHOR_IDENTITY_PREFIX.ends_with("below.\n"));
    assert!(
        data::EDIT_STYLE_ANCHOR_PREFIX.starts_with("Keep the same edited style and color grading")
    );
    assert_eq!(data::OMNI_GGUF, "qwen-image-2.1-step90000-Q5_K_M.gguf");
    assert_eq!(data::LEGACY_GGUF, "qwen-image-2.1-UC-Q4_K_M.gguf");
    assert_eq!(
        data::TURBO_LORA,
        "chatrlabs-omni-turbo-8step-fp32.safetensors"
    );
}

#[test]
fn shot_and_composition_rotation_pins_and_wraps() {
    assert_eq!(
        shot_for_slot(0),
        "wide establishing shot, standing near the main window or key light source of the location, relaxed posture"
    );
    assert_eq!(shot_for_slot(19), data::PHOTOSHOOT_SHOTS[19]);
    assert_eq!(shot_for_slot(20), shot_for_slot(0));
    assert_eq!(shot_for_slot(41), shot_for_slot(1));

    assert!(composition_rule_for_slot(0).contains("far left vertical third"));
    assert_eq!(composition_rule_for_slot(9), data::COMPOSITION_RULES[9]);
    assert_eq!(composition_rule_for_slot(10), composition_rule_for_slot(0));
}

#[test]
fn centered_negative_suffix_exact_strings() {
    assert_eq!(
        centered_negative_suffix(false),
        "centered subject, symmetrical centered composition, subject looking out of frame"
    );
    assert_eq!(
        centered_negative_suffix(true),
        "centered subject, symmetrical centered composition"
    );
}

#[test]
fn anchor_mode_labels_chaining_and_limits() {
    assert_eq!(
        AnchorMode::from_label("Без референса (по описанию)"),
        Some(AnchorMode::None)
    );
    assert_eq!(
        AnchorMode::from_label("Без якоря от 1-го кадра"),
        Some(AnchorMode::None)
    );
    assert_eq!(
        AnchorMode::from_label("Полный кадр (как сейчас)"),
        Some(AnchorMode::FullFrame)
    );
    assert_eq!(
        AnchorMode::from_label("Портрет (лицо и плечи)"),
        Some(AnchorMode::PortraitHeadShoulders)
    );
    assert_eq!(AnchorMode::from_label("unknown anchor xyz"), None);
    assert!(!AnchorMode::None.is_enabled());
    assert!(AnchorMode::FullFrame.is_enabled());
    assert!(AnchorMode::PortraitHeadShoulders.is_enabled());

    assert!(
        !should_chain_anchor(0, true, false),
        "frame 0 never anchored"
    );
    assert!(should_chain_anchor(1, true, false));
    assert!(should_chain_anchor(5, true, false));
    assert!(!should_chain_anchor(1, false, false), "anchor disabled");
    assert!(
        !should_chain_anchor(1, true, true),
        "collage never chains anchor"
    );

    for (n, ok) in [(0_usize, false), (1, true), (3, true), (4, false)] {
        let r = validate_edit_image_count(n);
        assert_eq!(r.is_ok(), ok, "edit image count {n}");
        if !ok {
            assert_eq!(r.err().unwrap().code(), "validation");
        }
    }
    for (n, ok) in [(0_usize, false), (1, true), (50, true), (51, false)] {
        let r = validate_batch_image_count(n);
        assert_eq!(r.is_ok(), ok, "batch image count {n}");
        if !ok {
            let e = r.err().unwrap();
            assert_eq!(e.code(), "validation");
            assert!(e.to_string().contains("50"), "limit error names 50: {e}");
        }
    }
    assert!(validate_edit_image_count(4)
        .unwrap_err()
        .to_string()
        .contains('3'));
}

#[test]
fn photo_mode_prefix_classification_and_strict_parse() {
    assert_eq!(
        PhotoSeriesMode::from_mode_text("Коллаж 2×2 (один кадр)"),
        PhotoSeriesMode::Collage2x2
    );
    assert_eq!(
        PhotoSeriesMode::from_mode_text("Фотосессия кастом"),
        PhotoSeriesMode::Photoshoot
    );
    assert_eq!(
        PhotoSeriesMode::from_mode_text("Серия сцен"),
        PhotoSeriesMode::SceneSeries
    );
    assert_eq!(PhotoSeriesMode::SceneSeries.label(), "Серия сцен");
    assert_eq!(
        PhotoSeriesMode::Photoshoot.label(),
        "Фотосессия (разные планы)"
    );
    assert_eq!(
        PhotoSeriesMode::Collage2x2.label(),
        "Коллаж 2×2 (один кадр)"
    );

    assert!(PhotoSeriesMode::parse_strict("Серия сцен").is_ok());
    assert_eq!(
        PhotoSeriesMode::parse_strict("Photoshoot").unwrap(),
        PhotoSeriesMode::Photoshoot
    );
    assert!(PhotoSeriesMode::parse_strict("Bogus mode").is_err());
    assert!(PhotoSeriesMode::Collage2x2.is_collage());
    assert!(PhotoSeriesMode::Photoshoot.is_photoshoot());
    assert!(!PhotoSeriesMode::SceneSeries.is_collage());
}

#[test]
fn photo_slot_texts_padding_and_limits() {
    let scenes = vec!["a".to_string(), "b".to_string()];
    assert_eq!(
        photo_slot_texts("Коллаж 2×2", 99, &scenes),
        vec!["a", "b", "", ""]
    );
    assert_eq!(photo_slot_texts("Серия сцен", 0, &scenes), vec!["a"]);
    assert_eq!(
        photo_slot_texts("Серия сцен", 5, &scenes),
        vec!["a", "b", "", "", ""]
    );
    assert_eq!(photo_slot_texts("Серия сцен", 100, &scenes).len(), 20);
}

#[test]
fn presets_and_durations_lookup_exact_values() {
    assert_eq!(
        find_size_dims("Instagram 4:5 (1024×1280)"),
        Some((1024, 1280))
    );
    assert_eq!(find_size_dims("1344×768 (16:9)"), Some((1344, 768)));
    assert_eq!(find_size_dims("nope"), None);
    assert_eq!(find_video_size("512×512 (квадрат)"), Some((512, 512)));
    assert_eq!(find_video_size("bad"), None);
    assert_eq!(
        find_video_duration_frames("2 сек (33 кадра @16fps)"),
        Some(33)
    );
    assert_eq!(find_video_duration_frames("5 сек (81 кадр)"), Some(81));
    assert_eq!(find_video_duration_frames("3 сек (49 кадров)"), Some(49));
}

#[test]
fn edit_full_prompt_variants_and_recompose_edge() {
    assert_eq!(
        edit_full_prompt("pose", "BASE", "Фотосессия", false),
        "pose"
    );
    let with_anchor = edit_full_prompt("pose", "BASE", "Фотосессия", true);
    assert_eq!(
        with_anchor,
        format!("{}pose", data::EDIT_STYLE_ANCHOR_PREFIX)
    );
    assert!(with_anchor.starts_with("Keep the same edited style and color grading"));
    assert_eq!(
        edit_full_prompt("instruction", "BASE", "Edit", false),
        "BASE\ninstruction"
    );
}
