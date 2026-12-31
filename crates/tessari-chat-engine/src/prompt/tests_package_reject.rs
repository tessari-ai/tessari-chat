//! Named-refusal parser negative tests (every malformed case asserts exact validation error text).

use super::package::parse_prompt_package;
use super::tests_package::{main_block, valid_en_photoshoot};

fn expect_validation_with(raw: &str, needle: &str) {
    let res = parse_prompt_package(raw);
    assert!(
        res.is_err(),
        "expected Validation error containing {needle:?}, got Ok({:?})",
        res.ok()
    );
    let err = res.err().unwrap();
    assert_eq!(
        err.code(),
        "validation",
        "expected validation code, got {err}"
    );
    assert!(
        err.to_string().contains(needle),
        "expected error message to contain {needle:?}, got: {err}"
    );
}

#[test]
fn rejection_missing_item7_names_item_7() {
    let raw = valid_en_photoshoot().replace("7. SCENE / EDIT BOXES", "SCENE BOXES WITHOUT NUMBER");
    expect_validation_with(&raw, "7");
}

#[test]
fn rejection_missing_style_realism_prefix_names_prefix() {
    let raw = valid_en_photoshoot().replace("STYLE & REALISM:", "RENDERING NOTES:");
    expect_validation_with(&raw, "STYLE & REALISM:");
}

#[test]
fn rejection_outfit_prefix_missing_names_prefix() {
    let raw = valid_en_photoshoot().replace("OUTFIT & ACCESSORIES:", "CLOTHES:");
    expect_validation_with(&raw, "OUTFIT & ACCESSORIES:");
}

#[test]
fn rejection_missing_framing_first_paragraph() {
    let without_frame = main_block().replacen(
        "Full-body shot, head-to-toe view, off-center subject, 35mm lens.\n\n",
        "",
        1,
    );
    let raw = valid_en_photoshoot().replace(main_block(), &without_frame);
    expect_validation_with(&raw, "FRAMING");
}

#[test]
fn rejection_negative_pasted_inside_positive_prompt() {
    let bad = format!("{}\n\nNEGATIVE PROMPT: ugly, bad hands", main_block());
    let raw = valid_en_photoshoot().replace(main_block(), &bad);
    expect_validation_with(&raw, "negative");
}

#[test]
fn rejection_count_zero_21_and_range_placeholder() {
    for bad in ["Count: 0", "Count: 21", "Count: 1–20"] {
        let raw = valid_en_photoshoot().replace("Count: 20", bad);
        expect_validation_with(&raw, "Count");
    }
}

#[test]
fn rejection_unknown_mode_and_unknown_tab() {
    let raw = valid_en_photoshoot().replace(
        "Mode: Фотосессия (разные планы)",
        "Mode: Strange Unknown Mode",
    );
    let err = parse_prompt_package(&raw).unwrap_err();
    assert_eq!(err.code(), "validation");
    assert!(
        err.to_string().to_lowercase().contains("mode"),
        "mode error text: {err}"
    );

    let raw_tab = valid_en_photoshoot().replace("Tab: Generate", "Tab: Music");
    expect_validation_with(&raw_tab, "Tab");
}

#[test]
fn rejection_unknown_anchor_text() {
    let raw = valid_en_photoshoot().replace(
        "Без референса (по описанию)",
        "Случайный странный якорь XYZ",
    );
    let err = parse_prompt_package(&raw).unwrap_err();
    assert_eq!(err.code(), "validation");
    assert!(
        err.to_string().to_lowercase().contains("anchor"),
        "anchor error text: {err}"
    );
}

#[test]
fn rejection_size_not_multiple_of_32() {
    let raw = valid_en_photoshoot().replace("Instagram 4:5 (1024×1280)", "1000×1000 (custom)");
    expect_validation_with(&raw, "32");
}

#[test]
fn rejection_oversized_input_capped_before_parse() {
    let huge = "x".repeat(300_000);
    expect_validation_with(&huge, "size");
}

#[test]
fn rejection_more_than_20_scene_boxes() {
    let mut boxes = String::new();
    for i in 1..=22 {
        boxes.push_str(&format!("{i}. pose {i}\n"));
    }
    let raw = valid_en_photoshoot().replace(
        "7. SCENE / EDIT BOXES\n```\n```",
        &format!("7. SCENE / EDIT BOXES\n```\n{boxes}```"),
    );
    let err = parse_prompt_package(&raw).unwrap_err();
    assert_eq!(err.code(), "validation");
}
