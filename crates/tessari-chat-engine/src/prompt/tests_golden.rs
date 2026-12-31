//! Golden parity tests comparing Rust output against reference AST execution fixtures.

use serde::Deserialize;

use super::*;

#[derive(Deserialize)]
struct PhotoCase {
    id: String,
    input: PhotoJobPlanInput,
    expected_jobs: Vec<String>,
    expected_negative: String,
}

#[test]
fn golden_photo_jobs_60_cases_match_python_ast_reference() {
    let cases: Vec<PhotoCase> =
        serde_json::from_str(include_str!("fixtures/photo_jobs.json")).unwrap();
    assert!(
        cases.len() >= 60,
        "expected >=60 photo cases, got {}",
        cases.len()
    );
    for c in &cases {
        let (jobs, neg) = build_photo_jobs(&c.input);
        assert_eq!(
            jobs, c.expected_jobs,
            "photo jobs mismatch for case {}",
            c.id
        );
        assert_eq!(
            neg, c.expected_negative,
            "negative mismatch for case {}",
            c.id
        );
    }
}

#[derive(Deserialize)]
struct GenPromptCase {
    id: String,
    mode: String,
    job_prompt: String,
    base_prompt: String,
    anchor: Option<String>,
    sel_name: Option<String>,
    expected_full_prompt: String,
    expected_ref: Option<String>,
}

#[test]
fn golden_generate_prompt_71_cases_match_python_ast_slice() {
    let cases: Vec<GenPromptCase> =
        serde_json::from_str(include_str!("fixtures/generate_prompt.json")).unwrap();
    assert!(
        cases.len() >= 70,
        "expected >=70 generate prompt cases, got {}",
        cases.len()
    );
    for c in &cases {
        let (full, used_ref) = generate_full_prompt(
            &c.job_prompt,
            &c.base_prompt,
            &c.mode,
            c.anchor.as_deref(),
            c.sel_name.as_deref(),
        );
        assert_eq!(
            full, c.expected_full_prompt,
            "full prompt mismatch for {}",
            c.id
        );
        assert_eq!(&used_ref, &c.expected_ref, "used ref mismatch for {}", c.id);
    }
}

#[derive(Deserialize)]
struct VideoCase {
    id: String,
    input: VideoPromptInput,
    expected_prompt: String,
    expected_removed: bool,
}

#[test]
fn golden_video_prompt_20_cases_match_python_ast_reference() {
    let cases: Vec<VideoCase> =
        serde_json::from_str(include_str!("fixtures/video_prompt.json")).unwrap();
    assert!(cases.len() >= 20);
    for c in &cases {
        let (prompt, removed) = build_video_prompt(&c.input);
        assert_eq!(
            prompt, c.expected_prompt,
            "video prompt mismatch for {}",
            c.id
        );
        assert_eq!(
            removed, c.expected_removed,
            "removed flag mismatch for {}",
            c.id
        );
    }
}

#[derive(Deserialize)]
struct SizeCase {
    size: String,
    orig_w: u32,
    orig_h: u32,
    expected: (u32, u32),
}

#[test]
fn golden_auto_latent_sizes_44_cases_match_python() {
    let cases: Vec<SizeCase> = serde_json::from_str(include_str!("fixtures/sizes.json")).unwrap();
    assert_eq!(cases.len(), 44);
    for c in &cases {
        assert_eq!(
            auto_latent_size(&c.size, c.orig_w, c.orig_h),
            c.expected,
            "auto size mismatch for size={} orig={}x{}",
            c.size,
            c.orig_w,
            c.orig_h
        );
    }
}

#[derive(Deserialize)]
struct RecomposeCase {
    job_prompt: String,
    base_prompt: String,
    expected: String,
}

#[test]
fn golden_recompose_7_cases_match_python() {
    let cases: Vec<RecomposeCase> =
        serde_json::from_str(include_str!("fixtures/recompose.json")).unwrap();
    assert_eq!(cases.len(), 7);
    for (i, c) in cases.iter().enumerate() {
        assert_eq!(
            recompose_job_prompt(&c.job_prompt, &c.base_prompt),
            c.expected,
            "recompose mismatch index {i}"
        );
    }
}

#[derive(Deserialize)]
struct CropCase {
    w: u32,
    h: u32,
    expected: (u32, u32, u32, u32),
}

#[test]
fn golden_portrait_crop_8_boxes_match_reference_ast() {
    let cases: Vec<CropCase> =
        serde_json::from_str(include_str!("fixtures/crop_boxes.json")).unwrap();
    assert_eq!(cases.len(), 8);
    for c in &cases {
        assert_eq!(
            portrait_crop_box(c.w, c.h),
            c.expected,
            "crop box mismatch for {}x{}",
            c.w,
            c.h
        );
    }
}

#[derive(Deserialize)]
struct NeutralizeCase {
    text: String,
    expected_text: String,
    expected_removed: bool,
}

#[test]
fn golden_neutralize_12_edge_texts_match_python_regex() {
    let cases: Vec<NeutralizeCase> =
        serde_json::from_str(include_str!("fixtures/neutralize.json")).unwrap();
    assert_eq!(cases.len(), 12);
    for c in &cases {
        let (out, removed) = neutralize_centered_prompt(&c.text);
        assert_eq!(
            out, c.expected_text,
            "neutralize text mismatch for {:?}",
            c.text
        );
        assert_eq!(
            removed, c.expected_removed,
            "neutralize flag mismatch for {:?}",
            c.text
        );
    }
}
