//! Template and `<|image_pad|>` expansion tests against HF processor golden strings.

use serde::Deserialize;

use super::{build_t2i_text, build_ti2i_text, expand_image_placeholders};
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct CaseStr {
    formatted_text: String,
    expanded_text: String,
    image_grid_thw: Vec<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct ProcStrs {
    cases: Vec<CaseStr>,
}

fn grids_of(c: &CaseStr) -> Result<Vec<[u32; 3]>> {
    c.image_grid_thw
        .iter()
        .map(|g| {
            let arr: [u32; 3] = g
                .clone()
                .try_into()
                .map_err(|_| Error::validation("grid_thw entry must have 3 elements"))?;
            Ok(arr)
        })
        .collect()
}

#[test]
fn te_templates_match_all_8_hf_formatted_strings_exact() -> Result<()> {
    let fx: ProcStrs = serde_json::from_str(include_str!("fixtures/processor_fixtures.json"))
        .map_err(|e| Error::validation(format!("parse processor fixture: {e}")))?;
    assert_eq!(fx.cases.len(), 8);
    for (idx, c) in fx.cases.iter().enumerate() {
        if c.image_grid_thw.is_empty() {
            let raw_prompt = extract_prompt_from_fixture(&c.formatted_text);
            assert_eq!(
                build_t2i_text(&raw_prompt),
                c.formatted_text,
                "t2i case {idx}"
            );
        } else {
            let raw_prompt = extract_prompt_from_fixture(&c.formatted_text);
            assert_eq!(
                build_ti2i_text(&raw_prompt, c.image_grid_thw.len())?,
                c.formatted_text,
                "ti2i case {idx}"
            );
        }
    }
    Ok(())
}

fn extract_prompt_from_fixture(formatted: &str) -> String {
    // Recover user slot text deterministically from fixed template markers to feed template builders.
    let user_prefix = "<|im_start|>user\n";
    let u0 = formatted
        .find(user_prefix)
        .map(|p| p + user_prefix.len())
        .unwrap_or(0);
    let tail = &formatted[u0..];
    let end_marker = "<|im_end|>\n<|im_start|>assistant\n";
    let u1 = tail.find(end_marker).unwrap_or(tail.len());
    let body = &tail[..u1];
    if let Some(pos) = body.rfind("<|vision_end|>") {
        body[pos + "<|vision_end|>".len()..].to_string()
    } else {
        body.to_string()
    }
}

#[test]
fn te_expanded_strings_match_all_8_hf_expanded_exact() -> Result<()> {
    let fx: ProcStrs = serde_json::from_str(include_str!("fixtures/processor_fixtures.json"))
        .map_err(|e| Error::validation(format!("parse processor fixture: {e}")))?;
    for (idx, c) in fx.cases.iter().enumerate() {
        let grids = grids_of(c)?;
        let got = expand_image_placeholders(&c.formatted_text, &grids, 2)?;
        assert_eq!(got, c.expanded_text, "expanded string case {idx}");
    }
    Ok(())
}

#[test]
fn te_template_literals_multi_image_and_refusals() -> Result<()> {
    let exact_empty = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(build_t2i_text(""), exact_empty);

    let expected_3img = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|> <image2><|vision_start|><|image_pad|><|vision_end|> <image3><|vision_start|><|image_pad|><|vision_end|>hi<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(build_ti2i_text("hi", 3)?, expected_3img);
    assert!(build_ti2i_text("hi", 0).is_err());

    // Refusal: placeholder count vs grids count mismatch must return Error::Validation.
    let bad1 = expand_image_placeholders("a <|image_pad|> b", &[], 2);
    assert!(
        matches!(bad1, Err(Error::Validation { .. })),
        "expected Validation, got {bad1:?}"
    );
    let two_grids = [[1u32, 2, 2]];
    let bad2 = expand_image_placeholders("no placeholder here", &two_grids, 2);
    assert!(
        matches!(bad2, Err(Error::Validation { .. })),
        "expected Validation, got {bad2:?}"
    );
    Ok(())
}
