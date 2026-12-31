//! Unit tests for banker's rounding, `smart_resize` and processor fixture invariants.

use serde::Deserialize;

use super::{py_round_ties_even, smart_resize, TE_IMAGE_FACTOR, TE_MAX_PIXELS, TE_MIN_PIXELS};
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct RoundingCase {
    input: f64,
    expected: f64,
}

#[derive(Debug, Deserialize)]
struct SmartResizeCase {
    height: u32,
    width: u32,
    expected_wh: Option<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct ActivationLiterals {
    erf_gelu_1_0: f64,
    tanh_gelu_1_0: f64,
    silu_1_0: f64,
}

#[derive(Debug, Deserialize)]
struct ProcCase {
    mode: String,
    images: Vec<serde::de::IgnoredAny>,
    image_grid_thw: Vec<Vec<u32>>,
    expected_vl_slots_per_image: Vec<u32>,
    formatted_text: String,
    expanded_text: String,
    input_ids: Vec<u32>,
    image_pad_count: u32,
}

#[derive(Debug, Deserialize)]
struct ProcessorFixtures {
    mrope_section: Vec<u32>,
    attention_scaling: f64,
    rotary_theta: f64,
    drop_idx: u32,
    round_ties_even_cases: Vec<RoundingCase>,
    smart_resize_cases: Vec<SmartResizeCase>,
    activation_literals: ActivationLiterals,
    cases: Vec<ProcCase>,
}

fn load_processor_fixtures() -> Result<ProcessorFixtures> {
    serde_json::from_str(include_str!("fixtures/processor_fixtures.json"))
        .map_err(|e| Error::validation(format!("processor_fixtures.json parse failed: {e}")))
}

#[test]
fn te_py_round_ties_even_matches_python_literals() -> Result<()> {
    let fx = load_processor_fixtures()?;
    assert!(fx.round_ties_even_cases.len() >= 8);
    for c in &fx.round_ties_even_cases {
        let got = py_round_ties_even(c.input);
        assert_eq!(
            got, c.expected,
            "round_ties_even({}) must be {} (Python round), got {}",
            c.input, c.expected, got
        );
    }
    Ok(())
}

#[test]
fn te_smart_resize_matches_hf_table_and_rejects_bad_aspect() -> Result<()> {
    let fx = load_processor_fixtures()?;
    assert!(fx.smart_resize_cases.len() >= 8);
    for c in &fx.smart_resize_cases {
        let got = smart_resize(
            c.height,
            c.width,
            TE_IMAGE_FACTOR,
            TE_MIN_PIXELS,
            TE_MAX_PIXELS,
        );
        match &c.expected_wh {
            Some(wh) => {
                assert_eq!(wh.len(), 2);
                let pair = got.map_err(|e| {
                    Error::conflict(format!(
                        "smart_resize({}, {}) unexpectedly failed: {e}",
                        c.width, c.height
                    ))
                })?;
                assert_eq!(
                    pair,
                    (wh[0], wh[1]),
                    "smart_resize({}, {}) width,height mismatch",
                    c.width,
                    c.height
                );
            }
            None => {
                assert!(
                    matches!(got, Err(Error::Validation { .. })),
                    "expected Error::Validation for bad aspect ({}, {}), got {:?}",
                    c.width,
                    c.height,
                    got
                );
            }
        }
    }
    assert!(matches!(
        smart_resize(0, 64, TE_IMAGE_FACTOR, TE_MIN_PIXELS, TE_MAX_PIXELS),
        Err(Error::Validation { .. })
    ));
    Ok(())
}

#[test]
fn te_processor_fixture_structural_and_activation_invariants() -> Result<()> {
    let fx = load_processor_fixtures()?;
    assert_eq!(fx.mrope_section, vec![24, 20, 20]);
    assert!((fx.attention_scaling - 1.0).abs() < 1e-12);
    assert!((fx.rotary_theta - 5_000_000.0).abs() < 1.0);
    assert_eq!(fx.drop_idx, 14);
    assert_eq!(fx.cases.len(), 8);
    let want_images = [0usize, 0, 0, 0, 1, 2, 3, 2];
    for (idx, c) in fx.cases.iter().enumerate() {
        assert_eq!(c.images.len(), want_images[idx], "case {idx} image count");
        if c.images.is_empty() {
            assert_eq!(c.mode, "t2i");
        } else {
            assert_eq!(c.mode, "ti2i");
        }
        assert_eq!(c.image_grid_thw.len(), c.images.len());
        for (g, &slots) in c.image_grid_thw.iter().zip(&c.expected_vl_slots_per_image) {
            assert_eq!(g.len(), 3);
            let prod = u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]);
            assert_eq!(
                prod / 4,
                u64::from(slots),
                "grid t*h*w/4 must equal VL slot count"
            );
        }
        let pad_id_count = u32::try_from(c.input_ids.iter().filter(|&&t| t == 151_655).count())
            .map_err(|_| Error::validation("pad id count overflow"))?;
        assert_eq!(pad_id_count, c.image_pad_count);
        let expected_slots: u64 = c
            .expected_vl_slots_per_image
            .iter()
            .map(|&s| u64::from(s))
            .sum();
        assert_eq!(expected_slots, u64::from(c.image_pad_count));
        let expanded_pads = u32::try_from(c.expanded_text.matches("<|image_pad|>").count())
            .map_err(|_| Error::validation("expanded pad count overflow"))?;
        assert_eq!(expanded_pads, c.image_pad_count);
        assert!(!c.expanded_text.contains("<|placeholder|>"));
        if idx == 5 {
            assert!(c
                .formatted_text
                .contains("<image1><|vision_start|><|image_pad|><|vision_end|> <image2>"));
            assert!(c.expanded_text.contains("<image2><|vision_start|>"));
        }
    }
    let a = fx.activation_literals;
    assert!(
        (a.erf_gelu_1_0 - a.tanh_gelu_1_0).abs() > 1e-4,
        "erf and tanh gelu reference literals must differ measurably"
    );
    assert!((a.erf_gelu_1_0 - 0.841_344_76).abs() < 1e-5);
    assert!((a.tanh_gelu_1_0 - 0.841_191_95).abs() < 1e-5);
    assert!((a.silu_1_0 - 0.731_058_6).abs() < 1e-6);
    Ok(())
}
