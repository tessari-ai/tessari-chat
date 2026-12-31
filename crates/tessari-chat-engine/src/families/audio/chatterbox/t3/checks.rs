//! Non-ignored unit tests for CFG math and sampling warpers.

use serde::Deserialize;

use super::sampling::{
    apply_temperature, combine_cfg_logits, min_p_filter, repetition_penalty, softmax_probs,
    top_p_filter, SamplingParams,
};
use crate::error::ErrorCategory;

#[derive(Deserialize)]
struct SampFile {
    cases: Vec<SampCase>,
}

#[derive(Deserialize)]
struct SampCase {
    kind: String,
    input_logits: Vec<f32>,
    input_ids: Vec<i64>,
    penalty: Option<f32>,
    temperature: Option<f32>,
    min_p: Option<f32>,
    top_p: Option<f32>,
    expected_logits: Option<Vec<f32>>,
    expected_values: Option<Vec<f32>>,
    removed_mask: Option<Vec<bool>>,
    expected_kept_indices: Option<Vec<usize>>,
    expected_probs: Option<Vec<f32>>,
}

fn samp_cases() -> Vec<SampCase> {
    serde_json::from_str::<SampFile>(include_str!("../fixtures/t3_sampling_rules.json"))
        .expect("t3 sampling fixture json parses")
        .cases
}

#[test]
fn chatterbox_t3_cfg_combination_literal_vector() {
    let cond = [1.0f32, -2.0, 0.5, 10.0];
    let uncond = [-1.0f32, 2.0, 0.5, -2.0];
    let got = combine_cfg_logits(&cond, &uncond, 0.5).expect("cfg ok");
    assert_eq!(
        got,
        vec![2.0, -4.0, 0.5, 16.0],
        "cond + 0.5*(cond - uncond) literal"
    );

    let zero_w = combine_cfg_logits(&cond, &uncond, 0.0).expect("cfg 0 ok");
    assert_eq!(
        zero_w,
        cond.to_vec(),
        "cfg_weight=0 equals conditional branch"
    );

    let one_w = combine_cfg_logits(&cond, &uncond, 1.0).expect("cfg 1 ok");
    assert_eq!(
        one_w,
        vec![3.0, -6.0, 0.5, 22.0],
        "cfg_weight=1 yields cond + 1*(cond-uncond) = 2*cond-uncond"
    );
}

#[test]
fn chatterbox_t3_sampling_golden_rep_penalty_case0() {
    let cases = samp_cases();
    let c = cases
        .iter()
        .find(|c| c.kind == "rep_penalty")
        .expect("rep case");
    let got = repetition_penalty(&c.input_logits, &c.input_ids, c.penalty.expect("penalty"))
        .expect("rep ok");
    let exp_l = c.expected_logits.as_ref().expect("expected_logits");
    let exp_v = c.expected_values.as_ref().expect("expected_values");
    assert_eq!(got.len(), exp_l.len());
    let mut max_d_l = 0.0f32;
    let mut max_d_v = 0.0f32;
    for i in 0..got.len() {
        max_d_l = max_d_l.max((got[i] - exp_l[i]).abs());
        max_d_v = max_d_v.max((got[i] - exp_v[i]).abs());
    }
    assert!(
        max_d_l < 1e-5 && max_d_v < 1e-5,
        "rep penalty diffs dl={max_d_l} dv={max_d_v}"
    );
}

#[test]
fn chatterbox_t3_sampling_golden_top_p_case1_and_mask() {
    let cases = samp_cases();
    let c = cases
        .iter()
        .find(|c| c.kind == "top_p_only")
        .expect("top_p case");
    let got = top_p_filter(&c.input_logits, c.top_p.expect("top_p"), 1).expect("top_p ok");
    let removed = c.removed_mask.as_ref().expect("removed_mask");
    assert_eq!(got.len(), removed.len());
    for i in 0..got.len() {
        let is_removed = got[i].is_infinite() && got[i].is_sign_negative();
        assert_eq!(is_removed, removed[i], "removed mask mismatch at idx {i}");
    }
    let mut kept: Vec<usize> = (0..got.len())
        .filter(|&i| !(got[i].is_infinite() && got[i].is_sign_negative()))
        .collect();
    kept.sort_unstable();
    assert_eq!(
        &kept,
        c.expected_kept_indices.as_ref().expect("kept indices")
    );
}

#[test]
fn chatterbox_t3_sampling_golden_full_chain_case2() {
    let cases = samp_cases();
    let c = cases
        .iter()
        .find(|c| c.kind == "full_chain")
        .expect("full chain case");
    let p = c.penalty.expect("pen");
    let t = c.temperature.expect("temp");
    let mp = c.min_p.expect("min_p");
    let tp = c.top_p.expect("top_p");
    let l1 = repetition_penalty(&c.input_logits, &c.input_ids, p).expect("rep");
    let l2 = apply_temperature(&l1, t).expect("temp");
    let l3 = min_p_filter(&l2, mp, 1).expect("min_p");
    let l4 = top_p_filter(&l3, tp, 1).expect("top_p");
    let probs = softmax_probs(&l4).expect("softmax");
    let exp_p = c.expected_probs.as_ref().expect("expected_probs");
    let exp_rm = c.removed_mask.as_ref().expect("removed_mask");
    assert_eq!(probs.len(), exp_p.len());
    for i in 0..probs.len() {
        assert!(
            (probs[i] - exp_p[i]).abs() < 1e-6,
            "prob mismatch idx {i}: got {} exp {}",
            probs[i],
            exp_p[i]
        );
        if exp_rm[i] {
            assert_eq!(
                probs[i], 0.0,
                "removed position probability must be 0.0 at {i}"
            );
        }
    }
    assert!(
        probs.iter().any(|&v| v > 0.0),
        "chain leaves non-zero probabilities"
    );
}

#[test]
fn chatterbox_t3_sampling_defaults_and_invalid_params_refused() {
    let d = SamplingParams::defaults_multilingual();
    assert!((d.temperature - 0.8).abs() < 1e-7);
    assert!((d.repetition_penalty - 2.0).abs() < 1e-7);
    assert!((d.min_p - 0.05).abs() < 1e-7);
    assert!((d.top_p - 1.0).abs() < 1e-7);
    assert!(d.validate().is_ok());

    let bads = [
        SamplingParams {
            temperature: 0.0,
            ..d
        },
        SamplingParams {
            temperature: -0.5,
            ..d
        },
        SamplingParams {
            temperature: f32::NAN,
            ..d
        },
        SamplingParams {
            repetition_penalty: 0.0,
            ..d
        },
        SamplingParams { min_p: -0.1, ..d },
        SamplingParams { min_p: 1.5, ..d },
        SamplingParams { top_p: 0.0, ..d },
        SamplingParams { top_p: 1.5, ..d },
    ];
    for b in bads {
        let r = b.validate();
        assert!(r.is_err(), "invalid sampling params {b:?} accepted");
        assert_eq!(r.unwrap_err().category(), ErrorCategory::Validation);
    }
}
