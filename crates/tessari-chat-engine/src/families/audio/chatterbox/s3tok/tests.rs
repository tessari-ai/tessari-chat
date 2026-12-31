//! Unit tests for S3 speech tokenizer mel, masks, LayerNorm, conv lengths and FSQ.

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::encoder::{conv_out_len, layer_norm_rows, mask_to_bias, non_pad_mask};
use super::mel::s3_log_mel_from_basis;
use super::quant::{fsq_indices_from_projected, round_ties_even, FSQ_TANH_SCALE};
use super::{expected_s3tok_full_keys, validate_s3tok_key_set};
use crate::error::ErrorCategory;
use crate::weights::StrictLoadTracker;

#[derive(Deserialize)]
struct S3Meta {
    unit_cases: UnitCases,
}

#[derive(Deserialize)]
struct UnitCases {
    layer_norm: LnCase,
    fsq: FsqCase,
    masks: MaskCase,
    conv_lengths: ConvCase,
}

#[derive(Deserialize)]
struct LnCase {
    x: Vec<Vec<f32>>,
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f64,
    expected: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct FsqCase {
    h: Vec<Vec<f32>>,
    expected_indices: Vec<i64>,
    round_probe_in: Vec<f32>,
    round_probe_expected: Vec<f32>,
}

#[derive(Deserialize)]
struct MaskCase {
    lengths: Vec<usize>,
    max_len: usize,
    non_pad_mask: Vec<Vec<usize>>,
    mask_bias: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct ConvCase {
    in_len: usize,
    l1: usize,
    l2: usize,
}

fn meta() -> S3Meta {
    serde_json::from_str(include_str!("../fixtures/s3tok_golden_fixture.json"))
        .expect("s3tok fixture metadata parses")
}

fn f32_vec_from_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        d += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    d / (na * nb).sqrt().max(1e-30)
}

#[test]
fn chatterbox_s3tok_conv_out_len_matches_reference_formulas() {
    let c = meta().unit_cases.conv_lengths;
    let l1 = conv_out_len(c.in_len, 3, 2, 1).expect("conv len 1 ok");
    let l2 = conv_out_len(l1, 3, 2, 1).expect("conv len 2 ok");
    assert_eq!(l1, c.l1, "conv1 length mismatch");
    assert_eq!(l2, c.l2, "conv2 length mismatch");
    assert!(
        conv_out_len(10, 3, 0, 1).is_err(),
        "zero stride must be refused"
    );
}

#[test]
fn chatterbox_s3tok_layer_norm_matches_reference_vector() {
    let c = meta().unit_cases.layer_norm;
    let dev = Device::Cpu;
    let xf = c.x.iter().flatten().copied().collect::<Vec<f32>>();
    let x = Tensor::from_vec(xf, (c.x.len(), c.x[0].len()), &dev).expect("x tensor");
    let w = Tensor::from_vec(c.weight.clone(), c.weight.len(), &dev).expect("w tensor");
    let b = Tensor::from_vec(c.bias.clone(), c.bias.len(), &dev).expect("b tensor");
    let r = layer_norm_rows(&x, &w, &b, c.eps);
    assert!(r.is_ok(), "layer_norm_rows failed: {r:?}");
    let got = r.expect("ln tensor").to_vec2::<f32>().expect("ln vec2");
    for i in 0..c.expected.len() {
        for j in 0..c.expected[0].len() {
            let d = (got[i][j] - c.expected[i][j]).abs();
            assert!(
                d < 1e-5,
                "ln[{i}][{j}] got {} exp {} d={d}",
                got[i][j],
                c.expected[i][j]
            );
        }
    }
}

#[test]
fn chatterbox_s3tok_masks_match_reference_values() {
    let c = meta().unit_cases.masks;
    let dev = Device::Cpu;
    let m = non_pad_mask(&c.lengths, c.max_len, &dev);
    assert!(m.is_ok(), "non_pad_mask failed: {m:?}");
    let mt = m.expect("mask tensor");
    let mg = mt.to_vec2::<f32>().expect("mask vec2");
    for i in 0..c.non_pad_mask.len() {
        for j in 0..c.non_pad_mask[0].len() {
            assert!((mg[i][j] - c.non_pad_mask[i][j] as f32).abs() < 1e-6);
        }
    }
    let b = mask_to_bias(&mt);
    assert!(b.is_ok(), "mask_to_bias failed: {b:?}");
    let bg = b.expect("bias tensor").to_vec2::<f32>().expect("bias vec2");
    for i in 0..c.mask_bias.len() {
        for j in 0..c.mask_bias[0].len() {
            assert!(
                (bg[i][j] - c.mask_bias[i][j]).abs() < 1.0,
                "mask bias mismatch"
            );
        }
    }
}

#[test]
fn chatterbox_s3tok_round_ties_even_matches_reference_probe() {
    let f = meta().unit_cases.fsq;
    assert_eq!(FSQ_TANH_SCALE.to_bits(), 0.999_f32.to_bits());
    for (x, exp) in f.round_probe_in.iter().zip(f.round_probe_expected.iter()) {
        let got = round_ties_even(*x);
        assert!(
            (got - exp).abs() < 1e-6,
            "round_ties_even({x}) = {got}, expected {exp}"
        );
    }
}

#[test]
fn chatterbox_s3tok_fsq_indices_match_reference_vectors() {
    let f = meta().unit_cases.fsq;
    let r = fsq_indices_from_projected(&f.h);
    assert!(r.is_ok(), "fsq_indices_from_projected failed: {r:?}");
    let got = r.unwrap_or_default();
    assert_eq!(got, f.expected_indices);
    assert!(got.iter().all(|&i| (0..6561).contains(&i)));
    let min_i = got.iter().min().copied().unwrap_or(0);
    let max_i = got.iter().max().copied().unwrap_or(0);
    assert!(
        max_i > min_i,
        "control arm: FSQ indices must vary across distinct inputs"
    );
}

#[test]
fn chatterbox_s3tok_log_mel_unit_fixture_matches_reference() {
    let wav = f32_vec_from_le(include_bytes!("../fixtures/s3tok_unit_wav.bin"));
    let expected = f32_vec_from_le(include_bytes!("../fixtures/s3tok_unit_logmel.bin"));
    let filters = f32_vec_from_le(include_bytes!("../fixtures/s3tok_mel_filters.bin"));
    let window = f32_vec_from_le(include_bytes!("../fixtures/s3tok_window.bin"));
    assert_eq!(filters.len(), 128 * 201);
    assert_eq!(window.len(), 400);

    let got = s3_log_mel_from_basis(&wav, &filters, &window);
    assert!(got.is_ok(), "s3_log_mel_from_basis failed: {got:?}");
    let rows = got.unwrap_or_default();
    assert_eq!(rows.len(), 128);
    assert!(rows.iter().all(|r| r.len() == 10));
    let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    let cos = cosine(&flat, &expected);
    let max_d = flat
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        cos > 0.999 && max_d < 2e-3,
        "s3 unit log-mel cos={cos} max_d={max_d}"
    );
}

#[test]
fn chatterbox_s3tok_key_set_validation_and_strict_104() {
    let keys = expected_s3tok_full_keys();
    assert_eq!(keys.len(), 104);
    assert!(validate_s3tok_key_set(&keys).is_ok());

    let mut missing = keys.clone();
    missing.remove("tokenizer.encoder.blocks.5.mlp.2.weight");
    let rm = validate_s3tok_key_set(&missing);
    assert!(rm.is_err(), "missing s3tok key must be refused");
    let em = rm.expect_err("missing s3tok key error");
    assert_eq!(em.category(), ErrorCategory::Validation);
    assert_eq!(em.code(), "weights_invalid");

    let mut extra = keys.clone();
    extra.insert("tokenizer.encoder.extra_unexpected.weight".to_string());
    assert!(
        validate_s3tok_key_set(&extra).is_err(),
        "extra s3tok key must be refused"
    );

    let mut tr = StrictLoadTracker::new(keys.clone(), keys.clone());
    for k in &keys {
        tr.record_loaded(k).expect("record s3tok key");
    }
    assert_eq!(tr.loaded_count(), 104);
    assert!(tr.finish(&[]).is_ok());
}
