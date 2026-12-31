//! Non-ignored unit tests for S3Gen CFM flow, key accounting, time embeddings and Euler CFG math.

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::super::camp::CampPlus;
use super::super::vocoder::{expected_mel2wav_keys, validate_mel2wav_key_set};
use super::blocks::sinusoidal_time_emb;
use super::encoder::FlowEncoder;
use super::estimator::ConditionalEstimator;
use super::keymap::{expected_flow_keys, validate_flow_key_set, verify_s3gen_key_coverage};
use super::solver::{cosine_t_span, euler_scalar_step};
use super::{all_s3gen_bucket_sets, FlowModel};

#[derive(Deserialize)]
struct KeyMapDoc {
    s3tok: Vec<String>,
    flow: Vec<String>,
    camp_params: Vec<String>,
    camp_nbt: Vec<String>,
    vocoder: Vec<String>,
}

fn key_map_doc() -> KeyMapDoc {
    serde_json::from_str(include_str!("../fixtures/chatterbox_key_map.json")).expect("key map json")
}

fn all_fixture_keys() -> BTreeSet<String> {
    let d = key_map_doc();
    d.s3tok
        .into_iter()
        .chain(d.flow)
        .chain(d.camp_params)
        .chain(d.camp_nbt)
        .chain(d.vocoder)
        .collect()
}

#[test]
fn chatterbox_s3gen_cosine_t_span_values() {
    let ts = cosine_t_span(10).expect("t_span ok");
    assert_eq!(ts.len(), 11);
    assert!(ts[0].abs() < 1e-7);
    assert!((ts[10] - 1.0).abs() < 1e-6);
    let expected_third = 1.0 - (std::f32::consts::PI * 0.3 / 2.0).cos();
    assert!((ts[3] - expected_third).abs() < 1e-6);
    assert!(cosine_t_span(0).is_err());
}

#[test]
fn chatterbox_s3gen_euler_cfg_step_formula() {
    // dt = r - t = 0.3, dx = 1.7*2 - 0.7*(-1) = 4.1 -> x_new = 1 + 0.3*4.1 = 2.23
    let y = euler_scalar_step(1.0, 2.0, -1.0, 0.2, 0.5, 0.7);
    assert!((y - 2.23).abs() < 1e-5, "expected 2.23, got {y}");
    let control = euler_scalar_step(1.0, 2.0, -1.0, 0.2, 0.5, 0.0);
    assert!(
        (control - 1.6).abs() < 1e-5,
        "cfg_rate=0 control expected 1.6"
    );
    let backward_dt = euler_scalar_step(1.0, 2.0, -1.0, 0.8, 0.4, 0.0);
    assert!((backward_dt - 0.2).abs() < 1e-5, "dt=-0.4 expected 0.2");
}

#[test]
fn chatterbox_s3gen_time_embedding_sinusoidal_values() {
    let t = [0.0f32, 0.5];
    let emb = sinusoidal_time_emb(&t, 8, 1000.0).expect("time emb ok");
    assert_eq!(emb.dims(), &[2, 8]);
    let rows = emb.to_vec2::<f32>().expect("vec2");
    for j in 0..4 {
        assert!(rows[0][j].abs() < 1e-6);
        assert!((rows[0][j + 4] - 1.0).abs() < 1e-6);
        let freq = (-(10000.0f32.ln()) * (j as f32) / 3.0).exp();
        let angle = 1000.0 * 0.5 * freq;
        assert!(
            (rows[1][j] - angle.sin()).abs() < 1e-5,
            "sin mismatch j={j}"
        );
        assert!(
            (rows[1][j + 4] - angle.cos()).abs() < 1e-5,
            "cos mismatch j={j}"
        );
    }
}

#[test]
fn chatterbox_s3gen_estimator_tiny_forward_shape_and_mask() {
    let dev = Device::Cpu;
    let est = ConditionalEstimator::synthetic_for_test(&dev).expect("tiny est");
    let x = Tensor::randn(0.0f32, 1.0, (1, 8, 16), &dev).expect("x");
    let mu = Tensor::randn(0.0f32, 1.0, (1, 8, 16), &dev).expect("mu");
    let cond = Tensor::randn(0.0f32, 1.0, (1, 8, 16), &dev).expect("cond");
    let spks = Tensor::randn(0.0f32, 1.0, (1, 8), &dev).expect("spks");
    let t = Tensor::from_vec(vec![0.25f32], 1, &dev).expect("t");
    let mut mask_vec = vec![1.0f32; 16];
    for v in mask_vec.iter_mut().skip(13) {
        *v = 0.0;
    }
    let mask = Tensor::from_vec(mask_vec, (1, 1, 16), &dev).expect("mask");
    let out = est
        .forward(&x, &mask, &mu, &t, &spks, &cond)
        .expect("est forward ok");
    assert_eq!(out.dims(), &[1, 8, 16]);
    let vals = out
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec1");
    assert!(vals.iter().all(|v| v.is_finite()));
    for c in 0..8 {
        for ti in 13..16 {
            assert!(
                vals[c * 16 + ti].abs() < 1e-6,
                "masked position must be zero"
            );
        }
    }
}

#[test]
fn chatterbox_s3gen_flow_encoder_upsamples_time_and_mask() {
    let dev = Device::Cpu;
    let enc = FlowEncoder::synthetic_for_test(&dev).expect("tiny enc");
    let x = Tensor::randn(0.0f32, 1.0, (1, 8, 32), &dev).expect("x");
    let (h, m) = enc.forward(&x, &[8i64]).expect("enc full ok");
    assert_eq!(h.dims(), &[1, 16, 32]);
    assert_eq!(m.dims(), &[1, 1, 16]);
    let mv = m
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec");
    assert!(mv.iter().all(|&v| (v - 1.0).abs() < 1e-6));

    let (h2, m2) = enc.forward(&x, &[6i64]).expect("enc partial ok");
    assert_eq!(h2.dims(), &[1, 16, 32]);
    let m2v = m2
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec");
    for (i, &v) in m2v.iter().enumerate() {
        let want = if i < 12 { 1.0 } else { 0.0 };
        assert!(
            (v - want).abs() < 1e-6,
            "mask[{i}] expected {want}, got {v}"
        );
    }
}

#[test]
fn chatterbox_s3gen_key_coverage_bijective_and_negative() {
    let all = all_fixture_keys();
    assert_eq!(all.len(), 2490);
    let s = verify_s3gen_key_coverage(&all).expect("full coverage ok");
    assert_eq!(s.total_keys, 2490);
    assert_eq!(s.s3tok_keys, 104);
    assert_eq!(s.flow_keys, 1121);
    assert_eq!(s.camp_loaded_keys, 815);
    assert_eq!(s.camp_allowlisted_buffer_keys, 122);
    assert_eq!(s.vocoder_keys, 328);
    assert_eq!(s.missing_count, 0);
    assert_eq!(s.unmapped_count, 0);

    let mut missing = all.clone();
    missing.remove("flow.input_embedding.weight");
    assert!(
        verify_s3gen_key_coverage(&missing).is_err(),
        "missing flow key must fail"
    );
    let mut extra = all;
    extra.insert("rogue.unmapped.tensor".to_string());
    assert!(
        verify_s3gen_key_coverage(&extra).is_err(),
        "rogue extra key must fail"
    );
}

#[test]
fn chatterbox_s3gen_expected_bucket_key_counts_and_disjoint() {
    let flow = expected_flow_keys();
    let voc = expected_mel2wav_keys();
    let (cp, cn) = CampPlus::expected_camp_key_sets();
    let tk = super::super::s3tok::expected_s3tok_full_keys();
    assert_eq!(flow.len(), 1121);
    assert_eq!(voc.len(), 328);
    assert_eq!(cp.len(), 815);
    assert_eq!(cn.len(), 122);
    assert_eq!(tk.len(), 104);
    assert!(flow.iter().all(|k| k.starts_with("flow.")));
    assert!(voc.iter().all(|k| k.starts_with("mel2wav.")));
    assert!(cn.iter().all(|k| k.ends_with(".num_batches_tracked")));

    let sets = [flow, voc, cp, cn, tk];
    let mut union = BTreeSet::new();
    for s in &sets {
        for k in s {
            assert!(union.insert(k.clone()), "duplicate key across buckets: {k}");
        }
    }
    assert_eq!(union.len(), 2490);
    assert_eq!(all_s3gen_bucket_sets().expect("bucket sets ok").len(), 5);
}

#[test]
fn chatterbox_s3gen_key_map_fixture_matches_source_inventory() {
    let d = key_map_doc();
    assert_eq!(d.s3tok.len(), 104);
    assert_eq!(d.flow.len(), 1121);
    assert_eq!(d.camp_params.len(), 815);
    assert_eq!(d.camp_nbt.len(), 122);
    assert_eq!(d.vocoder.len(), 328);
    let doc_flow: BTreeSet<String> = d.flow.into_iter().collect();
    assert_eq!(
        expected_flow_keys(),
        doc_flow,
        "expected_flow_keys must match map"
    );
    assert_eq!(
        expected_mel2wav_keys(),
        d.vocoder.into_iter().collect::<BTreeSet<String>>()
    );
}

#[test]
fn chatterbox_s3gen_strict_flow_and_vocoder_key_set_validation() {
    let flow = expected_flow_keys();
    assert!(validate_flow_key_set(&flow).is_ok());
    let mut miss = flow.clone();
    miss.remove("flow.spk_embed_affine_layer.weight");
    assert!(validate_flow_key_set(&miss).is_err());
    let mut extra = flow;
    extra.insert("flow.extra.weight".to_string());
    assert!(validate_flow_key_set(&extra).is_err());

    let voc = expected_mel2wav_keys();
    assert!(validate_mel2wav_key_set(&voc).is_ok());
    assert!(validate_mel2wav_key_set(&BTreeSet::new()).is_err());
}

#[test]
fn chatterbox_s3gen_camp_key_set_validation_and_disjoint_allowlist() {
    let (cp, cn) = CampPlus::expected_camp_key_sets();
    let mut all_camp: BTreeSet<String> = cp.union(&cn).cloned().collect();
    assert_eq!(all_camp.len(), 937);
    assert!(CampPlus::validate_camp_key_sets(&all_camp).is_ok());
    let first_nbt = cn.iter().next().expect("one nbt key").clone();
    all_camp.remove(&first_nbt);
    assert!(CampPlus::validate_camp_key_sets(&all_camp).is_err());
    assert!(cn.iter().all(|k| !cp.contains(k)));
}

#[test]
fn chatterbox_s3gen_all_bucket_map_parse_is_bijective() {
    let raw: BTreeMap<String, serde_json::Value> = serde_json::from_str("{}").expect("empty ok");
    assert!(raw.is_empty());
    let all = all_fixture_keys();
    assert_eq!(all.len(), 2490);
    assert!(verify_s3gen_key_coverage(&all).is_ok());
    let _ = FlowModel::default_flow_constants();
}

#[test]
fn chatterbox_s3gen_flow_defaults_constants() {
    let (n_t, cfg_milli, sr) = FlowModel::default_flow_constants();
    assert_eq!(n_t, 10, "default CFM steps == 10");
    assert_eq!(
        cfg_milli, 700,
        "cfg_rate 0.7 represented in permille == 700"
    );
    assert_eq!(sr, 24_000, "s3gen sample rate == 24000");
}
