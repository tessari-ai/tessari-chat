//! Unit tests for latent length rounding, weight-norm, SnakeBeta, FSQ, silence and context packing.

use candle_core::{Device, Tensor};
use serde_json::Value;

use super::condition::{
    attention_mask_for_ids, left_pad_batch, pack_context_latents, silence_latent,
};
use super::config::latent_frames_for_seconds;
use super::math::{
    apply_rope_half, fsq_bound_scalar, fsq_implicit_code, linear, rms_norm, rope_cos_sin,
    snake_beta_tensor, snake_beta_value, swiglu,
};
use super::weights::merge_weight_norm;
use crate::error::ErrorCategory;

fn dev() -> Device {
    Device::Cpu
}

fn t(shape: (usize, usize), vals: &[f32]) -> Tensor {
    Tensor::from_vec(vals.to_vec(), shape, &dev()).unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn ace_step_latent_length_literal_and_half_even() {
    assert_eq!(latent_frames_for_seconds(1.0).unwrap(), 25);
    assert_eq!(latent_frames_for_seconds(10.0).unwrap(), 250);
    assert_eq!(latent_frames_for_seconds(10.04).unwrap(), 251);
    assert_eq!(latent_frames_for_seconds(0.5).unwrap(), 12);
    assert_eq!(latent_frames_for_seconds(1.5).unwrap(), 38);
    assert_eq!(latent_frames_for_seconds(2.5).unwrap(), 62);
    assert_eq!(latent_frames_for_seconds(3.5).unwrap(), 88);
    assert_eq!(latent_frames_for_seconds(4.5).unwrap(), 112);
    for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            latent_frames_for_seconds(bad).unwrap_err().category(),
            ErrorCategory::Validation
        );
    }
}

#[test]
fn ace_step_latent_length_fixture_20_cases_exact() {
    let f: Value =
        serde_json::from_str(include_str!("fixtures/ace_step_prompt_cases.json")).unwrap();
    let cases = f["latent_length_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 20);
    for c in cases {
        let sec = c["seconds"].as_f64().unwrap();
        let exp = c["expected_latent_frames"].as_u64().unwrap() as usize;
        assert_eq!(
            latent_frames_for_seconds(sec).unwrap(),
            exp,
            "seconds={sec}"
        );
    }
}

#[test]
fn ace_step_weight_norm_analytic_literal_values() {
    let g = t((2, 1), &[2.0, 3.0]).reshape((2, 1, 1)).unwrap();
    let v = t((2, 3), &[1.0, 2.0, 2.0, 0.0, 0.0, 5.0])
        .reshape((2, 3, 1))
        .unwrap();
    let w = merge_weight_norm(&g, &v).unwrap();
    let rows = w.reshape((2, 3)).unwrap().to_vec2::<f32>().unwrap();
    assert!(max_diff(&rows[0], &[2.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0]) < 1e-6);
    assert!(max_diff(&rows[1], &[0.0, 0.0, 3.0]) < 1e-6);
    let g2 = t((2, 1), &[4.0, 2.0]).reshape((2, 1, 1)).unwrap();
    let v2 = t((2, 2), &[3.0, 4.0, 3.0, 4.0]).reshape((2, 2, 1)).unwrap();
    let w2 = merge_weight_norm(&g2, &v2)
        .unwrap()
        .reshape((2, 2))
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert!(max_diff(&w2[0], &[2.4, 3.2]) < 1e-5);
    assert!(max_diff(&w2[1], &[1.2, 1.6]) < 1e-5);
}

#[test]
fn ace_step_weight_norm_shape_mismatch_refused() {
    let g_ok = t((2, 1), &[1.0, 1.0]).reshape((2, 1, 1)).unwrap();
    let v_ok = t((2, 1), &[3.0, 4.0]).reshape((2, 1, 1)).unwrap();
    merge_weight_norm(&g_ok, &v_ok).unwrap();
    let g_bad = t((3, 1), &[1.0, 1.0, 1.0]).reshape((3, 1, 1)).unwrap();
    assert_eq!(
        merge_weight_norm(&g_bad, &v_ok).unwrap_err().category(),
        ErrorCategory::Validation
    );
}

#[test]
fn ace_step_snake_beta_scalar_and_tensor_literals() {
    let got = snake_beta_value(0.5, 0.2, -0.3).unwrap();
    let a = 0.2f32.exp();
    let b = (-0.3f32).exp();
    let exp = 0.5 + (0.5 * a).sin().powi(2) / (b + 1e-9);
    assert!((got - exp).abs() < 1e-6);
    assert_eq!(snake_beta_value(0.0, 0.5, 0.5).unwrap(), 0.0);
    let x = Tensor::from_vec(vec![0.5f32, -0.25, 1.2, 0.7, -1.1, 0.3], (1, 2, 3), &dev()).unwrap();
    let al = Tensor::from_vec(vec![0.2f32, -0.1], 2, &dev()).unwrap();
    let be = Tensor::from_vec(vec![-0.3f32, 0.4], 2, &dev()).unwrap();
    let yt = snake_beta_tensor(&x, &al, &be)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    assert!((yt[0][0][0] - snake_beta_value(0.5, 0.2, -0.3).unwrap()).abs() < 1e-6);
    assert!((yt[0][1][1] - snake_beta_value(-1.1, -0.1, 0.4).unwrap()).abs() < 1e-6);
}

#[test]
fn ace_step_fsq_implicit_code_and_bound_literals() {
    let c0 = fsq_implicit_code(0).unwrap();
    assert_eq!(c0, vec![-1.0; 6]);
    let c_last = fsq_implicit_code(63_999).unwrap();
    let levels = [8u32, 8, 8, 5, 5, 5];
    let basis = [1u32, 8, 64, 512, 2560, 12800];
    for d in 0..6 {
        let q = ((63_999u32 / basis[d]) % levels[d]) as f32;
        let exp = q * (2.0 / (levels[d] as f32 - 1.0)) - 1.0;
        assert!((c_last[d] - exp).abs() < 1e-6);
    }
    assert!(fsq_implicit_code(64_000).is_err());
    let b0 = fsq_bound_scalar(0.0, 8.0).unwrap();
    assert!((b0 - (1.0 / 7.0)).abs() < 1e-6, "got {b0}");
    assert!(fsq_bound_scalar(0.5, 1.0).is_err());
}

#[test]
fn ace_step_math_rms_norm_and_linear_rank3() {
    let x = Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0, 2.0, 0.0, -2.0, 4.0],
        (1, 2, 4),
        &dev(),
    )
    .unwrap();
    let w = Tensor::from_vec(vec![1.0f32, 1.0, 0.5, 2.0], 4, &dev()).unwrap();
    let y = rms_norm(&x, &w, 1e-6).unwrap();
    assert_eq!(y.dims(), &[1, 2, 4]);
    let w2 = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0], (2, 3), &dev()).unwrap();
    let b2 = Tensor::from_vec(vec![0.5f32, -0.5], 2, &dev()).unwrap();
    let xin = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], (1, 2, 3), &dev()).unwrap();
    let out = linear(&xin, &w2, Some(&b2))
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    assert_eq!(out[0][0], vec![1.5, 5.5]);
    assert_eq!(out[0][1], vec![4.5, 14.5]);
    let g = Tensor::from_vec(vec![1.0f32], (1, 1), &dev()).unwrap();
    let s = swiglu(&g, &g).unwrap().to_vec2::<f32>().unwrap();
    assert!((s[0][0] - (1.0f32 / (1.0 + (-1.0f32).exp()))).abs() < 1e-6);
}

#[test]
fn ace_step_math_rope_cos_sin_and_apply_literal() {
    let (cos, sin) = rope_cos_sin(2, 4, 10_000.0, &dev()).unwrap();
    assert_eq!(cos.dims(), &[2, 4]);
    let c = cos.to_vec2::<f32>().unwrap();
    let s = sin.to_vec2::<f32>().unwrap();
    assert_eq!(c[0], vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(s[0], vec![0.0, 0.0, 0.0, 0.0]);
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &dev()).unwrap();
    let c_row = Tensor::from_vec(c[0].clone(), (1, 1, 4), &dev()).unwrap();
    let s_row = Tensor::from_vec(s[0].clone(), (1, 1, 4), &dev()).unwrap();
    let y = apply_rope_half(&x, &c_row, &s_row)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(y, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn ace_step_silence_latent_matches_ast_fixture() {
    let sil: Value = serde_json::from_str(include_str!("fixtures/silence_latent.json")).unwrap();
    let head: Vec<Vec<f32>> = serde_json::from_value(sil["head_4x64"].clone()).unwrap();
    let body: Vec<f32> = serde_json::from_value(sil["body_1x64"].clone()).unwrap();
    for len in [4usize, 10, 25] {
        let t_sil = silence_latent(len, &dev()).unwrap();
        assert_eq!(t_sil.dims(), &[1, 64, len]);
        let v = t_sil.to_vec3::<f32>().unwrap()[0].clone();
        for c in 0..64 {
            for t_idx in 0..len {
                let exp = if t_idx < 4 { head[t_idx][c] } else { body[c] };
                assert!((v[c][t_idx] - exp).abs() < 1e-6);
            }
        }
    }
    assert!(silence_latent(0, &dev()).is_err());
}

#[test]
fn ace_step_pack_context_latents_and_left_pad() {
    let hints = Tensor::full(2.0f32, (1, 3, 64), &dev()).unwrap();
    let x = Tensor::zeros((1, 3, 64), candle_core::DType::F32, &dev()).unwrap();
    let cl = pack_context_latents(&hints, &x).unwrap();
    assert_eq!(cl.dims(), &[1, 3, 128]);
    let v = cl.to_vec3::<f32>().unwrap();
    assert!(v[0][0][..64].iter().all(|&a| (a - 2.0).abs() < 1e-6));
    assert!(v[0][0][64..].iter().all(|&a| (a - 1.0).abs() < 1e-6));
    let padded = left_pad_batch(&[vec![10, 11], vec![5, 6, 7, 8]], 151_643).unwrap();
    assert_eq!(padded[0], vec![151_643, 151_643, 10, 11]);
    assert_eq!(padded[1], vec![5, 6, 7, 8]);
    assert!(left_pad_batch(&[], 151_643).is_err());
}

#[test]
fn ace_step_attention_mask_process_tokens_rule_literal() {
    assert_eq!(
        attention_mask_for_ids(&[151_643, 151_643, 10, 20, 151_643, 151_643], 151_643).unwrap(),
        vec![0, 0, 1, 1, 0, 0]
    );
    assert_eq!(
        attention_mask_for_ids(&[10, 20, 151_643, 151_643], 151_643).unwrap(),
        vec![1, 1, 0, 0]
    );
    assert_eq!(
        attention_mask_for_ids(&[10, 20], 151_643).unwrap(),
        vec![1, 1]
    );
    assert!(attention_mask_for_ids(&[], 151_643).is_err());
}

#[test]
fn ace_step_planner_prefill_mask_matches_golden_manifest() {
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(
            "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence/w006_golden_blobs/manifest.json",
        )
        .unwrap(),
    )
    .unwrap();
    let g2 = &manifest["g2_planner_step0"];
    let pos_p = &g2["prefill_ids_padded"][0];
    let neg_p = &g2["prefill_ids_padded"][1];
    let row_pos: Vec<u32> = pos_p
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let row_neg: Vec<u32> = neg_p
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(row_pos.len(), 102);
    let mp = attention_mask_for_ids(&row_pos, 151_643).unwrap();
    let mn = attention_mask_for_ids(&row_neg, 151_643).unwrap();
    let expected_p: Vec<u32> = g2["prefill_attention_mask"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let expected_n: Vec<u32> = g2["prefill_attention_mask"][1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(mp, expected_p);
    assert_eq!(mn, expected_n);
}
