//! Tiny random-weight DiTLayer/EncoderLayer shape and sliding-window mask unit tests on CPU.

use candle_core::{DType, Device, Tensor};

use super::blocks::{
    sliding_window_bias, AceAttnWeights, DiTLayer, DiTLayerWeights, EncoderLayer,
    EncoderLayerWeights,
};
use super::math::{linear, swiglu};

fn dev() -> Device {
    Device::Cpu
}

fn t(shape: (usize, usize), vals: &[f32]) -> Tensor {
    Tensor::from_vec(vals.to_vec(), shape, &dev()).unwrap()
}

fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 29 + seed * 17) % 89) as f32) / 40.0 - 1.0)
        .collect()
}

fn attn_w(h: usize, q_dim: usize, kv_dim: usize, hd: usize, seed: usize) -> AceAttnWeights {
    AceAttnWeights {
        q_w: t((q_dim, h), &vals(q_dim * h, seed + 1)),
        k_w: t((kv_dim, h), &vals(kv_dim * h, seed + 2)),
        v_w: t((kv_dim, h), &vals(kv_dim * h, seed + 3)),
        o_w: t((h, q_dim), &vals(h * q_dim, seed + 4)),
        q_norm: Tensor::from_vec(vec![1.0f32; hd], hd, &dev()).unwrap(),
        k_norm: Tensor::from_vec(vec![1.0f32; hd], hd, &dev()).unwrap(),
    }
}

fn dit_w(h: usize, q_dim: usize, kv_dim: usize, inter: usize, hd: usize) -> DiTLayerWeights {
    DiTLayerWeights {
        scale_shift_table: Tensor::from_vec(vec![0.05f32; 6 * h], (1, 6, h), &dev()).unwrap(),
        self_norm: Tensor::from_vec(vec![1.0f32; h], h, &dev()).unwrap(),
        cross_norm: Tensor::from_vec(vec![1.0f32; h], h, &dev()).unwrap(),
        mlp_norm: Tensor::from_vec(vec![1.0f32; h], h, &dev()).unwrap(),
        self_attn: attn_w(h, q_dim, kv_dim, hd, 10),
        cross_attn: attn_w(h, q_dim, kv_dim, hd, 30),
        gate_w: t((inter, h), &vals(inter * h, 51)),
        up_w: t((inter, h), &vals(inter * h, 52)),
        down_w: t((h, inter), &vals(h * inter, 53)),
    }
}

#[test]
fn ace_step_sliding_window_bias_symmetric_non_causal_literal() {
    let b = sliding_window_bias(5, 5, 1).unwrap();
    assert_eq!(b.len(), 25);
    assert_eq!(b[0], 0.0);
    assert_eq!(b[1], 0.0);
    assert!(b[2] == f32::MIN && b[3] == f32::MIN && b[4] == f32::MIN);
    for q in 0..5 {
        assert_eq!(b[q * 5 + q], 0.0);
    }
}

#[test]
fn ace_step_sliding_window_bias_rectangular_window_zero() {
    let b = sliding_window_bias(2, 5, 0).unwrap();
    assert_eq!(b.len(), 10);
    assert_eq!(b[0], 0.0);
    assert!(b[1] == f32::MIN && b[5] == f32::MIN);
    assert_eq!(b[6], 0.0);
}

#[test]
fn ace_step_encoder_layer_tiny_random_forward_shape() {
    let h = 16;
    let w = EncoderLayerWeights {
        attn: attn_w(h, 16, 8, 4, 20),
        input_ln: Tensor::from_vec(vec![1.0f32; h], h, &dev()).unwrap(),
        post_ln: Tensor::from_vec(vec![1.0f32; h], h, &dev()).unwrap(),
        gate_w: t((32, h), &vals(32 * h, 61)),
        up_w: t((32, h), &vals(32 * h, 62)),
        down_w: t((h, 32), &vals(h * 32, 63)),
    };
    let layer = EncoderLayer::from_weights(w, 4, 2).unwrap();
    let x = Tensor::from_vec(vals(7 * h, 70), (1, 7, h), &dev()).unwrap();
    let out = layer.forward(&x).unwrap();
    assert_eq!(out.dims(), &[1, 7, 16]);
    let flat = out
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert!(flat.iter().all(|v| v.is_finite()));
    assert!(flat.iter().any(|v| v.abs() > 1e-5));
}

#[test]
fn ace_step_dit_layer_tiny_random_forward_shape_and_gates() {
    let w = dit_w(16, 16, 8, 32, 4);
    let layer = DiTLayer::from_weights(w, 4, 2, Some(2)).unwrap();
    let x = Tensor::from_vec(vals(6 * 16, 71), (1, 6, 16), &dev()).unwrap();
    let temb = Tensor::from_vec(vals(6 * 16, 72), (1, 6, 16), &dev()).unwrap();
    let enc = Tensor::from_vec(vals(12 * 16, 73), (1, 12, 16), &dev()).unwrap();
    let out = layer.forward(&x, &temb, &enc).unwrap();
    assert_eq!(out.dims(), &[1, 6, 16]);
    assert!(out.to_vec3::<f32>().unwrap()[0][0]
        .iter()
        .all(|v| v.is_finite()));
}

#[test]
fn ace_step_dit_layer_cross_attn_uses_encoder_length_not_query_length() {
    let w = dit_w(16, 16, 8, 32, 4);
    let layer = DiTLayer::from_weights(w, 4, 2, None).unwrap();
    let x = Tensor::from_vec(vals(5 * 16, 81), (1, 5, 16), &dev()).unwrap();
    let temb = Tensor::from_vec(vals(6 * 16, 82), (1, 6, 16), &dev()).unwrap();
    let enc = Tensor::from_vec(vals(17 * 16, 83), (1, 17, 16), &dev()).unwrap();
    let out = layer.forward(&x, &temb, &enc).unwrap();
    assert_eq!(out.dims(), &[1, 5, 16]);
}

#[test]
fn ace_step_linear_and_swiglu_tensor_rank2_helpers() {
    let x = t((1, 3), &[1.0, 2.0, 3.0]);
    let w = t((2, 3), &[1.0, 1.0, 1.0, 1.0, 0.0, -1.0]);
    let y = linear(&x, &w, None).unwrap().to_vec2::<f32>().unwrap();
    assert_eq!(y[0], vec![6.0, -2.0]);
    let s = swiglu(&x, &x).unwrap().to_vec2::<f32>().unwrap();
    assert!((s[0][0] - 0.7310586).abs() < 1e-4);
}

#[test]
fn ace_step_quantizer_codes_to_embeddings_shape_and_range() {
    use super::codes::AudioCodeQuantizer;
    use super::math::fsq_implicit_code;
    let mut cb = Vec::with_capacity(64_000 * 6);
    for idx in 0..64_000u32 {
        cb.extend_from_slice(&fsq_implicit_code(idx).unwrap());
    }
    let q = AudioCodeQuantizer {
        codebook_table: Tensor::from_vec(cb, (64_000, 6), &dev()).unwrap(),
        project_out_w: t((8, 6), &vals(48, 5)),
        project_out_b: Tensor::from_vec(vec![0.1f32; 8], 8, &dev()).unwrap(),
        extra_loaded_tensors: vec![Tensor::zeros(1, DType::F32, &dev()).unwrap()],
    };
    let codes = Tensor::from_vec(vec![0u32, 1, 63_999, 12_345], (2, 2), &dev()).unwrap();
    let out = q.codes_to_embeddings(&codes).unwrap();
    assert_eq!(out.dims(), &[2, 2, 8]);
    let row0 = Tensor::from_vec(fsq_implicit_code(0).unwrap(), (1, 6), &dev()).unwrap();
    let exp = linear(&row0, &q.project_out_w, Some(&q.project_out_b))
        .unwrap()
        .to_vec2::<f32>()
        .unwrap()[0]
        .clone();
    let got = out.to_vec3::<f32>().unwrap()[0][0].clone();
    assert!(got.iter().zip(&exp).all(|(a, b)| (a - b).abs() < 1e-5));
    for bad_v in [64_000u32, 64_001] {
        let bad = Tensor::from_vec(vec![bad_v], (1, 1), &dev()).unwrap();
        let err = q.codes_to_embeddings(&bad).unwrap_err();
        assert_eq!(err.category(), crate::error::ErrorCategory::Validation);
        assert!(err.to_string().contains("codebook bounds"), "{err}");
    }
    let bad_rank = Tensor::from_vec(vec![1u32], (1, 1, 1), &dev()).unwrap();
    assert!(q.codes_to_embeddings(&bad_rank).is_err());
}

#[test]
fn ace_step_detokenizer_tiny_forward_shape_and_pool_window_refusal() {
    use super::codes::AudioTokenDetokenizer;
    let d = 8usize;
    let mk = |pw: usize| AudioTokenDetokenizer {
        embed_w: t((d, d), &vals(d * d, 3)),
        embed_b: Tensor::from_vec(vec![0.0f32; d], d, &dev()).unwrap(),
        special_tokens: Tensor::from_vec(vals(pw * d, 7), (d, pw), &dev()).unwrap(),
        layers: vec![],
        norm_w: Tensor::from_vec(vec![1.0f32; d], d, &dev()).unwrap(),
        proj_out_w: t((4, d), &vals(4 * d, 9)),
        proj_out_b: Tensor::from_vec(vec![0.0f32; 4], 4, &dev()).unwrap(),
    };
    let lm = Tensor::from_vec(vals(2 * 3 * d, 11), (2, 3, d), &dev()).unwrap();
    let out = mk(5).forward(&lm).unwrap();
    assert_eq!(out.dims(), &[2, 15, 4]);
    assert!(out
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
    assert!(mk(4).forward(&lm).is_err());
    let rank2 = t((2, d), &vals(2 * d, 3));
    assert!(mk(5).forward(&rank2).is_err());
}
