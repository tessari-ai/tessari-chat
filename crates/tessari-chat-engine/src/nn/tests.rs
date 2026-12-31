//! Deterministic CPU unit tests for shared Qwen3 math, RoPE, GQA and KV cache.

use candle_core::{Device, Tensor};

use super::math;
use super::{qwen3_06b_config, qwen3_2b_config, Qwen3Config, Qwen3LayerWeights, Qwen3Weights};

pub(crate) fn dev() -> Device {
    Device::Cpu
}

pub(crate) fn t2(r: usize, c: usize, vals: &[f32]) -> Tensor {
    Tensor::from_vec(vals.to_vec(), (r, c), &dev()).unwrap()
}

pub(crate) fn t3(a: usize, b: usize, c: usize, vals: &[f32]) -> Tensor {
    Tensor::from_vec(vals.to_vec(), (a, b, c), &dev()).unwrap()
}

pub(crate) fn t4(a: usize, b: usize, c: usize, d: usize, vals: &[f32]) -> Tensor {
    Tensor::from_vec(vals.to_vec(), (a, b, c, d), &dev()).unwrap()
}

pub(crate) fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 13) % 101) as f32) / 50.0 - 1.0)
        .collect()
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs()))
}

pub(crate) fn tiny_cfg() -> Qwen3Config {
    Qwen3Config {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 48,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
    }
}

pub(crate) fn tiny_layer(seed: usize) -> Qwen3LayerWeights {
    Qwen3LayerWeights {
        input_ln: Tensor::from_vec(vec![1.0f32; 32], 32, &dev()).unwrap(),
        post_ln: Tensor::from_vec(vec![0.9f32; 32], 32, &dev()).unwrap(),
        q_proj: t2(32, 32, &vals(1024, seed + 1)),
        k_proj: t2(16, 32, &vals(512, seed + 2)),
        v_proj: t2(16, 32, &vals(512, seed + 3)),
        o_proj: t2(32, 32, &vals(1024, seed + 4)),
        q_norm: Tensor::from_vec(vec![1.05f32; 8], 8, &dev()).unwrap(),
        k_norm: Tensor::from_vec(vec![0.95f32; 8], 8, &dev()).unwrap(),
        gate_proj: t2(48, 32, &vals(1536, seed + 5)),
        up_proj: t2(48, 32, &vals(1536, seed + 6)),
        down_proj: t2(32, 48, &vals(1536, seed + 7)),
    }
}

pub(crate) fn tiny_weights() -> Qwen3Weights {
    Qwen3Weights {
        embed_tokens: t2(64, 32, &vals(64 * 32, 13)),
        norm: Tensor::from_vec(vec![1.0f32; 32], 32, &dev()).unwrap(),
        layers: vec![tiny_layer(0), tiny_layer(7)],
    }
}

pub(crate) fn layer_tensor_map(cfg: &Qwen3Config) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut out = vec![
        (
            "transformer.model.embed_tokens.weight".to_string(),
            vec![cfg.vocab_size, cfg.hidden_size],
            vals(cfg.vocab_size * cfg.hidden_size, 20),
        ),
        (
            "transformer.model.norm.weight".to_string(),
            vec![cfg.hidden_size],
            vec![1.0; cfg.hidden_size],
        ),
    ];
    for l in 0..cfg.num_layers {
        let p = format!("transformer.model.layers.{l}");
        let s = l + 30;
        out.push((
            format!("{p}.input_layernorm.weight"),
            vec![cfg.hidden_size],
            vec![1.0; cfg.hidden_size],
        ));
        out.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![cfg.hidden_size],
            vec![1.0; cfg.hidden_size],
        ));
        out.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![32, 32],
            vals(1024, s),
        ));
        out.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![16, 32],
            vals(512, s + 1),
        ));
        out.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![16, 32],
            vals(512, s + 2),
        ));
        out.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![32, 32],
            vals(1024, s + 3),
        ));
        out.push((
            format!("{p}.self_attn.q_norm.weight"),
            vec![8],
            vec![1.0; 8],
        ));
        out.push((
            format!("{p}.self_attn.k_norm.weight"),
            vec![8],
            vec![1.0; 8],
        ));
        out.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![48, 32],
            vals(1536, s + 4),
        ));
        out.push((
            format!("{p}.mlp.up_proj.weight"),
            vec![48, 32],
            vals(1536, s + 5),
        ));
        out.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![32, 48],
            vals(1536, s + 6),
        ));
    }
    out
}

#[test]
fn qwen3_config_constants_match_reference_and_validate() {
    let c06 = qwen3_06b_config();
    let c2 = qwen3_2b_config();
    c06.validate().unwrap();
    c2.validate().unwrap();
    assert_eq!(
        (c06.hidden_size, c06.intermediate_size, c06.num_layers),
        (1024, 3072, 28)
    );
    assert_eq!(
        (
            c06.num_heads,
            c06.num_kv_heads,
            c06.head_dim,
            c06.vocab_size
        ),
        (16, 8, 128, 151_669)
    );
    assert_eq!(
        (c2.hidden_size, c2.intermediate_size, c2.vocab_size),
        (2048, 6144, 217_204)
    );
    assert_eq!((c2.num_heads, c2.num_kv_heads, c2.head_dim), (16, 8, 128));
}

#[test]
fn qwen3_config_invalid_heads_refused() {
    qwen3_06b_config().validate().unwrap();
    let mut bad = tiny_cfg();
    bad.num_kv_heads = 3;
    assert_eq!(bad.validate().unwrap_err().code(), "validation");
    bad = tiny_cfg();
    bad.head_dim = 7;
    assert_eq!(bad.validate().unwrap_err().code(), "validation");
}

#[test]
fn qwen3_rms_norm_plain_weight_literal() {
    let x = t2(1, 4, &[1.0, 2.0, 3.0, 4.0]);
    let w = Tensor::from_vec(vec![2.0f32, 1.0, 1.0, 0.5], 4, &dev()).unwrap();
    let got = math::rms_norm(&x, &w, 1e-6)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let mean_sq: f32 = (1.0f32 + 4.0 + 9.0 + 16.0) / 4.0;
    let inv = 1.0 / (mean_sq + 1e-6).sqrt();
    let expected = vec![
        1.0 * inv * 2.0,
        2.0 * inv * 1.0,
        3.0 * inv * 1.0,
        4.0 * inv * 0.5,
    ];
    assert!(max_abs_diff(&got[0], &expected) < 1e-6);
}

#[test]
fn qwen3_linear_and_swiglu_literal() {
    let x = t2(1, 2, &[1.0, 2.0]);
    let w = t2(2, 2, &[3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::from_vec(vec![1.0f32, -1.0], 2, &dev()).unwrap();
    let y = math::linear(&x, &w, Some(&b))
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert_eq!(y[0], vec![3.0 + 8.0 + 1.0, 5.0 + 12.0 - 1.0]);
    let gate = t2(1, 2, &[1.0, -2.0]);
    let up = t2(1, 2, &[2.0, 3.0]);
    let s = math::swiglu(&gate, &up).unwrap().to_vec2::<f32>().unwrap();
    let e1 = (1.0 / (1.0 + (-1.0f32).exp())) * 2.0;
    let e2 = (-2.0 / (1.0 + 2.0f32.exp())) * 3.0;
    assert!(max_abs_diff(&s[0], &[e1, e2]) < 1e-6);
}

#[test]
fn qwen3_half_split_rope_literal() {
    let (cos, sin) = math::rotary_cos_sin(0, 2, 4, 10_000.0, &dev()).unwrap();
    assert_eq!(cos.dims(), &[2, 4]);
    let c1 = cos.to_vec2::<f32>().unwrap();
    let s1 = sin.to_vec2::<f32>().unwrap();
    assert!((c1[1][1] - 0.01f32.cos()).abs() < 1e-5);
    let x = t4(1, 1, 1, 4, &[1.0, 2.0, 3.0, 4.0]);
    let c_row = t2(1, 4, &c1[1]).reshape((1, 1, 4)).unwrap();
    let s_row = t2(1, 4, &s1[1]).reshape((1, 1, 4)).unwrap();
    let out = math::apply_rope_half(&x, &c_row, &s_row)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let (c0, c1v, s0, s1v) = (c1[1][0], c1[1][1], s1[1][0], s1[1][1]);
    let exp = [
        1.0 * c0 - 3.0 * s0,
        2.0 * c1v - 4.0 * s1v,
        3.0 * c0 + 1.0 * s0,
        4.0 * c1v + 2.0 * s1v,
    ];
    assert!(max_abs_diff(&out, &exp) < 1e-5);
}

#[test]
fn qwen3_gqa_repeat_kv_heads_and_sdpa_shapes() {
    let kv = t3(1, 2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .reshape((1, 2, 3, 1))
        .unwrap();
    let rep = math::repeat_kv_heads(&kv, 4).unwrap();
    assert_eq!(rep.dims(), &[1, 4, 3, 1]);
    let q = t4(1, 4, 1, 1, &[1.0, 0.0, 0.0, 1.0]);
    let mask = Tensor::from_vec(
        vec![0.0f32, f32::MIN / 4.0, 0.0, f32::MIN / 4.0],
        (1, 1, 1, 4),
        &dev(),
    )
    .unwrap();
    let o = math::sdpa(&q, &rep, &rep, Some(&mask)).unwrap();
    assert_eq!(o.dims(), &[1, 4, 1, 1]);
}
