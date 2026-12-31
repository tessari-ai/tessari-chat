//! Non-ignored unit tests for T3 RoPE, causal masks, KV cache equivalence and alignment analyzer.

use candle_core::{Device, Tensor};

use super::super::conds::T3Conditionals;
use super::block::{build_rope_tables, decoder_forward, BlockWeights};
use super::cache::{build_causal_mask, concat_kv, T3KvCache};
use super::cond::{cond_encoder_forward, CondEncoderWeights};

fn causal_entries(t: &Tensor) -> Vec<Vec<f32>> {
    // Extract 2D row-major for last two dims of a `[1, 1, q, kv]` mask.
    let d = t.dims();
    let q = d[2];
    let kv = d[3];
    t.reshape((q, kv))
        .expect("reshape mask")
        .to_vec2::<f32>()
        .expect("vec2")
}

fn max_abs_tensor_diff(a: &Tensor, b: &Tensor) -> f32 {
    let va = a
        .flatten_all()
        .expect("flat a")
        .to_vec1::<f32>()
        .expect("vec a");
    let vb = b
        .flatten_all()
        .expect("flat b")
        .to_vec1::<f32>()
        .expect("vec b");
    assert_eq!(va.len(), vb.len());
    va.iter()
        .zip(vb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn chatterbox_t3_rope_tables_half_split_layout_values() {
    let dev = Device::Cpu;
    let inv = [1.0f32, 0.5];
    let (c, s) = build_rope_tables(&inv, 0, 2, 4, &dev).expect("rope tables ok");
    assert_eq!(c.dims(), &[1, 1, 2, 4]);
    assert_eq!(s.dims(), &[1, 1, 2, 4]);
    let cv = c
        .squeeze(0)
        .expect("sq c")
        .to_vec3::<f32>()
        .expect("cos vec3");
    let sv = s
        .squeeze(0)
        .expect("sq s")
        .to_vec3::<f32>()
        .expect("sin vec3");
    assert!((cv[0][0][0] - 1.0).abs() < 1e-6);
    assert!(sv[0][0][0].abs() < 1e-6);
    // Position 1 -> angles 1.0 and 0.5 -> layout [c0, c1, c0, c1]
    assert!((cv[0][1][0] - 1.0f64.cos() as f32).abs() < 1e-5);
    assert!((cv[0][1][1] - 0.5f64.cos() as f32).abs() < 1e-5);
    assert!((cv[0][1][0] - cv[0][1][2]).abs() < 1e-6);
    assert!((cv[0][1][1] - cv[0][1][3]).abs() < 1e-6);
    assert!((sv[0][1][0] - sv[0][1][2]).abs() < 1e-6);
    assert!((sv[0][1][1] - sv[0][1][3]).abs() < 1e-6);
}

#[test]
fn chatterbox_t3_causal_mask_offsets_and_kv_concat() {
    let dev = Device::Cpu;
    let m = build_causal_mask(3, 2, &dev).expect("mask ok");
    assert_eq!(m.dims(), &[1, 1, 2, 5]);
    let rows = causal_entries(&m);
    assert_eq!(rows.len(), 2);
    for j in 0..5 {
        let exp0 = if j <= 3 { 0.0 } else { f32::NEG_INFINITY };
        assert!(
            (rows[0][j] == exp0) || (exp0.is_infinite() && rows[0][j].is_infinite()),
            "row0[{j}] mismatch"
        );
        assert_eq!(rows[1][j], 0.0, "row1 must allow all 5 past+cur positions");
    }
    let k1 = Tensor::ones((1, 2, 3, 4), candle_core::DType::F32, &dev).expect("k1");
    let v1 = Tensor::ones((1, 2, 3, 4), candle_core::DType::F32, &dev).expect("v1");
    let kv0 = concat_kv(None, &k1, &v1).expect("concat none");
    assert_eq!(kv0.k.dims(), &[1, 2, 3, 4]);
    let k2 = Tensor::zeros((1, 2, 1, 4), candle_core::DType::F32, &dev).expect("k2");
    let v2 = Tensor::zeros((1, 2, 1, 4), candle_core::DType::F32, &dev).expect("v2");
    let kv1 = concat_kv(Some(&kv0), &k2, &v2).expect("concat some");
    assert_eq!(kv1.k.dims(), &[1, 2, 4, 4]);
    assert_eq!(kv1.v.dims(), &[1, 2, 4, 4]);
}

#[test]
fn chatterbox_t3_tiny_decoder_kv_cache_equivalence() {
    let dev = Device::Cpu;
    let hidden = 32usize;
    let inter = 64usize;
    let mut cfg = super::config::default_t3_config().expect("config");
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.num_kv_heads = 4;
    cfg.head_dim = hidden / 4;
    cfg.inv_freq = (0..(cfg.head_dim / 2))
        .map(|i| (1.0 / 100.0f64.powf(i as f64 / (cfg.head_dim as f64 / 2.0))) as f32)
        .collect();
    let blocks = vec![
        BlockWeights::synthetic_for_test(hidden, inter, &dev).expect("b0"),
        BlockWeights::synthetic_for_test(hidden, inter, &dev).expect("b1"),
    ];
    let norm_w = Tensor::ones(hidden, candle_core::DType::F32, &dev).expect("norm w");

    let seq: Vec<f32> = (0..(10 * hidden))
        .map(|i| (((i * 13) % 31) as f32 - 15.0) * 0.03)
        .collect();
    let full_emb = Tensor::from_vec(seq.clone(), (1, 10, hidden), &dev).expect("full emb");
    let full =
        decoder_forward(&blocks, &norm_w, &cfg, &full_emb, None, None).expect("full forward");

    let pre_emb =
        Tensor::from_vec(seq[..(5 * hidden)].to_vec(), (1, 5, hidden), &dev).expect("pre emb");
    let first =
        decoder_forward(&blocks, &norm_w, &cfg, &pre_emb, None, None).expect("prefill cached");
    let mut past: T3KvCache = first.cache;
    let mut last_h = first.last_hidden;
    for t in 5..10 {
        let step_emb = Tensor::from_vec(
            seq[(t * hidden)..((t + 1) * hidden)].to_vec(),
            (1, 1, hidden),
            &dev,
        )
        .expect("step emb");
        let out = decoder_forward(&blocks, &norm_w, &cfg, &step_emb, Some(&past), None)
            .expect("cached step");
        let prev_expected = full.last_hidden.narrow(1, t, 1).expect("narrow full t");
        let step_diff = max_abs_tensor_diff(&out.last_hidden, &prev_expected);
        assert!(
            step_diff < 1e-4,
            "cached step {t} hidden max diff {step_diff} >= 1e-4"
        );
        past = out.cache;
        last_h = out.last_hidden;
    }
    assert_eq!(past.layers.len(), 2);
    assert_eq!(
        past.layers[0].k.dims()[2],
        10,
        "cache holds all 10 positions"
    );
    let full_last = full.last_hidden.narrow(1, 9, 1).expect("full last");
    let final_diff = max_abs_tensor_diff(&full_last, &last_h);
    assert!(
        final_diff < 1e-4,
        "final cached vs full hidden max diff {final_diff} >= 1e-4"
    );
}

#[test]
fn chatterbox_t3_cond_encoder_tiny_shapes_and_clap_refusal() {
    let dev = Device::Cpu;
    let hidden = 16usize;
    let w = CondEncoderWeights::tiny_for_test(hidden, 4, 3, &dev).expect("cond weights");
    let make_cond = |clap: bool| -> T3Conditionals {
        T3Conditionals {
            speaker_emb: Tensor::ones((1, 4), candle_core::DType::F32, &dev).expect("spk"),
            clap_emb: if clap {
                Some(Tensor::ones((1, 4), candle_core::DType::F32, &dev).expect("clap"))
            } else {
                None
            },
            cond_prompt_speech_tokens: Tensor::zeros((1, 5), candle_core::DType::I64, &dev)
                .expect("tok"),
            cond_prompt_speech_emb: None,
            emotion_adv: Tensor::full(0.5f32, (1, 1, 1), &dev).expect("emo"),
        }
    };
    let cond_no_clap = make_cond(false);
    let prompt_emb =
        Tensor::ones((1, 6, hidden), candle_core::DType::F32, &dev).expect("prompt emb");
    let r0 = cond_encoder_forward(&w, &cond_no_clap, None);
    assert!(r0.is_ok(), "cond encoder without prompt failed: {r0:?}");
    assert_eq!(
        r0.expect("t").dims(),
        &[1, 2, hidden],
        "len_cond = 1 spkr + 0 prompt + 1 emotion = 2"
    );

    let r1 = cond_encoder_forward(&w, &cond_no_clap, Some(&prompt_emb));
    assert!(r1.is_ok(), "cond encoder with prompt failed: {r1:?}");
    assert_eq!(
        r1.expect("t").dims(),
        &[1, 5, hidden],
        "len_cond = 1 + pre_q_len(3) + 1 = 5"
    );

    let cond_clap = make_cond(true);
    let rc = cond_encoder_forward(&w, &cond_clap, None);
    assert!(rc.is_err(), "clap_emb must be refused");
}
