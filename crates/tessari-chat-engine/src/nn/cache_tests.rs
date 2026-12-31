//! Incremental KV cache, mask, logits and loader tests reusing nn test helpers.

use std::collections::BTreeSet;

use candle_core::{DType, Tensor};

use super::blocks::forward_qwen3_layer;
use super::math;
use super::tests::{
    dev, layer_tensor_map, max_abs_diff, t3, tiny_cfg, tiny_layer, tiny_weights, vals,
};
use super::{KvCache, Qwen3Model};
use crate::weights::test_support::{f32_to_bytes, unique_temp_dir, write_safetensors_raw};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

#[test]
fn qwen3_causal_key_bias_literal() {
    let m = math::causal_key_bias(1, 2, 0, Some(&[1, 1, 0]), 3).unwrap();
    assert_eq!(m.len(), 6);
    assert!(m[0] == 0.0 && m[1] < -1e30 && m[2] < -1e30);
    assert!(m[3] == 0.0 && m[4] == 0.0 && m[5] < -1e30);
    let d = math::causal_key_bias(1, 1, 2, Some(&[1, 0, 1]), 3).unwrap();
    assert!(d[0] == 0.0 && d[1] < -1e30 && d[2] == 0.0);
}

#[test]
fn qwen3_kv_cache_incremental_matches_full_forward() {
    let model = Qwen3Model::new(tiny_cfg(), tiny_weights()).unwrap();
    let ids_full = Tensor::from_vec(vec![1u32, 5, 9, 3, 7, 2, 11], (1, 7), &dev()).unwrap();
    let mask = Tensor::from_vec(vec![1.0f32; 7], (1, 7), &dev()).unwrap();
    let full = model.full_hidden(&ids_full, Some(&mask)).unwrap();
    assert_eq!(full.dims(), &[1, 7, 32]);
    let mut cache = KvCache::new(2);
    assert!(cache.is_empty());
    let ids_a = Tensor::from_vec(vec![1u32, 5, 9, 3], (1, 4), &dev()).unwrap();
    let m_a = Tensor::from_vec(vec![1.0f32; 4], (1, 4), &dev()).unwrap();
    let _ = model
        .forward_cached(&ids_a, Some(&m_a), &mut cache)
        .unwrap();
    let mut last_cached = Vec::new();
    for (pos, tok) in [7u32, 2, 11].into_iter().enumerate() {
        let id_t = Tensor::from_vec(vec![tok], (1, 1), &dev()).unwrap();
        let m_t = Tensor::from_vec(vec![1.0f32; 5 + pos], (1, 5 + pos), &dev()).unwrap();
        let out = model.forward_cached(&id_t, Some(&m_t), &mut cache).unwrap();
        last_cached = out.to_vec3::<f32>().unwrap()[0][0].clone();
    }
    assert_eq!(cache.seq_len(), 7);
    let full_last = full.to_vec3::<f32>().unwrap()[0][6].clone();
    assert!(max_abs_diff(&last_cached, &full_last) < 1e-4);
}

#[test]
fn qwen3_padding_attention_mask_blocks_pad_influence() {
    let model = Qwen3Model::new(tiny_cfg(), tiny_weights()).unwrap();
    let ids = Tensor::from_vec(vec![10u32, 20, 30], (1, 3), &dev()).unwrap();
    let m = Tensor::from_vec(vec![1.0f32; 3], (1, 3), &dev()).unwrap();
    let clean = model
        .full_hidden(&ids, Some(&m))
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    let ids_p = Tensor::from_vec(vec![0u32, 10, 20, 30], (1, 4), &dev()).unwrap();
    let mp = Tensor::from_vec(vec![0.0f32, 1.0, 1.0, 1.0], (1, 4), &dev()).unwrap();
    let padded = model
        .full_hidden(&ids_p, Some(&mp))
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    assert!(max_abs_diff(&clean[0][2], &padded[0][3]) < 1e-4);
}

#[test]
fn qwen3_embedding_lookup_and_tied_logits() {
    let w = tiny_weights();
    let table = w.embed_tokens.to_vec2::<f32>().unwrap();
    let model = Qwen3Model::new(tiny_cfg(), w).unwrap();
    let ids = Tensor::from_vec(vec![2u32, 5, 7], 3, &dev()).unwrap();
    let emb = model.embedding_lookup(&ids).unwrap();
    assert_eq!(emb.dims(), &[1, 3, 32]);
    let h = t3(1, 1, 32, &vals(32, 44));
    let lg = model
        .tied_slice_logits(&h, 2, 5)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert_eq!(lg[0].len(), 3);
    let hv = h.to_vec3::<f32>().unwrap();
    for r in 0..3 {
        let dot: f32 = hv[0][0]
            .iter()
            .zip(table[r + 2].iter())
            .map(|(a, b)| a * b)
            .sum();
        assert!((lg[0][r] - dot).abs() < 1e-4);
    }
}

#[test]
fn qwen3_tiny_decoder_layer_shape_and_cache_tensors() {
    let cfg = tiny_cfg();
    let lw = tiny_layer(2);
    let x = t3(1, 5, 32, &vals(160, 22));
    let geom = math::AttnGeom {
        eps: cfg.rms_norm_eps,
        theta: cfg.rope_theta,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
    };
    let (out, kf, vf) = forward_qwen3_layer(&x, &lw, &geom, None, None, 0).unwrap();
    assert_eq!(out.dims(), &[1, 5, 32]);
    assert_eq!(kf.dims(), &[1, 2, 5, 8]);
    assert_eq!(vf.dims(), &[1, 2, 5, 8]);
    assert!(out.to_dtype(DType::F32).unwrap().elem_count() == 160);
}

#[test]
fn qwen3_load_from_source_tiny_synthetic_records_tracker() {
    let dir = unique_temp_dir("nn_load_src");
    let cfg = tiny_cfg();
    let entries_vec = layer_tensor_map(&cfg);
    let raw_entries: Vec<(String, &str, Vec<usize>, Vec<u8>)> = entries_vec
        .iter()
        .map(|(n, sh, v)| (n.clone(), "F32", sh.clone(), f32_to_bytes(v)))
        .collect();
    let st_path = dir.join("tiny.safetensors");
    write_safetensors_raw(&st_path, &raw_entries, None, None);
    let src = SafetensorsSource::open(&st_path).unwrap();
    let expected: BTreeSet<String> = src.keys().into_iter().collect();
    let source_set = expected.clone();
    let mut tracker = StrictLoadTracker::new(expected, source_set);
    let model = Qwen3Model::load_from_source(&src, &mut tracker, "custom.", cfg, &dev()).unwrap();
    assert_eq!(model.config().num_layers, 2);
    tracker.finish(&[]).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
