//! Cluster SFX-D conditioner pure math and assembly tests on tiny cond_dim.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use tokenizers::models::bpe::BPE;
use tokenizers::Tokenizer as RawTokenizer;

use crate::error::Error;

use super::conditioner::{
    assemble_conditioned, normalized_seconds_value, seconds_embedding_from_fourier,
    seconds_fourier_features, SfxConditioner, SfxConditionerParts,
};
use super::config::StableAudioConfig;
use super::t5weights::{T5EncoderWeights, T5LayerWeights};
use super::tokenize::SfxTokenizer;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn is_val<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

#[test]
fn normalized_seconds_small_ceil_vs_medium_and_clamp() -> Res<()> {
    assert!((normalized_seconds_value(5.2, 0.0, 384.0, true)? - 0.015625).abs() < 1e-12);
    assert!(
        (normalized_seconds_value(5.0, 0.0, 384.0, true)? - 0.013020833333333334).abs() < 1e-12
    );
    assert!(
        (normalized_seconds_value(5.2, 0.0, 384.0, false)? - 0.013541666666666667).abs() < 1e-12
    );
    assert_eq!(normalized_seconds_value(500.0, 0.0, 384.0, true)?, 1.0);
    assert_eq!(normalized_seconds_value(0.0, 0.0, 384.0, true)?, 0.0);
    assert!(is_val(normalized_seconds_value(5.0, 10.0, 5.0, true)));
    assert!(is_val(normalized_seconds_value(f64::NAN, 0.0, 384.0, true)));
    assert!(is_val(normalized_seconds_value(
        f64::INFINITY,
        0.0,
        384.0,
        true
    )));
    Ok(())
}

#[test]
fn seconds_fourier_features_layout_256_cos_sin_and_freq_endpoints() -> Res<()> {
    let feat = seconds_fourier_features(6.0, 0.0, 384.0, true)?;
    assert_eq!(feat.len(), 256);
    assert!((f64::from(feat[0]) - 0.9987954562051724).abs() < 1e-6);
    assert!((f64::from(feat[128]) - 0.049067674327418015).abs() < 1e-6);
    assert!((f64::from(feat[64]) - 0.5939513652374817).abs() < 1e-5);
    assert!((f64::from(feat[192]) - 0.8045009482483731).abs() < 1e-5);
    assert!((f64::from(feat[127]) - (-8.943171282117767e-13)).abs() < 1e-5);
    assert!((f64::from(feat[255]) - 1.0).abs() < 1e-5);
    assert!(is_val(seconds_fourier_features(f64::NAN, 0.0, 384.0, true)));
    Ok(())
}

#[test]
fn seconds_embedding_linear_bias_exact_literals() -> Res<()> {
    let dev = Device::Cpu;
    let w = Tensor::from_vec(vec![1.0, 2.0, 0.0, -1.0, 0.5, 0.0, 1.0, 1.0], (2, 4), &dev)?;
    let b = Tensor::from_vec(vec![0.5, -0.5], (2,), &dev)?;
    let out = seconds_embedding_from_fourier(&[2.0, 1.0, 3.0, 4.0], &w, &b)?;
    let v = out.to_vec1::<f32>()?;
    assert_eq!(v, vec![0.5, 7.5]);
    assert!(is_val(seconds_embedding_from_fourier(&[1.0, 2.0], &w, &b)));
    Ok(())
}

#[test]
fn assemble_conditioned_replaces_masked_keeps_valid_and_appends_seconds() -> Res<()> {
    let dev = Device::Cpu;
    let t5 = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        (1, 2, 4),
        &dev,
    )?;
    let pad = Tensor::from_vec(vec![-1.0, -2.0, -3.0, -4.0], (4,), &dev)?;
    let sec = Tensor::from_vec(vec![9.0, 9.0, 8.0, 8.0], (4,), &dev)?;

    let c0 = assemble_conditioned(&t5, &[1, 0], &pad, &sec)?;
    assert_eq!(c0.cross_attention.dims(), &[1, 3, 4]);
    assert_eq!(c0.global.dims(), &[1, 4]);
    let flat0 = c0.cross_attention.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        flat0,
        vec![1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0, 9.0, 9.0, 8.0, 8.0]
    );
    let g0 = c0.global.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(g0, vec![9.0, 9.0, 8.0, 8.0]);

    let c1 = assemble_conditioned(&t5, &[1, 1], &pad, &sec)?;
    let flat1 = c1.cross_attention.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        flat1,
        vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 9.0, 9.0, 8.0, 8.0]
    );

    assert!(is_val(assemble_conditioned(&t5, &[1], &pad, &sec)));
    let bad_pad = Tensor::zeros((2,), DType::F32, &dev)?;
    assert!(is_val(assemble_conditioned(&t5, &[1, 1], &bad_pad, &sec)));
    Ok(())
}

#[test]
fn sfx_conditioner_end_to_end_tiny_tokens_and_seconds() -> Res<()> {
    let dev = Device::Cpu;
    let dir = std::env::temp_dir().join(format!("sfx-cond-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;
    let mut vocab = HashMap::new();
    vocab.insert("a".to_string(), 1);
    vocab.insert("<pad>".to_string(), 0);
    vocab.insert("b".to_string(), 2);
    vocab.insert("ab".to_string(), 3);
    let vp = dir.join("vocab.json");
    let mp = dir.join("merges.txt");
    std::fs::write(&vp, serde_json::to_string(&vocab)?)?;
    std::fs::write(&mp, "a b\n")?;
    let built = BPE::from_file(&vp.to_string_lossy(), &mp.to_string_lossy()).build();
    let _ = std::fs::remove_dir_all(&dir);
    let model = built.map_err(|e| format!("BPE: {e}"))?;
    let raw = RawTokenizer::new(model);
    let tbytes = raw.to_string(false).map_err(|e| format!("ser: {e}"))?;
    let tokenizer = SfxTokenizer::from_bytes(tbytes.as_bytes(), 0, 4)?;

    let sa_cfg = StableAudioConfig {
        prompt_max_length: 8,
        cond_dim: 16,
        seconds_min: 0.0,
        seconds_max: 384.0,
        medium_architecture: false,
        ..sa_base()?
    };
    let t5_cfg = super::config::T5GemmaConfig {
        hidden_size: 16,
        num_attention_heads: 4,
        num_key_value_heads: 4,
        head_dim: 4,
        intermediate_size: 32,
        num_hidden_layers: 1,
        vocab_size: 4,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        query_pre_attn_scalar: 16.0,
        attn_logit_softcap: 50.0,
        t5_pad_token_id: 0,
    };
    let lw = T5LayerWeights {
        pre_sa_ln: Tensor::from_vec(vec![0.0_f32; 16], (16,), &dev)?,
        post_sa_ln: Tensor::from_vec(vec![0.0_f32; 16], (16,), &dev)?,
        pre_ff_ln: Tensor::from_vec(vec![0.0_f32; 16], (16,), &dev)?,
        post_ff_ln: Tensor::from_vec(vec![0.0_f32; 16], (16,), &dev)?,
        q_proj: Tensor::from_vec(vec![0.1_f32; 16 * 16], (16, 16), &dev)?,
        k_proj: Tensor::from_vec(vec![0.1_f32; 16 * 16], (16, 16), &dev)?,
        v_proj: Tensor::from_vec(vec![0.1_f32; 16 * 16], (16, 16), &dev)?,
        o_proj: Tensor::from_vec(vec![0.1_f32; 16 * 16], (16, 16), &dev)?,
        mlp_gate: Tensor::from_vec(vec![0.05_f32; 32 * 16], (32, 16), &dev)?,
        mlp_up: Tensor::from_vec(vec![0.05_f32; 32 * 16], (32, 16), &dev)?,
        mlp_down: Tensor::from_vec(vec![0.05_f32; 16 * 32], (16, 32), &dev)?,
    };
    let t5_weights = T5EncoderWeights {
        embed_tokens: Tensor::from_vec(vec![0.2_f32; 4 * 16], (4, 16), &dev)?,
        final_norm: Tensor::from_vec(vec![0.0_f32; 16], (16,), &dev)?,
        layers: vec![lw],
    };
    let seconds_w = Tensor::from_vec(vec![0.01_f32; 16 * 256], (16, 256), &dev)?;
    let seconds_b = Tensor::from_vec(vec![0.3_f32; 16], (16,), &dev)?;
    let padding_embedding = Tensor::from_vec(vec![-0.7_f32; 16], (16,), &dev)?;

    let cond = SfxConditioner::from_parts(SfxConditionerParts {
        tokenizer,
        sa_cfg,
        t5_cfg,
        t5_weights,
        seconds_w,
        seconds_b,
        padding_embedding: padding_embedding.clone(),
        device: dev,
    })?;
    let out = cond.encode("a", 5.2)?;
    assert_eq!(out.cross_attention.dims(), &[1, 9, 16]);
    assert_eq!(out.global.dims(), &[1, 16]);
    let pad_row = padding_embedding.to_vec1::<f32>()?;
    for t in 1..8 {
        let row = out
            .cross_attention
            .narrow(1, t, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(
            row, pad_row,
            "padded position {t} must equal padding_embedding"
        );
    }
    let last_row = out
        .cross_attention
        .narrow(1, 8, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let g_row = out.global.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        last_row, g_row,
        "last cross token must equal seconds global embedding"
    );
    Ok(())
}

fn sa_base() -> Res<StableAudioConfig> {
    Ok(StableAudioConfig::from_json_bytes(include_bytes!(
        "fixtures/model_config.json"
    ))?)
}
