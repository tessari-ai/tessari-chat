//! Unit tests for talker incremental KV parity and text projection.

use candle_core::{Device, Tensor};

use crate::nn::math::AttnGeom;

use super::predictor::{generate_predictor_frame, PredictorWeights};
use super::talker::{forward_layers_cached, text_project};
use super::tensor_tests::{is_val, lweights, tm, vec1, Res};
use super::{Qwen3TtsConfig, SamplingParams};

#[test]
fn tensor_incremental_kv_cache_matches_full_prefill_non_square() -> Res<()> {
    let dev = Device::Cpu;
    let layers = vec![
        lweights(16, 32, 16, 24, 10, &dev)?,
        lweights(16, 32, 16, 24, 40, &dev)?,
    ];
    let geom = AttnGeom {
        eps: 1e-6,
        theta: 10_000.0,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
    };
    let mut xv = Vec::new();
    for i in 0..6 * 16 {
        xv.push(((i as f32) * 0.21).cos());
    }
    let x = Tensor::from_vec(xv, (1, 6, 16), &dev)?;
    let mut full_caches = vec![None; layers.len()];
    let full = forward_layers_cached(&x, &layers, &geom, &mut full_caches)?;
    let diff_in = full
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .zip(x.flatten_all()?.to_vec1::<f32>()?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_in > 1e-2,
        "layer stack must transform input, diff {diff_in}"
    );

    let mut caches = vec![None; layers.len()];
    let mut inc_rows = Vec::new();
    for t in 0..6usize {
        let ht = forward_layers_cached(&x.narrow(1, t, 1)?, &layers, &geom, &mut caches)?;
        inc_rows.push(ht.narrow(1, 0, 1)?.to_device(&dev)?);
    }
    assert!(
        caches.iter().all(Option::is_some),
        "KV cache must be populated"
    );
    assert_eq!(caches[0].as_ref().map(|kv| kv.0.dims()[2]), Some(6));
    for (t, inc_row) in inc_rows.iter().enumerate().take(6) {
        let frow = full.narrow(1, t, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let irow = inc_row.flatten_all()?.to_vec1::<f32>()?;
        let md = frow
            .iter()
            .zip(irow.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md < 1e-4,
            "incremental vs prefill step {t} max_abs {md} >= 1e-4"
        );
    }
    Ok(())
}

#[test]
fn tensor_text_project_bias_silu_hand_values() -> Res<()> {
    let dev = Device::Cpu;
    let w1 = tm(6, 4, 3, &dev)?;
    let b1 = Tensor::from_vec(vec![0.4f32, -0.3, 0.8, -1.1, 0.2, 0.7], (6,), &dev)?;
    let w2 = tm(4, 6, 9, &dev)?;
    let b2 = Tensor::from_vec(vec![-0.2f32, 0.5, 1.0, -0.7], (4,), &dev)?;
    let x = Tensor::from_vec(
        vec![0.5f32, -1.0, 2.0, 0.3, -0.4, 1.5, 0.1, -0.6],
        (2, 4),
        &dev,
    )?;
    let out = text_project(&x, &w1, &b1, &w2, &b2)?;
    assert_eq!(out.dims(), &[2, 4]);
    let (x2, w1v, b1v, w2v, b2v, got) = (
        x.to_vec2::<f32>()?,
        w1.to_vec2::<f32>()?,
        b1.to_vec1::<f32>()?,
        w2.to_vec2::<f32>()?,
        b2.to_vec1::<f32>()?,
        out.to_vec2::<f32>()?,
    );
    for r in 0..2usize {
        let mut h = Vec::new();
        for o in 0..6usize {
            let mut s = b1v[o];
            for k in 0..4usize {
                s += x2[r][k] * w1v[o][k];
            }
            h.push(s / (1.0 + (-s).exp()));
        }
        for o in 0..4usize {
            let mut e = b2v[o];
            for k in 0..6usize {
                e += h[k] * w2v[o][k];
            }
            assert!(
                (got[r][o] - e).abs() < 1e-5,
                "text_project mismatch r{r} o{o}"
            );
        }
    }
    Ok(())
}

#[test]
fn tensor_predictor_refuses_degenerate_code_group_count() -> Res<()> {
    let dev = Device::Cpu;
    let mut cfg =
        Qwen3TtsConfig::from_json_bytes(include_bytes!("fixtures/customvoice_config.json"))?;
    cfg.talker_config.hidden_size = 12;
    cfg.talker_config.num_code_groups = 1;
    cfg.talker_config.code_predictor_config.hidden_size = 12;
    cfg.talker_config.code_predictor_config.num_attention_heads = 2;
    cfg.talker_config.code_predictor_config.num_key_value_heads = 1;
    cfg.talker_config.code_predictor_config.head_dim = 8;
    let pw = PredictorWeights {
        small_to_mtp_w: None,
        small_to_mtp_b: None,
        norm: vec1(12, 1.0, &dev)?,
        layers: vec![lweights(12, 16, 8, 24, 1, &dev)?],
        codec_embeddings: vec![tm(32, 12, 2, &dev)?],
        lm_heads: Vec::new(),
    };
    let th_row = vec1(12, 1.0, &dev)?;
    let th_tab = tm(32, 12, 3, &dev)?;
    let sp = SamplingParams::default();
    assert!(is_val(generate_predictor_frame(
        &pw,
        &cfg,
        1,
        &th_row,
        &th_tab,
        &sp,
        1,
        &|| Ok(())
    )));
    cfg.talker_config.num_code_groups = 0;
    assert!(is_val(generate_predictor_frame(
        &pw,
        &cfg,
        1,
        &th_row,
        &th_tab,
        &sp,
        1,
        &|| Ok(())
    )));
    Ok(())
}
