//! Unit tests for code predictor projection, head mapping, fresh cache and cancel.

use std::cell::Cell;

use candle_core::{Device, Tensor};

use crate::error::Error;

use super::predictor::{generate_predictor_frame, project_code_predictor_input, PredictorWeights};
use super::tensor_tests::{is_val, lweights, tm, vec1, Res};
use super::{Qwen3TtsConfig, SamplingParams};

#[test]
fn tensor_predictor_project_input_bias_and_identity() -> Res<()> {
    let dev = Device::Cpu;
    let mut w = vec![0.0f32; 12 * 20];
    for j in 0..12usize {
        w[j * 20] = 1.0;
    }
    let wt = Tensor::from_vec(w, (12, 20), &dev)?;
    let bt = Tensor::from_vec(
        (0..12).map(|j| 0.5 + j as f32 * 0.25).collect::<Vec<f32>>(),
        (12,),
        &dev,
    )?;
    let x = Tensor::from_vec(vec![2.0f32; 20], (1, 20), &dev)?;
    let out = project_code_predictor_input(&x, Some(&wt), Some(&bt))?;
    assert_eq!(out.dims(), &[1, 12]);
    let ov = out.to_vec2::<f32>()?;
    assert!((ov[0][0] - 2.5).abs() < 1e-6, "2.0 + 0.5 = 2.5");
    assert!((ov[0][11] - (2.0 + 0.5 + 11.0 * 0.25)).abs() < 1e-5);

    let xi = Tensor::from_vec(vec![1.0f32, -2.0, 3.0], (1, 3), &dev)?;
    let id_out = project_code_predictor_input(&xi, None, None)?;
    assert_eq!(id_out.to_vec2::<f32>()?, vec![vec![1.0, -2.0, 3.0]]);
    Ok(())
}

#[test]
fn tensor_predictor_refuses_bias_without_weight() -> Res<()> {
    let dev = Device::Cpu;
    let x = Tensor::from_vec(vec![1.0f32, 2.0], (1, 2), &dev)?;
    let b = vec1(2, 1.0, &dev)?;
    assert!(is_val(project_code_predictor_input(&x, None, Some(&b))));
    Ok(())
}

fn tiny_pred_cfg() -> Res<Qwen3TtsConfig> {
    let mut c =
        Qwen3TtsConfig::from_json_bytes(include_bytes!("fixtures/customvoice_config.json"))?;
    c.talker_config.hidden_size = 20;
    c.talker_config.num_code_groups = 4;
    c.talker_config.code_predictor_config.hidden_size = 12;
    c.talker_config.code_predictor_config.num_hidden_layers = 1;
    c.talker_config.code_predictor_config.num_attention_heads = 4;
    c.talker_config.code_predictor_config.num_key_value_heads = 2;
    c.talker_config.code_predictor_config.head_dim = 4;
    Ok(c)
}

fn tiny_pred_weights(dev: &Device, cfg: &Qwen3TtsConfig) -> Res<PredictorWeights> {
    let th = cfg.talker_config.hidden_size;
    let mut lw = lweights(12, 16, 8, 24, 100, dev)?;
    let hd = cfg.talker_config.code_predictor_config.head_dim;
    lw.q_norm = vec1(hd, 1.0, dev)?;
    lw.k_norm = vec1(hd, 1.0, dev)?;
    lw.q_proj = tm(16, 12, 1, dev)?.affine(0.0, 0.0)?;
    lw.k_proj = tm(8, 12, 2, dev)?.affine(0.0, 0.0)?;
    lw.v_proj = tm(8, 12, 3, dev)?.affine(0.0, 0.0)?;
    lw.o_proj = tm(12, 16, 4, dev)?.affine(0.0, 0.0)?;
    lw.gate_proj = tm(24, 12, 5, dev)?.affine(0.0, 0.0)?;
    lw.up_proj = tm(24, 12, 6, dev)?.affine(0.0, 0.0)?;
    lw.down_proj = tm(12, 24, 7, dev)?.affine(0.0, 0.0)?;

    let mut stp = vec![0.0f32; 12 * th];
    stp[0] = 1.0;
    let mut heads = Vec::new();
    for target in [50usize, 61, 72] {
        let mut hv = vec![0.0f32; 80 * 12];
        hv[target * 12] = 20.0;
        heads.push(Tensor::from_vec(hv, (80, 12), dev)?);
    }
    let mut tables = Vec::new();
    for k in 0..3usize {
        let mut tv = vec![0.0f32; 80 * th];
        for r in 0..80usize {
            tv[r * th] = 4.0 + k as f32 * 0.1;
        }
        tables.push(Tensor::from_vec(tv, (80, th), dev)?);
    }
    Ok(PredictorWeights {
        small_to_mtp_w: Some(Tensor::from_vec(stp, (12, th), dev)?),
        small_to_mtp_b: Some(vec1(12, 0.0, dev)?),
        norm: vec1(12, 1.0, dev)?,
        layers: vec![lw],
        codec_embeddings: tables,
        lm_heads: heads,
    })
}

#[test]
fn tensor_predictor_frame_heads_and_fresh_cache_reset() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = tiny_pred_cfg()?;
    let pw = tiny_pred_weights(&dev, &cfg)?;
    let mut tv = vec![0.0f32; 80 * 20];
    for r in 0..80usize {
        tv[r * 20] = 5.0;
    }
    let th_tab = Tensor::from_vec(tv, (80, 20), &dev)?;
    let th_row = Tensor::from_vec(vec![5.0f32; 20], (20,), &dev)?;
    let sp = SamplingParams {
        do_sample: false,
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
    };
    let f1 = generate_predictor_frame(&pw, &cfg, 7, &th_row, &th_tab, &sp, 123, &|| Ok(()))?;
    assert_eq!(f1, vec![7, 50, 61, 72]);
    let f2 = generate_predictor_frame(&pw, &cfg, 7, &th_row, &th_tab, &sp, 123, &|| Ok(()))?;
    assert_eq!(f1, f2, "fresh KV cache per frame gives identical frames");
    Ok(())
}

#[test]
fn tensor_predictor_frame_refuses_oob_first_code_and_cancel_between_groups() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = tiny_pred_cfg()?;
    let pw = tiny_pred_weights(&dev, &cfg)?;
    let th_tab = Tensor::from_vec(vec![1.0f32; 80 * 20], (80, 20), &dev)?;
    let th_row = Tensor::from_vec(vec![5.0f32; 20], (20,), &dev)?;
    let sp = SamplingParams {
        do_sample: false,
        ..SamplingParams::default()
    };
    assert!(is_val(generate_predictor_frame(
        &pw,
        &cfg,
        999,
        &th_row,
        &th_tab,
        &sp,
        1,
        &|| Ok(())
    )));

    let checks = Cell::new(0usize);
    let r = generate_predictor_frame(&pw, &cfg, 7, &th_row, &th_tab, &sp, 1, &|| {
        checks.set(checks.get() + 1);
        if checks.get() >= 2 {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    });
    assert!(
        matches!(r, Err(Error::Cancelled)),
        "cancel between groups -> Cancelled, got {r:?}"
    );
    Ok(())
}
