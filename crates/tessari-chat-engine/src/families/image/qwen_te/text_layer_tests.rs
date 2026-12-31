//! Tiny INT8 text layer causality, GQA and DeepStack tests on CPU (no external files).

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use super::config::TeTextConfig;
use super::position::text_rope_cos_sin;
use super::text_layer::TextLayer;
use crate::error::{Error, Result};
use crate::weights::convrot::{ComfyQuantConfig, RotatedInt8Linear};

fn tiny_linear(in_f: usize, out_f: usize, seed: u32) -> Result<RotatedInt8Linear> {
    let n = in_f
        .checked_mul(out_f)
        .ok_or_else(|| Error::validation("linear size overflow"))?;
    let mut bytes = Vec::with_capacity(n);
    let mut state = seed;
    for _ in 0..n {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let r = i32::try_from(state % 17).map_err(|_| Error::validation("i32"))? - 8;
        let v = i8::try_from(r).map_err(|_| Error::validation("i8"))?;
        bytes.push(v.to_le_bytes()[0]);
    }
    let scales = vec![0.05f32; out_f];
    let cfg = ComfyQuantConfig {
        format: "int8_tensorwise".to_string(),
        convrot: Some(false),
        convrot_groupsize: None,
    };
    RotatedInt8Linear::from_parts(&bytes, &scales, out_f, in_f, &cfg, DType::F32)
}

fn build_tiny_layer(layer_index: usize) -> Result<(TextLayer, TeTextConfig)> {
    let cfg = TeTextConfig {
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        mrope_section: [4, 4, 4], // sum 12 != half 4 -> use text_rope_cos_sin with explicit section for head_dim 8 below
        intermediate_size: 64,
    };
    let cfg = TeTextConfig {
        mrope_section: [2, 1, 1], // sum 4 == head_dim/2 (8/2 = 4)
        ..cfg
    };
    let h = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let i_dim = cfg.intermediate_size;
    let norm_ones =
        |n: usize| -> Result<Tensor> { Ok(Tensor::from_vec(vec![1.0f32; n], (n,), &Device::Cpu)?) };
    let layer = TextLayer {
        layer_index,
        input_ln: norm_ones(h)?,
        post_attn_ln: norm_ones(h)?,
        q_norm: norm_ones(cfg.head_dim)?,
        k_norm: norm_ones(cfg.head_dim)?,
        q_proj: tiny_linear(h, q_dim, 11)?,
        k_proj: tiny_linear(h, kv_dim, 23)?,
        v_proj: tiny_linear(h, kv_dim, 37)?,
        o_proj: tiny_linear(q_dim, h, 41)?,
        gate_proj: tiny_linear(h, i_dim, 53)?,
        up_proj: tiny_linear(h, i_dim, 67)?,
        down_proj: tiny_linear(i_dim, h, 79)?,
    };
    Ok((layer, cfg))
}

fn positions_for(seq: usize) -> Result<Vec<Vec<i64>>> {
    let mut v = Vec::with_capacity(seq);
    for i in 0..seq {
        v.push(i64::try_from(i).map_err(|_| Error::validation("i64"))?);
    }
    Ok(vec![v.clone(), v.clone(), v])
}

fn base_input(seq: usize, h: usize) -> Result<Tensor> {
    let mut vals = Vec::with_capacity(seq * h);
    for s in 0..seq {
        for c in 0..h {
            let f = c.to_f32().ok_or_else(|| Error::validation("c f32"))?;
            let sf = s.to_f32().ok_or_else(|| Error::validation("s f32"))?;
            vals.push(
                ((c * 7 + s * 3) % 13)
                    .to_f32()
                    .ok_or_else(|| Error::validation("m f32"))?
                    * 0.05
                    + sf * 0.02
                    - f * 0.005,
            );
        }
    }
    Ok(Tensor::from_vec(vals, (1usize, seq, h), &Device::Cpu)?)
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0f64, f64::max)
}

#[test]
fn text_layer_causal_gqa_and_perturbation_control() -> Result<()> {
    let (layer, cfg) = build_tiny_layer(0)?;
    let seq = 5usize;
    let h = cfg.hidden_size;
    let pos = positions_for(seq)?;
    let (cos, sin) = text_rope_cos_sin(
        &pos,
        seq,
        cfg.head_dim,
        cfg.rope_theta,
        cfg.mrope_section,
        1.0,
        &Device::Cpu,
    )?;

    let x_a = base_input(seq, h)?;
    let out_a = layer.forward(&x_a, &cos, &sin, &[], &[], &cfg)?;
    assert_eq!(out_a.dims(), &[1, seq, h]);

    // Future token perturbation (last position) must NOT change earlier positions.
    let mut b_vals = x_a.flatten_all()?.to_vec1::<f32>()?;
    let last_start = (seq - 1) * h;
    for v in b_vals[last_start..].iter_mut() {
        *v += 1.0;
    }
    let x_b = Tensor::from_vec(b_vals, (1usize, seq, h), &Device::Cpu)?;
    let out_b = layer.forward(&x_b, &cos, &sin, &[], &[], &cfg)?;

    let prev_a = out_a
        .narrow(1usize, 0, seq - 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let prev_b = out_b
        .narrow(1usize, 0, seq - 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let causal_d = max_diff(&prev_a, &prev_b);
    assert!(
        causal_d < 1e-4,
        "future token leaked into earlier positions: max diff {causal_d}"
    );

    // Control 1: last-position output DOES change under last-token perturbation (non-vacuous perturbation).
    let last_a = out_a
        .narrow(1usize, seq - 1, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let last_b = out_b
        .narrow(1usize, seq - 1, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(
        max_diff(&last_a, &last_b) > 1e-4,
        "last token must react to itself"
    );

    // Control 2: perturbing token 0 MUST change the LAST token's output (fails on identity stub!).
    let mut c_vals = x_a.flatten_all()?.to_vec1::<f32>()?;
    for v in c_vals[..h].iter_mut() {
        *v += 1.0;
    }
    let x_c = Tensor::from_vec(c_vals, (1usize, seq, h), &Device::Cpu)?;
    let out_c = layer.forward(&x_c, &cos, &sin, &[], &[], &cfg)?;
    let last_c = out_c
        .narrow(1usize, seq - 1, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let flow_d = max_diff(&last_a, &last_c);
    assert!(
        flow_d > 1e-4,
        "token 0 must influence last token through attention: diff {flow_d}"
    );
    Ok(())
}

#[test]
fn text_layer_deepstack_adds_only_at_image_positions() -> Result<()> {
    let (layer, cfg) = build_tiny_layer(0)?; // layer_index = 0 -> receives deepstack[0]
    let seq = 5usize;
    let h = cfg.hidden_size;
    let pos = positions_for(seq)?;
    let (cos, sin) = text_rope_cos_sin(
        &pos,
        seq,
        cfg.head_dim,
        cfg.rope_theta,
        cfg.mrope_section,
        1.0,
        &Device::Cpu,
    )?;
    let x = base_input(seq, h)?;

    let plain = layer.forward(&x, &cos, &sin, &[], &[], &cfg)?;
    let ds_vals = vec![2.5f32; h];
    let ds = Tensor::from_vec(ds_vals, (1usize, h), &Device::Cpu)?;
    let with_ds = layer.forward(&x, &cos, &sin, &[ds], &[1], &cfg)?;

    let row0_p = plain
        .narrow(1usize, 0, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let row0_d = with_ds
        .narrow(1usize, 0, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(
        max_diff(&row0_p, &row0_d) < 1e-5,
        "non-image row 0 must not receive deepstack feature"
    );

    let row1_p = plain
        .narrow(1usize, 1, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let row1_d = with_ds
        .narrow(1usize, 1, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(
        max_diff(&row1_p, &row1_d) > 1.0,
        "image row 1 must receive +2.5 deepstack shift"
    );
    Ok(())
}
