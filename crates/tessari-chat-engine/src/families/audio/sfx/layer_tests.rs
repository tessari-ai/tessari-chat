//! Cluster SFX-E DiT block composition tests: self gate, ungated cross, zero memory local prefix.

use candle_core::Device;

use super::blocks::{dit_block_forward, dit_cross_attn, dit_self_attn, BlockAux};
use super::dit::SfxDitConfig;
use super::ditmath::{adaln_plain_rmsnorm, mlp_two_silu, modulation_plane};
use super::testkit::{close_vec64, is_val, make_layer_w, mod_from_planes, tf, ztf};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn small_cfg() -> SfxDitConfig {
    SfxDitConfig {
        io_channels: 4,
        embed_dim: 16,
        num_heads: 4,
        num_kv_heads: 4,
        head_dim: 4,
        depth: 1,
        context_dim: 6,
        global_dim: 4,
        time_features: 8,
        num_memory_tokens: 0,
        local_dim: 3,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-6,
        rotary_dims: 2,
        rope_theta: 10000.0,
        intermediate_size: 16,
    }
}

fn zero_mlp_and_ff(lw: &mut super::blocks::SfxDitLayerWeights, dev: &Device) -> Res<()> {
    lw.ff_proj = ztf(lw.ff_proj.dims(), dev)?;
    lw.ff_bias = ztf(lw.ff_bias.dims(), dev)?;
    lw.ff_out = ztf(lw.ff_out.dims(), dev)?;
    lw.ff_out_bias = ztf(lw.ff_out_bias.dims(), dev)?;
    lw.local_w2 = ztf(lw.local_w2.dims(), dev)?;
    lw.local_b2 = ztf(lw.local_b2.dims(), dev)?;
    Ok(())
}

#[test]
fn self_attn_gate_modulates_self_delta() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = small_cfg();
    let mut lw = make_layer_w(&cfg, 3, &dev)?;
    zero_mlp_and_ff(&mut lw, &dev)?;
    lw.cross_q = ztf(lw.cross_q.dims(), &dev)?;
    lw.cross_kv = ztf(lw.cross_kv.dims(), &dev)?;
    lw.cross_out = ztf(lw.cross_out.dims(), &dev)?;

    let x_varied = tf(&[0.1, -0.4, 0.2, 0.5].repeat(8), &[1, 2, 16], &dev)?;
    let ctx = ztf(&[1, 2, 16], &dev)?;
    let loc = ztf(&[1, 2, 3], &dev)?;

    let m_high_gate = mod_from_planes([0.0, 0.0, -20.0, 0.0, 0.0, 0.0], 16, &dev)?;
    let m_low_gate = mod_from_planes([0.0, 0.0, 20.0, 0.0, 0.0, 0.0], 16, &dev)?;
    let sc0 = modulation_plane(&m_high_gate, 1)?;
    let sh0 = modulation_plane(&m_high_gate, 0)?;
    let n_s = adaln_plain_rmsnorm(&x_varied, &lw.self_norm, &sc0, &sh0, cfg.norm_eps)?;
    let raw_self = dit_self_attn(&n_s, &lw, None, &cfg)?;
    assert_eq!(raw_self.dims(), x_varied.dims());
    let sr: Vec<f32> = raw_self.flatten_all()?.to_vec1::<f32>()?;
    let sr_max = sr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        sr_max > 1e-3,
        "self_attn raw output must be non-trivial: {sr_max}"
    );
    let out_g1 = dit_block_forward(
        &x_varied,
        &lw,
        BlockAux {
            context_proj: &ctx,
            local_cond: &loc,
            modulation: &m_high_gate,
        },
        None,
        &cfg,
    )?;
    let out_g0 = dit_block_forward(
        &x_varied,
        &lw,
        BlockAux {
            context_proj: &ctx,
            local_cond: &loc,
            modulation: &m_low_gate,
        },
        None,
        &cfg,
    )?;
    let b1 = out_g1.flatten_all()?.to_vec1::<f32>()?;
    let b0 = out_g0.flatten_all()?.to_vec1::<f32>()?;
    let xf: Vec<f32> = x_varied.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(b1.len(), xf.len());
    assert_eq!(b0.len(), xf.len());

    let d1: Vec<f32> = b1.iter().zip(&xf).map(|(&a, &b)| a - b).collect();
    let d0: Vec<f32> = b0.iter().zip(&xf).map(|(&a, &b)| a - b).collect();
    let sr_f64: Vec<f64> = sr.iter().map(|&v| f64::from(v)).collect();
    assert!(
        close_vec64(&d1, &sr_f64, 1e-4),
        "self gate~1 must pass raw self delta"
    );
    assert!(
        d0.iter().all(|v| v.abs() < 1e-3),
        "self gate~0 must suppress self delta: {d0:?}"
    );
    let diff_arms = d1
        .iter()
        .zip(&d0)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_arms > 0.1, "gate arms control must differ");
    Ok(())
}

#[test]
fn cross_attn_residual_has_no_gate() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = small_cfg();
    let mut lw = make_layer_w(&cfg, 7, &dev)?;
    zero_mlp_and_ff(&mut lw, &dev)?;
    lw.self_qkv = ztf(lw.self_qkv.dims(), &dev)?;
    lw.self_out = ztf(lw.self_out.dims(), &dev)?;

    let x = tf(&[0.2, -0.3, 0.5, -0.1].repeat(8), &[1, 2, 16], &dev)?;
    let context_proj = tf(
        &[0.3, 0.1, -0.2, 0.4, 0.05, -0.1].repeat(8),
        &[1, 3, 16],
        &dev,
    )?;
    let loc = ztf(&[1, 2, 3], &dev)?;

    let cross_raw = dit_cross_attn(&x, &context_proj, &lw, &cfg)?;
    assert_eq!(cross_raw.dims(), x.dims());
    let cr: Vec<f32> = cross_raw.flatten_all()?.to_vec1::<f32>()?;
    let cr_max = cr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(cr_max > 1e-3, "cross raw must be non-zero: {cr_max}");

    let m_low = mod_from_planes([0.0, 0.0, 20.0, 0.0, 0.0, 0.0], 16, &dev)?;
    let m_high = mod_from_planes([0.0, 0.0, -20.0, 0.0, 0.0, 0.0], 16, &dev)?;
    let out_low = dit_block_forward(
        &x,
        &lw,
        BlockAux {
            context_proj: &context_proj,
            local_cond: &loc,
            modulation: &m_low,
        },
        None,
        &cfg,
    )?;
    let out_high = dit_block_forward(
        &x,
        &lw,
        BlockAux {
            context_proj: &context_proj,
            local_cond: &loc,
            modulation: &m_high,
        },
        None,
        &cfg,
    )?;

    let xf: Vec<f32> = x.flatten_all()?.to_vec1::<f32>()?;
    let ol: Vec<f32> = out_low.flatten_all()?.to_vec1::<f32>()?;
    let oh: Vec<f32> = out_high.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(ol.len(), xf.len());
    assert_eq!(oh.len(), xf.len());
    let delta_l: Vec<f32> = ol.iter().zip(&xf).map(|(&a, &b)| a - b).collect();
    let cr_f64: Vec<f64> = cr.iter().map(|&v| f64::from(v)).collect();
    assert!(
        close_vec64(&delta_l, &cr_f64, 1e-4),
        "cross delta must be raw cross_out without gate: delta={delta_l:?} cr={cr_f64:?}"
    );
    let arms_diff = ol
        .iter()
        .zip(&oh)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        arms_diff < 1e-4,
        "cross residual must not depend on self gate: {arms_diff}"
    );
    Ok(())
}

#[test]
fn local_biases_nonzero_and_zero_memory_prefix_64() -> Res<()> {
    let dev = Device::Cpu;
    let mut cfg = small_cfg();
    cfg.embed_dim = 8;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 4;
    cfg.num_memory_tokens = 64;
    cfg.local_dim = 3;

    let zeros_in = ztf(&[1, 2, 3], &dev)?;
    let w1 = tf(&[0.5; 8 * 3], &[8, 3], &dev)?;
    let b1 = tf(&[0.4, -0.3, 0.2, 0.1, -0.5, 0.3, 0.2, -0.2], &[8], &dev)?;
    let w2 = tf(&[0.25; 8 * 8], &[8, 8], &dev)?;
    let b2 = tf(&[0.1; 8], &[8], &dev)?;
    let lv = mlp_two_silu(&zeros_in, &w1, Some(&b1), &w2, Some(&b2))?;
    assert_eq!(lv.dims(), &[1, 2, 8]);
    let lvf = lv.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(lvf.len(), 16);
    assert!(
        lvf.iter().any(|&v| v.abs() > 0.05),
        "non-zero biases must yield non-zero local output"
    );
    assert_eq!(
        &lvf[..8],
        &lvf[8..],
        "local output constant per frame on zero local input"
    );

    let mut lw = make_layer_w(&cfg, 11, &dev)?;
    lw.ff_proj = ztf(lw.ff_proj.dims(), &dev)?;
    lw.ff_bias = ztf(lw.ff_bias.dims(), &dev)?;
    lw.ff_out = ztf(lw.ff_out.dims(), &dev)?;
    lw.ff_out_bias = ztf(lw.ff_out_bias.dims(), &dev)?;
    lw.self_qkv = ztf(lw.self_qkv.dims(), &dev)?;
    lw.cross_q = ztf(lw.cross_q.dims(), &dev)?;
    lw.local_w1 = w1;
    lw.local_b1 = b1;
    lw.local_w2 = w2;
    lw.local_b2 = b2;

    let x = tf(&[0.4; 66 * 8], &[1, 66, 8], &dev)?;
    let ctx = ztf(&[1, 2, cfg.embed_dim], &dev)?;
    let m = mod_from_planes([0.0; 6], 8, &dev)?;
    let out = dit_block_forward(
        &x,
        &lw,
        BlockAux {
            context_proj: &ctx,
            local_cond: &zeros_in,
            modulation: &m,
        },
        None,
        &cfg,
    )?;
    assert_eq!(out.dims(), &[1, 66, 8]);
    let delta = (out - x)?;
    let d2 = delta.reshape((66, 8))?.to_vec2::<f32>()?;
    assert_eq!(d2.len(), 66);
    for r in d2.iter().take(64) {
        assert!(
            r.iter().all(|&v| v.abs() < 1e-6),
            "first 64 memory prefix positions must have zero local delta"
        );
    }
    let tail_max = d2[64]
        .iter()
        .chain(d2[65].iter())
        .map(|v| v.abs())
        .fold(0.0f32, f32::max);
    assert!(
        tail_max > 0.05,
        "frame positions after 64-token prefix must get local residual: {tail_max}"
    );
    Ok(())
}

#[test]
fn block_validates_shapes() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = small_cfg();
    let lw = make_layer_w(&cfg, 2, &dev)?;
    let x = tf(&[1.0; 2 * 16], &[1, 2, 16], &dev)?;
    let bad_ctx = ztf(&[1, 2, 7], &dev)?;
    let loc = ztf(&[1, 2, 3], &dev)?;
    let m = ztf(&[1, 6, 16], &dev)?;
    assert!(is_val(dit_block_forward(
        &x,
        &lw,
        BlockAux {
            context_proj: &bad_ctx,
            local_cond: &loc,
            modulation: &m
        },
        None,
        &cfg
    )));
    Ok(())
}
