//! Tiny DiT forward behavior tests, modulation gate tests and real-weight DiT `#[ignore]` goldens.

use candle_core::{DType, Device, Tensor};

use super::blocks::{block_forward, BlockContext};
use super::config::WanDitConfig;
use super::rope::rope_cos_sin;
use super::support::{max_abs_diff, mean_abs_diff, t_f32, tiny_block, tiny_wan_dit, REAL_T2V_GGUF};
use super::WanDit;
use crate::error::{Error, Result};
use crate::ops::attention::SdpaChunkConfig;
use crate::ops::LinearLayer;
use crate::weights::gguf::GgufSource;

#[test]
fn wan_tiny_2block_forward_velocity_shapes_and_finite() -> Result<()> {
    let dit = tiny_wan_dit()?;
    let dev = Device::Cpu;
    let x = t_f32(
        (0..4 * 2 * 4 * 4)
            .map(|i| (i % 19) as f32 * 0.05 - 0.4)
            .collect(),
        &[1, 4, 2, 4, 4],
        &dev,
    )?;
    let (tokens, grid) = dit.patch_embed(&x)?;
    assert_eq!(grid, (2, 2, 2));
    assert_eq!(tokens.dims(), &[1, 8, dit.config.dim]);

    let ctx_raw = t_f32(
        vec![0.2f32; 5 * dit.config.text_dim],
        &[1, 5, dit.config.text_dim],
        &dev,
    )?;
    let ctx = dit.text_embedding(&ctx_raw)?;
    assert_eq!(ctx.dims(), &[1, 5, dit.config.dim]);

    let t = Tensor::from_vec(vec![500.0f32], 1usize, &dev)?;
    let e = dit.time_embedding(&t)?;
    assert_eq!(e.dims(), &[1, 1, dit.config.dim]);
    let e0 = dit.time_projection(&e)?;
    assert_eq!(e0.dims(), &[1, 1, 6, dit.config.dim]);

    let v = dit.forward_velocity(&x, 500.0, &ctx)?;
    assert_eq!(
        v.dims(),
        x.dims(),
        "DiT velocity output shape must match input latent shape"
    );
    assert!(v
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|x| x.is_finite()));
    Ok(())
}

#[test]
fn wan_block_modulation_gate_order_and_cross_attn_residual_behavior() -> Result<()> {
    let dev = Device::Cpu;
    let cfg = WanDitConfig::tiny();
    let mut bw = tiny_block(99, &cfg, &dev)?;
    // Build block with non-zero output branch biases directly: self-attn path output = sa_o bias when q/k/v weights zero.
    set_lin_const_out(&mut bw.sa_q, 0.0, &dev)?;
    set_lin_const_out(&mut bw.sa_k, 0.0, &dev)?;
    set_lin_const_out(&mut bw.sa_v, 1.0, &dev)?;
    set_lin_const_out(&mut bw.sa_o, 2.0, &dev)?; // self_attn returns constant 2.0 vector (o linear maps v to 2.0 via bias, weights 0 -> output = bias = 2.0!)
    set_lin_const_out(&mut bw.ca_q, 0.0, &dev)?;
    set_lin_const_out(&mut bw.ca_k, 0.0, &dev)?;
    set_lin_const_out(&mut bw.ca_v, 1.0, &dev)?;
    set_lin_const_out(&mut bw.ca_o, 3.0, &dev)?; // cross_attn output constant 3.0
                                                 // FFN zero output by default (ffn2 weights 0 and bias 0) -> FFN branch returns 0.
    set_lin_const_out(&mut bw.ffn2, 0.0, &dev)?;
    // Note: cross_attn o bias is added even with gates -> set norm1/norm modulation gates controlled via e0:
    // e0 for 6 modulation pieces: e0 shape [1, 1, 6, dim], modulation param set to zero so e0 IS e directly.
    bw.modulation = Tensor::zeros((1usize, 6usize, cfg.dim), DType::F32, &dev)?;
    // e0[0]=shift_msa=0, e0[1]=scale_msa=0, e0[2]=gate_msa=G1, e0[3]=shift_mlp=0, e0[4]=scale_mlp=0, e0[5]=gate_mlp=G2.
    let make_e0 = |g_sa: f32, g_ff: f32| -> Result<Tensor> {
        let mut v = vec![0.0f32; 6 * cfg.dim];
        for d in 0..cfg.dim {
            v[2 * cfg.dim + d] = g_sa;
            v[5 * cfg.dim + d] = g_ff;
        }
        t_f32(v, &[1, 1, 6, cfg.dim], &dev)
    };
    let context = t_f32(vec![0.5f32; 4 * cfg.dim], &[1, 4, cfg.dim], &dev)?;
    let (cos, sin) = rope_cos_sin((1, 1, 1), cfg.head_dim()?, cfg.theta, &dev)?;
    let x = t_f32(vec![0.7f32; cfg.dim], &[1, 1, cfg.dim], &dev)?;
    let sdpa_cfg = SdpaChunkConfig::new(4, 1024 * 1024, None)?;

    // Arm 1: gates g_sa=0, g_ff=0 -> x_out = x + cross_attn(3.0) (self-attn gated to 0).
    let e_zero = make_e0(0.0, 0.0)?;
    let bctx_z = BlockContext {
        e0: &e_zero,
        cos: &cos,
        sin: &sin,
        context: &context,
        strength: 0.0,
        sdpa_cfg: &sdpa_cfg,
    };
    let y_a = block_forward(&bw, &x, &bctx_z, &cfg)?;
    // Expected y = x + 3.0 = 3.7 (cross-attn not gated).
    let ya_v = y_a.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        (ya_v[0] - 3.7).abs() < 1e-3,
        "gates=0 must only add cross-attn residual: got {} want 3.7",
        ya_v[0]
    );

    // Arm 2: gates g_sa=1, g_ff=0 -> x_out = x + 1*sa(2.0) + cross(3.0) = 5.7.
    let e_sa = make_e0(1.0, 0.0)?;
    let bctx_s = BlockContext {
        e0: &e_sa,
        cos: &cos,
        sin: &sin,
        context: &context,
        strength: 0.0,
        sdpa_cfg: &sdpa_cfg,
    };
    let y_b = block_forward(&bw, &x, &bctx_s, &cfg)?;
    let yb_v = y_b.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        (yb_v[0] - 5.7).abs() < 1e-3,
        "g_sa=1 must add self-attn branch: got {} want 5.7",
        yb_v[0]
    );

    // Arm 3: prove FFN gate e[5] also controls FFN branch: make FFN non-zero and check g_ff.
    set_lin_const_out(&mut bw.ffn2, 5.0, &dev)?;
    let ec0 = make_e0(0.0, 0.0)?;
    let bctx_c0 = BlockContext {
        e0: &ec0,
        cos: &cos,
        sin: &sin,
        context: &context,
        strength: 0.0,
        sdpa_cfg: &sdpa_cfg,
    };
    let y_c0 = block_forward(&bw, &x, &bctx_c0, &cfg)?;
    let ec1 = make_e0(0.0, 1.0)?;
    let bctx_c1 = BlockContext {
        e0: &ec1,
        cos: &cos,
        sin: &sin,
        context: &context,
        strength: 0.0,
        sdpa_cfg: &sdpa_cfg,
    };
    let y_c1 = block_forward(&bw, &x, &bctx_c1, &cfg)?;
    let diff_f = max_abs_diff(&y_c0, &y_c1)?;
    assert!(
        diff_f > 4.0,
        "g_ff must gate FFN branch (expected jump ~5, got {diff_f})"
    );
    Ok(())
}

fn set_lin_const_out(lin: &mut LinearLayer, bias_val: f32, dev: &Device) -> Result<()> {
    let wd = match &lin.kind {
        crate::ops::LinearKind::Dense { weight, .. } => weight.dims().to_vec(),
        _ => return Err(Error::validation("expected dense lin in test")),
    };
    let w = Tensor::zeros((wd[0], wd[1]), DType::F32, dev)?;
    lin.kind = crate::ops::LinearKind::Dense {
        weight: w,
        bias: None,
    };
    lin.bias = Some(Tensor::from_vec(vec![bias_val; wd[0]], wd[0], dev)?);
    lin.adapters.clear();
    lin.bias_diff = None;
    Ok(())
}

#[test]
fn wan_gguf_linear_from_gguf_source_real_time_embedding_weight() -> Result<()> {
    let gguf = GgufSource::open(REAL_T2V_GGUF)?;
    let dev = Device::Cpu;
    let lin = LinearLayer::from_gguf_source(
        &gguf,
        "time_embedding.0.weight",
        Some("time_embedding.0.bias"),
        &dev,
        None,
    )?;
    let x = t_f32(vec![0.05f32; 3 * 256], &[1, 3, 256], &dev)?;
    let y = lin.forward(&x)?;
    assert_eq!(y.dims(), &[1, 3, 5120]);
    let yv = y.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        yv.iter().any(|v| v.abs() > 1e-6),
        "real GGUF linear output must be non-zero"
    );
    Ok(())
}

#[test]
#[ignore = "R-016 owner=user tracking=GOAL-021/W007 T-024 real-weight Wan DiT block0 and Head GGUF golden parity"]
fn wan_dit_golden_single_step() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let gguf = GgufSource::open(REAL_T2V_GGUF)?;
    let cfg = WanDitConfig::wan_2_1_14b();

    let dit = WanDit::load(&gguf, cfg.clone(), dev.clone(), None, 0.0)?;

    let man = include_str!("fixtures/dit_block0_ref.json");
    let bin = include_bytes!("fixtures/dit_block0_ref.bin");
    let (xs, xv) = super::support::fx_f32(man, bin, "x_lat_input")?;
    let x_lat = t_f32(xv, &xs, &dev)?;

    let (tokens, grid) = dit.patch_embed(&x_lat)?;
    let (_, want_patch) = super::support::fx_f32(man, bin, "patch_tokens")?;
    let want_patch_t = t_f32(want_patch, &[1, 8, 5120], &dev)?;
    let dp = max_abs_diff(&tokens, &want_patch_t)?;
    println!("DIT_GOLDEN patch_tokens max_abs={dp:.7}");

    let (cs, cv) = super::support::fx_f32(man, bin, "context_raw_input")?;
    let ctx = dit.text_embedding(&t_f32(cv, &cs, &dev)?)?;
    let (_, want_ctx) = super::support::fx_f32(man, bin, "context_emb")?;
    let want_ctx_t = t_f32(want_ctx, &[1, 16, 5120], &dev)?;
    let dc = max_abs_diff(&ctx, &want_ctx_t)?;
    println!("DIT_GOLDEN context_emb max_abs={dc:.7}");

    let (ts, tv) = super::support::fx_f32(man, bin, "timestep_input")?;
    let t_t = t_f32(tv, &ts, &dev)?;
    let e = dit.time_embedding(&t_t)?;
    let (_, want_e) = super::support::fx_f32(man, bin, "e_time_emb")?;
    let want_e_t = t_f32(want_e, &[1, 1, 5120], &dev)?;
    let de = max_abs_diff(&e, &want_e_t)?;
    println!("DIT_GOLDEN e_time_emb max_abs={de:.7}");

    let e0 = dit.time_projection(&e)?;
    let (_, want_e0) = super::support::fx_f32(man, bin, "e0_proj")?;
    let want_e0_t = t_f32(want_e0, &[1, 1, 6, 5120], &dev)?;
    let de0 = max_abs_diff(&e0, &want_e0_t)?;
    println!("DIT_GOLDEN e0_proj max_abs={de0:.7}");

    let (cos, sin) = rope_cos_sin(grid, cfg.head_dim()?, cfg.theta, &dev)?;
    let b0_out = dit.block_forward_at(0, &tokens, &e0, &cos, &sin, &ctx)?;
    let (_, want_b0) = super::support::fx_f32(man, bin, "expected_block0_out")?;
    let want_b0_t = t_f32(want_b0, &[1, 8, 5120], &dev)?;
    let db_max = max_abs_diff(&b0_out, &want_b0_t)?;
    let db_mean = mean_abs_diff(&b0_out, &want_b0_t)?;
    println!("DIT_GOLDEN block0 max_abs={db_max:.7} mean_abs={db_mean:.7}");

    let h_out = dit.head(&b0_out, &e)?;
    let (_, want_h) = super::support::fx_f32(man, bin, "expected_head_out")?;
    let want_h_t = t_f32(want_h, &[1, 8, 64], &dev)?;
    let dh = max_abs_diff(&h_out, &want_h_t)?;
    println!("DIT_GOLDEN head_out max_abs={dh:.7}");

    assert!(dp < 0.0005, "patch_tokens max_abs {dp} >= 0.0005");
    assert!(dc < 0.001, "context_emb max_abs {dc} >= 0.001");
    assert!(de < 0.001 && de0 < 0.002, "time emb/proj diff {de}/{de0}");
    assert!(
        db_max < 0.002 && db_mean < 0.0005,
        "block0 max={db_max} mean={db_mean} exceed thresholds"
    );
    assert!(dh < 0.002, "head max_abs {dh} >= 0.002");
    Ok(())
}
