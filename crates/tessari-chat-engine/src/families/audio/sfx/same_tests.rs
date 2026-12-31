//! Cluster SFX-F SAME unit math tests: DyT, qkv slices, attention, FF, weight-norm, geometry.

use candle_core::{Device, Tensor};

use super::geometry::{decode_starts, decoder_graph_latents, same_block_tokens, SfxSameConfig};
use super::testkit::{close_vec64, is_val, make_same_layer_w, same_cfg_tiny, tconst, tf};
use super::units::{
    dyt_norm, merge_weight_norm, same_feed_forward, same_rope_partial, same_self_attention,
    split_same_qkv, SameFfWeights, SfxSameNormWeights,
};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn seq_f32(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| f32::from(u16::try_from(i).unwrap_or(0)))
        .collect()
}

#[test]
fn same_dyt_norm_tanh_alpha_gamma_beta_literal() -> Res<()> {
    let dev = Device::Cpu;
    let x = tf(&[0.5, -1.0], &[1, 1, 2], &dev)?;
    let n = SfxSameNormWeights {
        alpha: tconst(2.0, &[1], &dev)?,
        gamma: tconst(3.0, &[2], &dev)?,
        beta: tconst(1.0, &[2], &dev)?,
    };
    let y = dyt_norm(&x, &n)?;
    let yv = y.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(yv.len(), 2);
    assert!(
        close_vec64(&yv, &[3.2847824678672946, -1.8920827402274507], 1e-6),
        "dyt mismatch: {yv:?}"
    );
    let bad_n = SfxSameNormWeights {
        alpha: tconst(2.0, &[2], &dev)?,
        ..n.clone()
    };
    assert!(is_val(dyt_norm(&x, &bad_n)));
    Ok(())
}

#[test]
fn same_qkv_slices_5d_and_3d_exact_indices() -> Res<()> {
    let dev = Device::Cpu;
    let qkv5 = tf(&seq_f32(30), &[1, 2, 15], &dev)?;
    let p = split_same_qkv(&qkv5, 3, true)?;
    let qv = p.q.flatten_all()?.to_vec1::<f32>()?;
    let kv = p.k.flatten_all()?.to_vec1::<f32>()?;
    let vv = p.v.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(qv, vec![0.0, 1.0, 2.0, 15.0, 16.0, 17.0]);
    assert_eq!(kv, vec![3.0, 4.0, 5.0, 18.0, 19.0, 20.0]);
    assert_eq!(vv, vec![6.0, 7.0, 8.0, 21.0, 22.0, 23.0]);
    let qd = p
        .q_diff
        .ok_or("q_diff must exist for differential")?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let kd = p
        .k_diff
        .ok_or("k_diff must exist for differential")?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(qd, vec![9.0, 10.0, 11.0, 24.0, 25.0, 26.0]);
    assert_eq!(kd, vec![12.0, 13.0, 14.0, 27.0, 28.0, 29.0]);

    let qkv3 = tf(&seq_f32(9), &[1, 1, 9], &dev)?;
    let p3 = split_same_qkv(&qkv3, 3, false)?;
    assert!(p3.q_diff.is_none() && p3.k_diff.is_none());
    assert_eq!(p3.q.flatten_all()?.to_vec1::<f32>()?, vec![0.0, 1.0, 2.0]);
    assert_eq!(p3.k.flatten_all()?.to_vec1::<f32>()?, vec![3.0, 4.0, 5.0]);
    assert_eq!(p3.v.flatten_all()?.to_vec1::<f32>()?, vec![6.0, 7.0, 8.0]);

    assert!(is_val(split_same_qkv(&qkv5, 4, true)));
    Ok(())
}

#[test]
fn same_partial_rope_tail_bit_unchanged_8_dims() -> Res<()> {
    let dev = Device::Cpu;
    let mut cfg = same_cfg_tiny();
    cfg.head_dim = 8;
    cfg.rope_dims = 4;
    let x = tf(&seq_f32(24), &[1, 1, 3, 8], &dev)?;
    let out = same_rope_partial(&x, &cfg)?;
    assert_eq!(out.dims(), &[1, 1, 3, 8]);
    let tail_out = out.narrow(3, 4, 4)?.flatten_all()?.to_vec1::<f32>()?;
    let tail_orig = x.narrow(3, 4, 4)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        tail_out, tail_orig,
        "tail 4 dims of head_dim=8 must be bit-unchanged"
    );
    let h_out = out
        .narrow(2, 1, 1)?
        .narrow(3, 0, 4)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let h_in = x
        .narrow(2, 1, 1)?
        .narrow(3, 0, 4)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let hd = h_out
        .iter()
        .zip(&h_in)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(hd > 1e-3, "prefix 4 dims at pos 1 must rotate");

    let real = SfxSameConfig::from_sa_config(&super::config::StableAudioConfig::from_json_bytes(
        include_bytes!("fixtures/model_config.json"),
    )?);
    assert_eq!(real.head_dim, 64);
    assert_eq!(real.rope_dims, 32);
    Ok(())
}

#[test]
fn same_self_attention_diff_branches_cancel_when_qd_kd_equal_qk() -> Res<()> {
    let dev = Device::Cpu;
    let mut cfg = same_cfg_tiny();
    cfg.differential = true;
    cfg.rope_dims = 4;
    let mut lw = make_same_layer_w(&cfg, 2, &dev)?;
    let h = cfg.dim;
    let wq = lw.to_qkv.narrow(0, 0, h)?;
    let wk = lw.to_qkv.narrow(0, h, h)?;
    let wv = lw.to_qkv.narrow(0, 2 * h, h)?;
    lw.to_qkv = Tensor::cat(&[&wq, &wk, &wv, &wq, &wk], 0)?;

    let input = tf(
        &seq_f32(4 * h)
            .iter()
            .map(|v| v * 0.05 - 0.5)
            .collect::<Vec<_>>(),
        &[1, 4, h],
        &dev,
    )?;
    let out = same_self_attention(&input, &lw, &cfg)?;
    assert_eq!(out.dims(), input.dims());
    let flat = out.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(flat.len(), input.elem_count());
    let mx = flat.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        mx < 1e-6,
        "identical q/k and q_diff/k_diff branches must cancel to ~0, got max {mx}"
    );

    let mut lw2 = lw.clone();
    // Control: replace q_diff rows with wk rows (different from q)
    let wq2 = lw.to_qkv.narrow(0, 0, h)?;
    let wk2 = lw.to_qkv.narrow(0, h, h)?;
    let wv2 = lw.to_qkv.narrow(0, 2 * h, h)?;
    lw2.to_qkv = Tensor::cat(&[&wq2, &wk2, &wv2, &wk2, &wk2], 0)?;
    let out2 = same_self_attention(&input, &lw2, &cfg)?;
    let mx2 = out2
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max);
    assert!(
        mx2 > 1e-4,
        "control arm with differing q_diff must be non-zero: {mx2}"
    );
    Ok(())
}

#[test]
fn same_ff_silu_and_sinusoidal_goldens() -> Res<()> {
    let dev = Device::Cpu;
    let w = SameFfWeights {
        in_proj: tf(&[1.0, 0.0, 0.0, 1.0, 0.25, 0.0, 0.0, 0.0625], &[4, 2], &dev)?,
        in_bias: tconst(0.0, &[4], &dev)?,
        out_proj: tf(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &dev)?,
        out_bias: tconst(0.0, &[2], &dev)?,
    };
    let input = tf(&[2.0, 4.0], &[1, 1, 2], &dev)?;
    let o_silu = same_feed_forward(&input, &w, 2, false)?;
    let v_silu = o_silu.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(v_silu.len(), 2);
    assert!(
        close_vec64(&v_silu, &[0.6224593312018546, 0.5621765008857981], 1e-5),
        "ff silu mismatch: {v_silu:?}"
    );

    let o_sin = same_feed_forward(&input, &w, 2, true)?;
    let v_sin = o_sin.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        close_vec64(&v_sin, &[2.0, 2.82842712474619], 1e-5),
        "ff sin mismatch: {v_sin:?}"
    );
    assert!(
        (v_sin[1] - v_silu[1]).abs() > 1.0,
        "sinusoidal vs silu must differ"
    );

    let mut wb = w.clone();
    wb.out_bias = tf(&[1.5, -2.5], &[2], &dev)?;
    let ob = same_feed_forward(&input, &wb, 2, false)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(
        close_vec64(&ob, &[2.1224593312018545, -1.9378234991142018], 1e-5),
        "ff out_bias mismatch"
    );
    Ok(())
}

#[test]
fn merge_weight_norm_row_l2_equals_g_and_hand_value() -> Res<()> {
    let dev = Device::Cpu;
    let v = tf(&[3.0, 4.0], &[1, 2], &dev)?;
    let g = tconst(10.0, &[1, 1, 1], &dev)?;
    let w = merge_weight_norm(&v, &g)?;
    assert_eq!(w.dims(), &[1, 2]);
    let wf = w.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(wf, vec![6.0, 8.0]);

    let v2 = tf(&[3.0, 4.0, 1.0, 2.0], &[2, 2], &dev)?;
    let g2 = tf(&[10.0, -7.0], &[2, 1, 1], &dev)?;
    let w2 = merge_weight_norm(&v2, &g2)?;
    let w2m = w2.reshape((2, 2))?.to_vec2::<f32>()?;
    assert_eq!(w2m.len(), 2);
    let n0 = (w2m[0][0] * w2m[0][0] + w2m[0][1] * w2m[0][1]).sqrt();
    let n1 = (w2m[1][0] * w2m[1][0] + w2m[1][1] * w2m[1][1]).sqrt();
    assert!((n0 - 10.0).abs() < 1e-5, "row0 norm {n0} must equal |g|=10");
    assert!((n1 - 7.0).abs() < 1e-5, "row1 norm {n1} must equal |g|=7");

    let vz = tconst(0.0, &[1, 2], &dev)?;
    assert!(is_val(merge_weight_norm(&vz, &g)));
    Ok(())
}

#[test]
fn decoder_graph_latents_exact_branches() -> Res<()> {
    let sa = super::config::StableAudioConfig::from_json_bytes(include_bytes!(
        "fixtures/model_config.json"
    ))?;
    let cfg = SfxSameConfig::from_sa_config(&sa);
    assert_eq!(cfg.latent_dim, 256);
    assert_eq!(cfg.dim, 768);
    assert_eq!(cfg.stride, 16);
    assert_eq!(cfg.chunk_size, 32);
    assert_eq!(cfg.downsampling_ratio, 4096);
    assert_eq!(cfg.audio_channels, 2);
    assert_eq!(cfg.mapping_out_channels, 512);
    assert!(cfg.midpoint_shift && !cfg.medium_architecture && cfg.differential);

    assert_eq!(decoder_graph_latents(&cfg, 200, true)?, 128);
    assert_eq!(decoder_graph_latents(&cfg, 120, true)?, 120);
    assert_eq!(decoder_graph_latents(&cfg, 121, true)?, 122);
    assert_eq!(decoder_graph_latents(&cfg, 121, false)?, 122);
    assert_eq!(decoder_graph_latents(&cfg, 200, false)?, 200);
    assert_eq!(decoder_graph_latents(&cfg, 120, false)?, 120);

    let mut non_mid = cfg.clone();
    non_mid.midpoint_shift = false;
    assert_eq!(decoder_graph_latents(&non_mid, 121, false)?, 121);
    assert_eq!(decoder_graph_latents(&non_mid, 200, true)?, 128);

    let mut bad = cfg;
    bad.stride = 0;
    assert!(is_val(decoder_graph_latents(&bad, 121, false)));
    Ok(())
}

#[test]
fn decode_starts_and_block_tokens_exact_literals() -> Res<()> {
    assert_eq!(decode_starts(120, true)?, vec![0]);
    assert_eq!(decode_starts(128, true)?, vec![0]);
    assert_eq!(decode_starts(300, true)?, vec![0, 96, 172]);
    assert_eq!(decode_starts(300, false)?, vec![0]);
    assert_eq!(decode_starts(129, true)?, vec![0, 1]);

    let sa = super::config::StableAudioConfig::from_json_bytes(include_bytes!(
        "fixtures/model_config.json"
    ))?;
    let real_cfg = SfxSameConfig::from_sa_config(&sa);
    assert_eq!(same_block_tokens(&real_cfg, 120)?, 34);
    let tiny = same_cfg_tiny();
    assert_eq!(tiny.chunk_size, 4);
    assert_eq!(tiny.stride, 2);
    assert_eq!(same_block_tokens(&tiny, 6)?, 6);

    let mut med = real_cfg;
    med.medium_architecture = true;
    assert_eq!(same_block_tokens(&med, 10)?, 10 * (med.stride + 1));
    Ok(())
}
