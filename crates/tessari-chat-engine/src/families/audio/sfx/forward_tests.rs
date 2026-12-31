//! Cluster SFX-E full DiT forward shape and sensitivity tests.

use candle_core::Device;

use super::dit::{dit_forward, DitConditioningTensors};
use super::testkit::{det_vals, is_val, make_layer_w, make_top_w, tf, ztf};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
fn dit_forward_output_tokens_exact_and_shape_btc_bct() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = super::testkit::tiny_dit_cfg();
    let top = make_top_w(&cfg, 5, &dev)?;
    let layers = vec![make_layer_w(&cfg, 1, &dev)?, make_layer_w(&cfg, 2, &dev)?];

    let b = 1;
    let t_lat = 5;
    let latent = tf(
        &det_vals(b * t_lat * cfg.io_channels, 9, 0.3),
        &[b, t_lat, cfg.io_channels],
        &dev,
    )?;
    let ctx = tf(
        &det_vals(b * 5 * cfg.context_dim, 10, 0.3),
        &[b, 5, cfg.context_dim],
        &dev,
    )?;
    let global = tf(
        &det_vals(b * cfg.global_dim, 11, 0.3),
        &[b, cfg.global_dim],
        &dev,
    )?;
    let local = tf(
        &det_vals(b * t_lat * cfg.local_dim, 12, 0.2),
        &[b, t_lat, cfg.local_dim],
        &dev,
    )?;
    let time = tf(
        &det_vals(b * cfg.time_features, 13, 0.2),
        &[b, cfg.time_features],
        &dev,
    )?;
    let pmask = tf(&[1.0, 1.0, 1.0, 0.0, 0.0], &[b, t_lat], &dev)?;

    let out = dit_forward(
        &top,
        &layers,
        &cfg,
        DitConditioningTensors {
            latent_btc: &latent,
            context_raw: &ctx,
            global_vec: &global,
            local_cond: &local,
            time_feat: &time,
            value_mask_latent: Some(&pmask),
        },
    )?;
    assert_eq!(
        out.dims(),
        &[b, t_lat, cfg.io_channels],
        "must slice off exactly memory_tokens prefix"
    );
    assert_eq!(out.transpose(1, 2)?.dims(), &[b, cfg.io_channels, t_lat]);
    let ov = out.flatten_all()?.to_vec1::<f32>()?;
    assert!(ov.iter().all(|v| v.is_finite()));
    assert!(ov.iter().any(|&v| v != 0.0));

    assert!(is_val(dit_forward(
        &top,
        &layers[..1],
        &cfg,
        DitConditioningTensors {
            latent_btc: &latent,
            context_raw: &ctx,
            global_vec: &global,
            local_cond: &local,
            time_feat: &time,
            value_mask_latent: None,
        }
    )));
    Ok(())
}

#[test]
fn dit_forward_condition_sensitivity_and_determinism() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = super::testkit::tiny_dit_cfg();
    let top = make_top_w(&cfg, 8, &dev)?;
    let layers = vec![make_layer_w(&cfg, 4, &dev)?, make_layer_w(&cfg, 5, &dev)?];

    let latent = tf(&[0.2; 5 * 4], &[1, 5, 4], &dev)?;
    let ctx_a = tf(
        &det_vals(5 * cfg.context_dim, 21, 0.5),
        &[1, 5, cfg.context_dim],
        &dev,
    )?;
    let ctx_b = tf(
        &det_vals(5 * cfg.context_dim, 99, 0.5),
        &[1, 5, cfg.context_dim],
        &dev,
    )?;
    let g_a = tf(&[0.1; 5], &[1, 5], &dev)?;
    let g_b = tf(&[-0.6; 5], &[1, 5], &dev)?;
    let l_a = ztf(&[1, 5, cfg.local_dim], &dev)?;
    let l_b = tf(&[0.8; 5 * 3], &[1, 5, cfg.local_dim], &dev)?;
    let time = tf(&[0.4; 8], &[1, 8], &dev)?;

    let base1 = dit_forward(
        &top,
        &layers,
        &cfg,
        DitConditioningTensors {
            latent_btc: &latent,
            context_raw: &ctx_a,
            global_vec: &g_a,
            local_cond: &l_a,
            time_feat: &time,
            value_mask_latent: None,
        },
    )?;
    let base2 = dit_forward(
        &top,
        &layers,
        &cfg,
        DitConditioningTensors {
            latent_btc: &latent,
            context_raw: &ctx_a,
            global_vec: &g_a,
            local_cond: &l_a,
            time_feat: &time,
            value_mask_latent: None,
        },
    )?;
    assert_eq!(base1.dims(), &[1, 5, 4]);
    assert_eq!(
        base1.flatten_all()?.to_vec1::<f32>()?,
        base2.flatten_all()?.to_vec1::<f32>()?,
        "dit_forward must be deterministic"
    );

    let o_ctx = dit_forward(
        &top,
        &layers,
        &cfg,
        DitConditioningTensors {
            latent_btc: &latent,
            context_raw: &ctx_b,
            global_vec: &g_a,
            local_cond: &l_a,
            time_feat: &time,
            value_mask_latent: None,
        },
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let o_g = dit_forward(
        &top,
        &layers,
        &cfg,
        DitConditioningTensors {
            latent_btc: &latent,
            context_raw: &ctx_a,
            global_vec: &g_b,
            local_cond: &l_a,
            time_feat: &time,
            value_mask_latent: None,
        },
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let o_l = dit_forward(
        &top,
        &layers,
        &cfg,
        DitConditioningTensors {
            latent_btc: &latent,
            context_raw: &ctx_a,
            global_vec: &g_a,
            local_cond: &l_b,
            time_feat: &time,
            value_mask_latent: None,
        },
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let bf: Vec<f32> = base1.flatten_all()?.to_vec1::<f32>()?;
    for (name, other) in [("context", o_ctx), ("global", o_g), ("local", o_l)] {
        let md = bf
            .iter()
            .zip(&other)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md > 1e-4,
            "{name} perturbation must affect DiT output: {md}"
        );
    }
    Ok(())
}
