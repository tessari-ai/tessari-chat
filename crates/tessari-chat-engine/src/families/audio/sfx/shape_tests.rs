//! Cluster SFX-E DiT top conditioning and full tiny forward shape/behavior tests.

use candle_core::Device;

use super::config::StableAudioConfig;
use super::dit::{build_condition, default_rotary_dims, global_modulation_planes, SfxDitConfig};
use super::testkit::{close_vec64, is_val, make_top_w, tf, ztf};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
fn dit_config_from_sa_and_default_rotary_dims() -> Res<()> {
    assert_eq!(default_rotary_dims(64), 32);
    assert_eq!(default_rotary_dims(8), 32);
    assert_eq!(default_rotary_dims(128), 64);

    let sa = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    let c = SfxDitConfig::from_sa_config(&sa);
    assert_eq!(c.io_channels, 256);
    assert_eq!(c.embed_dim, 1024);
    assert_eq!(c.num_heads, 16);
    assert_eq!(c.head_dim, 64);
    assert_eq!(c.depth, 20);
    assert_eq!(c.context_dim, 768);
    assert_eq!(c.global_dim, 768);
    assert_eq!(c.time_features, 256);
    assert_eq!(c.num_memory_tokens, 64);
    assert_eq!(c.local_dim, 257);
    assert_eq!(c.rotary_dims, 32);
    assert_eq!(c.intermediate_size, 4096);
    c.validate()?;

    let mut bad = c.clone();
    bad.embed_dim = 100;
    bad.num_heads = 16;
    bad.head_dim = 6;
    assert!(is_val(bad.validate()));
    Ok(())
}

#[test]
fn build_condition_additive_time_and_global_mlps() -> Res<()> {
    let dev = Device::Cpu;
    let sa = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    let mut cfg = SfxDitConfig::from_sa_config(&sa);
    assert!(cfg.embed_dim > 0);
    cfg.embed_dim = 4;
    cfg.num_heads = 1;
    cfg.head_dim = 4;
    cfg.time_features = 4;
    cfg.global_dim = 3;
    cfg.io_channels = 4;
    cfg.num_memory_tokens = 0;

    let mut top = make_top_w(&cfg, 1, &dev)?;
    let eye4 = tf(
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        &[4, 4],
        &dev,
    )?;
    top.time_w1 = eye4.clone();
    top.time_w2 = eye4.clone();
    top.time_b1 = tf(&[0.5, -0.5, 1.0, 0.0], &[4], &dev)?;
    top.time_b2 = tf(&[0.0, 1.0, -1.0, 0.5], &[4], &dev)?;
    top.global_w1 = ztf(&[4, 3], &dev)?;
    top.global_w2 = ztf(&[4, 4], &dev)?;

    let time_t = tf(&[1.0, 2.0, 0.0, 1.0], &[1, 4], &dev)?;
    let global_t = tf(&[1.0, -1.0, 0.5], &[1, 3], &dev)?;

    let c_time_only = build_condition(&top, &time_t, &global_t)?;
    assert_eq!(c_time_only.dims(), &[1, 1, 4]);
    let ct: Vec<f32> = c_time_only.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        close_vec64(
            &ct,
            &[
                1.2263617142904655,
                2.2263617142904657,
                -0.2689414213699951,
                1.2310585786300048
            ],
            1e-5
        ),
        "time-only MLP mismatch: {ct:?}"
    );

    let mut top_g = make_top_w(&cfg, 1, &dev)?;
    top_g.global_w1 = tf(
        &[0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0],
        &[4, 3],
        &dev,
    )?;
    top_g.global_w2 = eye4.clone();
    top_g.time_w1 = ztf(&[4, 4], &dev)?;
    top_g.time_w2 = ztf(&[4, 4], &dev)?;
    top_g.time_b1 = ztf(&[4], &dev)?;
    top_g.time_b2 = ztf(&[4], &dev)?;
    let c_glob_only = build_condition(&top_g, &time_t, &global_t)?;
    let cg: Vec<f32> = c_glob_only.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        cg.iter().any(|&v| v.abs() > 0.1),
        "global-only MLP must be non-zero when time weights zero"
    );

    let mut top_both = top.clone();
    top_both.global_w1 = top_g.global_w1.clone();
    top_both.global_w2 = eye4;
    let c_both = build_condition(&top_both, &time_t, &global_t)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(c_both.len(), ct.len());
    for i in 0..ct.len() {
        assert!(
            (c_both[i] - (ct[i] + cg[i])).abs() < 1e-5,
            "time+global must add at {i}"
        );
    }

    top_g.time_w1 = ztf(&[4, 4], &dev)?;
    top_both.time_w1 = ztf(&[4, 4], &dev)?;
    top_both.time_w2 = ztf(&[4, 4], &dev)?;
    top_both.time_b1 = ztf(&[4], &dev)?;
    top_both.time_b2 = ztf(&[4], &dev)?;
    top_both.global_w1 = ztf(&[4, 3], &dev)?;
    top_both.global_w2 = ztf(&[4, 4], &dev)?;
    let c_zero = build_condition(&top_both, &time_t, &global_t)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(c_zero.len(), 4);
    assert!(c_zero.iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn global_modulation_maps_h_to_6h_planes() -> Res<()> {
    let dev = Device::Cpu;
    let sa = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    let mut cfg = SfxDitConfig::from_sa_config(&sa);
    assert_eq!(cfg.embed_dim, 1024);
    assert_eq!(6 * cfg.embed_dim, 6144);
    cfg.embed_dim = 32;
    let mut top = make_top_w(&cfg, 4, &dev)?;
    top.global_mod_w1 = tf(&[0.02; 32 * 32], &[32, 32], &dev)?;
    top.global_mod_b1 = tf(&[0.1; 32], &[32], &dev)?;
    top.global_mod_w2 = tf(&[0.01; 6 * 32 * 32], &[6 * 32, 32], &dev)?;
    top.global_mod_b2 = tf(&[0.2; 6 * 32], &[6 * 32], &dev)?;

    let cond = tf(&[0.3; 2 * 32], &[2, 1, 32], &dev)?;
    let planes = global_modulation_planes(&top, &cond)?;
    assert_eq!(planes.dims(), &[2, 6, 32]);
    let pv = planes.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        pv.iter().all(|v| v.is_finite() && (*v - 0.2).abs() > 1e-4),
        "global modulation planes non-trivial"
    );

    let bad_cond = tf(&[1.0, 2.0], &[1, 2], &dev)?;
    assert!(is_val(global_modulation_planes(&top, &bad_cond)));
    Ok(())
}
