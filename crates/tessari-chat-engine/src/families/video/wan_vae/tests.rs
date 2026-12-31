//! End-to-end tiny VAE behavior tests and real-weight VAE `#[ignore]` goldens.

use candle_core::{Device, Tensor};

use super::config::{
    latent_frames_for, pixel_pre_scale, validate_frames_4k_plus_1, WanVaeConfig, LATENTS_MEAN,
    LATENTS_STD,
};
use super::model::WanVae;
use super::support::{fx_f32, max_abs_diff, t_f32, tiny_model, REAL_VAE_ST};
use super::{decode_chunk_slices, pixel_frames_for_latent, MAX_CHUNK_LATENT_FRAMES};
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;

#[test]
fn wan_vae_config_and_latent_lattice_formulas() -> Result<()> {
    let c = WanVaeConfig::wan_2_1();
    assert_eq!((c.dim, c.z_dim, c.num_res_blocks), (96, 16, 2));
    assert_eq!(c.dim_mult, [1, 2, 4, 4]);
    assert_eq!(c.temperal_downsample, [false, true, true]);
    assert_eq!(c.temperal_upsample(), [true, true, false]);
    assert_eq!(c.spatial_scale(), 8);
    for (px, lat) in [(1, 1), (5, 2), (9, 3), (33, 9), (49, 13), (81, 21)] {
        assert_eq!(validate_frames_4k_plus_1(px)?, px);
        assert_eq!(latent_frames_for(px)?, lat);
        assert_eq!(pixel_frames_for_latent(lat)?, px);
    }
    for bad in [0usize, 2, 4, 32, 34, 35] {
        assert!(
            validate_frames_4k_plus_1(bad).is_err(),
            "frames {bad} must be refused"
        );
        assert!(latent_frames_for(bad).is_err());
    }
    assert_eq!(
        crate::prompt::find_video_duration_frames("2 сек (33 кадра @16fps)"),
        Some(33)
    );
    assert_eq!(
        crate::prompt::find_video_duration_frames("5 сек (81 кадр)"),
        Some(81)
    );
    Ok(())
}

#[test]
fn wan_vae_latent_normalization_and_pixel_scaling_literals() -> Result<()> {
    let dev = Device::Cpu;
    assert!((LATENTS_MEAN[0] + 0.7571).abs() < 1e-6 && (LATENTS_STD[0] - 2.8184).abs() < 1e-6);
    assert!((LATENTS_MEAN[15] + 0.2921).abs() < 1e-6 && (LATENTS_STD[15] - 1.9160).abs() < 1e-6);
    let z = t_f32(
        (0..32).map(|i| i as f32 * 0.1 - 1.0).collect(),
        &[1, 16, 2, 1, 1],
        &dev,
    )?;
    let zn = WanVae::process_latent_in(&z)?;
    let back = WanVae::process_latent_out(&zn)?;
    assert!(max_abs_diff(&z, &back)? < 1e-5);
    let narrow = Tensor::from_vec(
        (0..16)
            .map(|c| LATENTS_MEAN[c] + LATENTS_STD[c])
            .collect::<Vec<f32>>(),
        (1usize, 16usize, 1usize, 1usize, 1usize),
        &dev,
    )?;
    let nrm = WanVae::process_latent_in(&narrow)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(
        nrm.iter().all(|&v| (v - 1.0).abs() < 1e-5),
        "process_latent_in literal {nrm:?}"
    );
    let p = Tensor::from_vec(vec![0.0f32, 0.5, 1.0], 3usize, &dev)?;
    let pre = pixel_pre_scale(&p)?.flatten_all()?.to_vec1::<f32>()?;
    assert!((pre[0] + 1.0).abs() < 1e-6 && pre[1].abs() < 1e-6 && (pre[2] - 1.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn wan_vae_tiny_synthetic_encode_decode_shapes_and_lattice() -> Result<()> {
    let model = tiny_model()?;
    let dev = Device::Cpu;
    for px in [1usize, 5, 9] {
        let pixels = t_f32(vec![0.4f32; 3 * px * 16 * 16], &[1, 3, px, 16, 16], &dev)?;
        let mu = model.encode_pixels(&pixels)?;
        let want_lat = latent_frames_for(px)?;
        assert_eq!(mu.dims(), &[1, model.config.z_dim, want_lat, 2, 2]);
        let dec = model.decode_pixels01(&mu)?;
        assert_eq!(dec.dims(), &[1, 3, px, 16, 16]);
        let vals = dec.flatten_all()?.to_vec1::<f32>()?;
        assert!(vals
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    }
    let bad_px = t_f32(vec![0.5f32; 3 * 34 * 16 * 16], &[1, 3, 34, 16, 16], &dev)?;
    assert!(
        model.encode_pixels(&bad_px).is_err(),
        "34 frames must be refused"
    );
    Ok(())
}

#[test]
fn wan_vae_chunked_stream_decode_matches_full_decode_tiny() -> Result<()> {
    let model = tiny_model()?;
    let dev = Device::Cpu;
    let pixels = t_f32(vec![0.3f32; 3 * 9 * 16 * 16], &[1, 3, 9, 16, 16], &dev)?;
    let mu = model.encode_pixels(&pixels)?;
    let t_lat = mu.dims()[2];
    assert!(t_lat >= 3);
    let full = model.decode_pixels01(&mu)?;
    let chunked = model.decode_pixels01_chunked(&mu)?;
    assert_eq!(chunked.dims(), full.dims());
    assert!(
        max_abs_diff(&full, &chunked)? < 1e-4,
        "chunked vs full decode diverged"
    );
    for (s, e) in decode_chunk_slices(t_lat)? {
        assert!(e - s <= MAX_CHUNK_LATENT_FRAMES);
    }
    let mvals = mu.flatten_all()?.to_vec1::<f32>()?;
    let mut pert_vals = mvals;
    for v in &mut pert_vals[0..model.config.z_dim * 4] {
        *v += 0.5;
    }
    let mu_pert = Tensor::from_vec(pert_vals, mu.dims().to_vec(), &dev)?;
    let pert = model.decode_pixels01(&mu_pert)?;
    assert!(
        max_abs_diff(&full, &pert)? > 1e-3,
        "control perturbation had no effect"
    );
    Ok(())
}

#[test]
fn wan_vae_frame_batch_axis_roundtrip_literal() -> Result<()> {
    let dev = Device::Cpu;
    let x = t_f32((0..24).map(|i| i as f32).collect(), &[1, 2, 3, 2, 2], &dev)?;
    let (x4, b, t) = super::blocks::to_frame_batch(&x)?;
    assert_eq!((b, t), (1, 3));
    assert_eq!(x4.dims(), &[3, 2, 2, 2]);
    let v = x4.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(&v[0..4], &[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(&v[4..8], &[12.0, 13.0, 14.0, 15.0]);
    assert_eq!(&v[8..12], &[4.0, 5.0, 6.0, 7.0]);
    let back = super::blocks::from_frame_batch(&x4, b, t)?;
    assert_eq!(back.dims(), &[1, 2, 3, 2, 2]);
    assert!(max_abs_diff(&x, &back)? < 1e-6);
    Ok(())
}

fn run_vae_fixture_case(man_str: &str, bin: &[u8], keys: &[&str]) -> Result<()> {
    let dev = Device::new_metal(0)?;
    let source = SafetensorsSource::open(REAL_VAE_ST)?;
    let vae = WanVae::load(&source, WanVaeConfig::wan_2_1(), dev.clone())?;
    let (ps, pv) = fx_f32(man_str, bin, "pixels01_input")?;
    let mu_cached = vae.encode_pixels(&t_f32(pv, &ps, &dev)?)?;
    for k in keys {
        let (shape, vals) = fx_f32(man_str, bin, k)?;
        let want = t_f32(vals, &shape, &dev)?;
        let got = match *k {
            "expected_mu_raw" => mu_cached.clone(),
            "expected_mu_norm" => WanVae::process_latent_in(&mu_cached)?,
            "expected_decode_mu_pixels01" => vae.decode_pixels01(&mu_cached)?,
            "expected_decode_indep_pixels01" => {
                let (zs, zv) = fx_f32(man_str, bin, "z_indep_norm_input")?;
                let z_mu = WanVae::process_latent_out(&t_f32(zv, &zs, &dev)?)?;
                vae.decode_pixels01(&z_mu)?
            }
            other => return Err(Error::validation(format!("unknown fixture key {other}"))),
        };
        let diff = max_abs_diff(&got, &want)?;
        let bound = if *k == "expected_mu_raw" || *k == "expected_mu_norm" {
            0.01
        } else {
            0.02
        };
        println!("VAE_FIXTURE {k}: max_abs_diff={diff:.6} bound={bound}");
        assert!(diff < bound, "{k} max_abs_diff {diff} >= {bound}");
    }
    Ok(())
}

#[test]
#[ignore = "R-016 owner=user tracking=GOAL-021/W007 T-023 real-weight VAE T=5 encode/decode golden parity"]
fn wan_vae_golden_decode_slice() -> Result<()> {
    run_vae_fixture_case(
        include_str!("fixtures/vae_encode_decode_ref.json"),
        include_bytes!("fixtures/vae_encode_decode_ref.bin"),
        &[
            "expected_mu_raw",
            "expected_mu_norm",
            "expected_decode_mu_pixels01",
            "expected_decode_indep_pixels01",
        ],
    )
}

#[test]
#[ignore = "R-016 owner=user tracking=GOAL-021/W007 T-023 real-weight VAE T=9 odd chunk temporal parity"]
fn wan_vae_golden_t9_encode_decode() -> Result<()> {
    run_vae_fixture_case(
        include_str!("fixtures/vae_t9_ref.json"),
        include_bytes!("fixtures/vae_t9_ref.bin"),
        &["expected_mu_raw", "expected_decode_mu_pixels01"],
    )
}

#[test]
fn wan_vae_pixel_post_scale_clamp_literal() -> Result<()> {
    let dev = Device::Cpu;
    let raw = Tensor::from_vec(vec![-3.0f32, -1.0, 0.0, 1.0, 3.0], 5usize, &dev)?;
    let got = super::config::pixel_post_scale(&raw)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let want = [0.0f32, 0.0, 0.5, 1.0, 1.0];
    for (g, w) in got.iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-6, "pixel_post_scale got {got:?}");
    }
    Ok(())
}
