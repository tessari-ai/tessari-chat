//! Tests for condition dimension rounding, VAE latent packing and condition crop/resize.

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use image::{Rgb, RgbImage};

use super::pixels::{
    calculate_condition_dims, load_condition_rgb, pack_vae_latents_to_2d,
    prepare_condition_rgb_list, unpack_target_2d_to_5d, vae_decoded_to_rgb,
};
use crate::error::{Error, Result};

use super::pipeline::Qwen21EngineConfig;
use super::test_support::TempDir;
use super::testkit::{sample_frame_spec, write_rgb_png};
use crate::families::image::qwen_te::{TE_MAX_PIXELS, TE_MIN_PIXELS};

#[test]
fn condition_dims_python_round_literals_and_invalid_ratio() -> Result<()> {
    let cases = [
        (1.0_f64, (1024u32, 1024u32)),
        (0.8_f64, (928u32, 1152u32)),
        (1.25_f64, (1152u32, 928u32)),
        (16.0 / 9.0, (1376u32, 768u32)),
        (9.0 / 16.0, (768u32, 1376u32)),
    ];
    for (ratio, want) in cases {
        assert_eq!(
            calculate_condition_dims(1_048_576, ratio)?,
            want,
            "ratio {ratio}"
        );
    }
    assert!(calculate_condition_dims(1_048_576, 0.0).is_err());
    assert!(calculate_condition_dims(1_048_576, -1.0).is_err());
    assert!(calculate_condition_dims(1_048_576, f64::NAN).is_err());
    Ok(())
}

#[test]
fn pack_unpack_vae_latents_literal_layout_and_exact_inverse() -> Result<()> {
    let mut vals = Vec::with_capacity(64 * 8);
    for i in 0..512u32 {
        let v = num_traits::ToPrimitive::to_f32(&i).ok_or_else(|| Error::validation("i f32"))?;
        vals.push(v);
    }
    let z = Tensor::from_vec(
        vals,
        (1usize, 64usize, 1usize, 2usize, 4usize),
        &Device::Cpu,
    )?;
    let p2d = pack_vae_latents_to_2d(&z)?;
    assert_eq!(p2d.dims(), &[8usize, 64usize]);
    let head = p2d
        .narrow(0usize, 0, 2)?
        .narrow(1usize, 0, 4)?
        .to_vec2::<f32>()?;
    assert_eq!(head[0], vec![0.0, 8.0, 16.0, 24.0]);
    assert_eq!(head[1], vec![1.0, 9.0, 17.0, 25.0]);

    let back = unpack_target_2d_to_5d(&p2d, 2, 4)?;
    assert_eq!(back.dims(), z.dims());
    let av = z.flatten_all()?.to_vec1::<f32>()?;
    let bv = back.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(av, bv, "pack/unpack must be bit-exact inverse");

    let bad = Tensor::zeros(
        (1usize, 32usize, 1usize, 2usize, 4usize),
        DType::F32,
        &Device::Cpu,
    )?;
    assert!(pack_vae_latents_to_2d(&bad).is_err());
    Ok(())
}

#[test]
fn vae_decoded_to_rgb_literal_channel_mapping() -> Result<()> {
    let data = vec![-1.0f32, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let t = Tensor::from_vec(data, (1usize, 4usize, 1usize, 1usize, 2usize), &Device::Cpu)?;
    let img = vae_decoded_to_rgb(&t)?;
    assert_eq!(img.dimensions(), (2, 1));
    assert_eq!(*img.get_pixel(0, 0), Rgb([0u8, 128u8, 255u8]));

    let bad = Tensor::zeros(
        (1usize, 3usize, 1usize, 2usize, 2usize),
        DType::F32,
        &Device::Cpu,
    )?;
    assert!(vae_decoded_to_rgb(&bad).is_err());
    Ok(())
}

#[test]
fn prepare_condition_rgb_list_crop_order_and_aspect_resize() -> Result<()> {
    let tmp = TempDir::new()?;
    let in_p = tmp.path.join("input.png");
    write_rgb_png(&in_p, 64, 64, [10, 20, 30])?;
    let anchor_p = tmp.path.join("anchor.png");
    let mut ag = RgbImage::new(128, 96);
    for (x, _y, p) in ag.enumerate_pixels_mut() {
        let r =
            u8::try_from(x.saturating_mul(2).min(255)).map_err(|_| Error::validation("x u8"))?;
        *p = Rgb([r, 20, 20]);
    }
    ag.save(&anchor_p)
        .map_err(|e| Error::validation(format!("save anchor: {e}")))?;

    let mut spec = sample_frame_spec(&tmp.path)?;
    spec.input_refs = vec![in_p];
    spec.anchor_image = Some(anchor_p.clone());
    spec.anchor_crop = Some((80, 0, 120, 40));
    spec.anchor_source_job_id = Some("frame0".to_string());

    let imgs = prepare_condition_rgb_list(&spec, 65_536)?;
    assert_eq!(imgs.len(), 2, "expected input ref then anchor image");
    assert_eq!(imgs[0].dimensions(), calculate_condition_dims(65_536, 1.0)?);

    let uncropped = load_condition_rgb(&PathBuf::from(anchor_p.as_os_str()), None, 65_536)?;
    let mean_r_exact = |im: &RgbImage| -> f64 {
        let mut sum = 0.0f64;
        for p in im.pixels() {
            sum += f64::from(p[0]);
        }
        let n = f64::from(im.width()) * f64::from(im.height());
        sum / n
    };
    assert!(
        mean_r_exact(&imgs[1]) > mean_r_exact(&uncropped) + 20.0,
        "cropped right-side anchor mean R {} must exceed uncropped {}",
        mean_r_exact(&imgs[1]),
        mean_r_exact(&uncropped)
    );
    Ok(())
}

#[test]
fn default_engine_config_bounds_condition_ref_latent_budget() -> Result<()> {
    let cfg = Qwen21EngineConfig::default();
    assert!(
        cfg.target_area >= TE_MIN_PIXELS && cfg.target_area <= TE_MAX_PIXELS,
        "default target_area {} outside TE smart_resize bounds [{TE_MIN_PIXELS}, {TE_MAX_PIXELS}]",
        cfg.target_area
    );
    assert_eq!(
        calculate_condition_dims(cfg.target_area, 1.0)?,
        (512, 512),
        "default square condition must resize to 512x512"
    );
    assert_eq!(
        calculate_condition_dims(cfg.target_area, 0.8)?,
        (448, 576),
        "default 4:5 condition must resize to 448x576"
    );
    for ratio in [1.0_f64, 0.8, 1.25, 16.0 / 9.0, 9.0 / 16.0] {
        let (w, h) = calculate_condition_dims(cfg.target_area, ratio)?;
        assert_eq!(
            (w % 32, h % 32),
            (0, 0),
            "condition dims must stay 32-multiples"
        );
        let hl = u64::from(h / 16);
        let wl = u64::from(w / 16);
        assert_eq!((hl % 2, wl % 2), (0, 0), "latent grids must be even");
        let lat_tokens = hl
            .checked_mul(wl)
            .ok_or_else(|| Error::validation("lat_tokens overflow"))?;
        assert!(
            lat_tokens <= 1_536,
            "default condition latent token budget exceeded: {lat_tokens} > 1536 (ratio {ratio})"
        );
        assert_eq!(
            lat_tokens % 4,
            0,
            "VAE latent tokens divisible by 4 for VLM slots"
        );
    }
    Ok(())
}
