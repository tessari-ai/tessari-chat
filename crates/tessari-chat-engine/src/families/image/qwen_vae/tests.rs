//! VAE key bijection, strict tracker and explicit real-weight encode/decode roundtrip tests.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use super::model::Qwen21Vae;
use super::weights::expected_vae_keys;
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::StrictLoadTracker;

fn f64_of(n: usize) -> Result<f64> {
    n.to_f64()
        .ok_or_else(|| Error::validation("usize to f64 overflow"))
}

#[test]
fn vae_expected_keys_bijection_over_238_real_key_shapes() -> Result<()> {
    let map: BTreeMap<String, Vec<usize>> =
        serde_json::from_str(include_str!("fixtures/vae_key_shapes.json"))
            .map_err(|e| Error::validation(format!("vae_key_shapes parse failed: {e}")))?;
    assert_eq!(map.len(), 238, "fixture must hold 238 real keys");
    let fixture_keys: BTreeSet<String> = map.keys().cloned().collect();
    let expected = expected_vae_keys();
    assert_eq!(
        expected.len(),
        238,
        "derived expected key count must be 238"
    );
    assert_eq!(
        expected, fixture_keys,
        "expected VAE keys must match all 238 real file keys with 0 missing/0 unmapped"
    );

    for s in 0..5 {
        let down_res3 = format!("encoder.downsamples.{s}.downsamples.2.resample.1.weight");
        assert_eq!(
            expected.contains(&down_res3),
            s < 4,
            "encoder downsampler presence s={s}"
        );
        for m in 0..3 {
            let dec_r = format!("decoder.upsamples.{s}.upsamples.{m}.residual.2.weight");
            assert!(
                expected.contains(&dec_r),
                "decoder resnet m={m} stage s={s}"
            );
        }
        let up_res3 = format!("decoder.upsamples.{s}.upsamples.3.resample.1.weight");
        assert_eq!(
            expected.contains(&up_res3),
            s < 4,
            "decoder upsampler presence s={s}"
        );
    }
    assert_eq!(map.get("encoder.conv1.weight"), Some(&vec![96, 4, 1, 3, 3]));
    assert_eq!(
        map.get("decoder.conv1.weight"),
        Some(&vec![1152, 64, 1, 3, 3])
    );
    assert_eq!(map.get("conv1.weight"), Some(&vec![128, 128, 1, 1, 1]));
    assert_eq!(map.get("conv2.weight"), Some(&vec![64, 64, 1, 1, 1]));
    Ok(())
}

#[test]
fn vae_strict_load_tracker_rejects_missing_and_orphan_keys() -> Result<()> {
    let expected = expected_vae_keys();
    let mut clean = StrictLoadTracker::new(expected.clone(), expected.clone());
    for k in &expected {
        clean.record_loaded(k)?;
    }
    clean.finish(&[])?;

    let missing_key = "conv1.bias";
    let mut miss = StrictLoadTracker::new(expected.clone(), expected.clone());
    for k in &expected {
        if k != missing_key {
            miss.record_loaded(k)?;
        }
    }
    match miss.finish(&[]) {
        Err(e) => assert!(
            e.to_string().contains(missing_key) && e.to_string().contains("missing"),
            "missing-key error must name {missing_key}: {e}"
        ),
        Ok(()) => return Err(Error::conflict("tracker accepted missing conv1.bias")),
    }

    let mut src_extra = expected.clone();
    src_extra.insert("extra_orphan.weight".to_string());
    let mut extra = StrictLoadTracker::new(expected.clone(), src_extra);
    for k in &expected {
        extra.record_loaded(k)?;
    }
    match extra.finish(&[]) {
        Err(e) => assert!(
            e.to_string().contains("extra_orphan.weight"),
            "unused-key error must name extra_orphan.weight: {e}"
        ),
        Ok(()) => return Err(Error::conflict("tracker accepted orphan source key")),
    }
    Ok(())
}

fn build_structured_rgba_256() -> Result<Tensor> {
    let side = 256usize;
    let mut data = Vec::with_capacity(4 * side * side);
    for ch in 0..4usize {
        for y in 0..side {
            for x in 0..side {
                let v = if ch == 3 {
                    1.0f32
                } else {
                    let xf = x.to_f32().ok_or_else(|| Error::validation("x to f32"))? / 255.0;
                    let yf = y.to_f32().ok_or_else(|| Error::validation("y to f32"))? / 255.0;
                    match ch {
                        0 => (0.35 + 0.5 * xf + 0.1 * (yf * std::f32::consts::TAU).sin())
                            .clamp(0.0, 1.0),
                        1 => (0.45 + 0.4 * yf - 0.12 * (xf * (2.0 * std::f32::consts::TAU)).cos())
                            .clamp(0.0, 1.0),
                        _ => (0.30
                            + 0.3 * (xf + yf)
                            + 0.15 * (xf * yf * (4.0 * std::f32::consts::TAU)).sin())
                        .clamp(0.0, 1.0),
                    }
                };
                data.push(v);
            }
        }
    }
    Ok(Tensor::from_vec(
        data,
        (1usize, 4usize, side, side),
        &Device::Cpu,
    )?)
}

#[test]
#[ignore = "loads real local VAE 238 keys; run explicitly with --ignored --exact"]
fn real_vae_encode_decode_roundtrip() -> Result<()> {
    let home = std::env::var("HOME").map_err(|_| Error::validation("HOME env not set"))?;
    let path = PathBuf::from(home).join(
        ".tessari.ai/tessari-chat/models/media/photo/vae/qwen_image_2.1_vae_bf16.safetensors",
    );
    let source = SafetensorsSource::open(&path)?;
    let device = match crate::metal_device(0) {
        Ok(d) => d,
        Err(_) => Device::Cpu,
    };
    let vae = Qwen21Vae::load_strict(&source, &device)?;
    assert_eq!(
        vae.loaded_key_count(),
        238,
        "strict VAE load must hold 238 keys"
    );

    let rgba_cpu = build_structured_rgba_256()?;
    let rgba = rgba_cpu.to_device(&device)?;
    let z = vae.encode_mu_rgba(&rgba)?;
    assert_eq!(z.dims(), &[1, 64, 1, 16, 16], "encoded normalized mu dims");
    let dec = vae.decode_latents(&z)?;
    assert_eq!(dec.dims(), &[1, 4, 1, 256, 256], "decoded dims");

    let orig_rgb = rgba_cpu
        .narrow(1usize, 0, 3)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let dec_rgb: Vec<f32> = dec
        .to_device(&Device::Cpu)?
        .narrow(1usize, 0, 3)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(|v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
        .collect();
    assert!(dec_rgb.iter().all(|v| v.is_finite()));
    let mut sum_err = 0.0f64;
    let mut sum_o = 0.0f64;
    let mut sum_d = 0.0f64;
    let n = f64_of(orig_rgb.len())?;
    for (&o, &d) in orig_rgb.iter().zip(dec_rgb.iter()) {
        sum_err += f64::from((o - d).abs());
        sum_o += f64::from(o);
        sum_d += f64::from(d);
    }
    let mean_abs_err = sum_err / n;
    let mo = sum_o / n;
    let md = sum_d / n;
    let mut vo = 0.0f64;
    let mut vd = 0.0f64;
    for (&o, &d) in orig_rgb.iter().zip(dec_rgb.iter()) {
        vo += (f64::from(o) - mo).powi(2);
        vd += (f64::from(d) - md).powi(2);
    }
    let so = (vo / n).sqrt();
    let sd = (vd / n).sqrt();
    let ratio = sd / so;
    println!(
        "VAE_ROUNDTRIP mean_abs_err={mean_abs_err:.6} stddev_ratio={ratio:.6} orig_std={so:.6} dec_std={sd:.6} device={device:?}"
    );
    assert!(
        mean_abs_err < 0.15,
        "mean abs RGB error {mean_abs_err} >= 0.15"
    );
    assert!(
        (0.6..=1.4).contains(&ratio),
        "stddev ratio {ratio} outside [0.6, 1.4]"
    );
    Ok(())
}
