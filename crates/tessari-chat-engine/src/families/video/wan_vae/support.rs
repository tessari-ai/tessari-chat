//! Shared test-only builders, independent parameter spec and fixture readers for `wan_vae`.

use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use serde_json::Value;

use super::config::WanVaeConfig;
use super::model::WanVae;
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::test_support::write_safetensors_raw;

pub(super) const REAL_VAE_ST: &str =
    "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/vae/wan_2.1_vae.safetensors";

pub(super) struct TempDir(pub(super) PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn make_temp_dir() -> Result<TempDir> {
    let p = std::env::temp_dir().join(format!("tessari-wan-vae-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&p)?;
    Ok(TempDir(p))
}

fn add_c3(out: &mut Vec<(String, Vec<usize>)>, prefix: &str, i: usize, o: usize, kt: usize) {
    let kh = if kt == 3 { 3 } else { 1 };
    out.push((format!("{prefix}.weight"), vec![o, i, kt, kh, kh]));
    out.push((format!("{prefix}.bias"), vec![o]));
}

fn add_c2(out: &mut Vec<(String, Vec<usize>)>, prefix: &str, i: usize, o: usize) {
    out.push((format!("{prefix}.weight"), vec![o, i, 1, 1]));
    out.push((format!("{prefix}.bias"), vec![o]));
}

fn add_c2_k3(out: &mut Vec<(String, Vec<usize>)>, prefix: &str, i: usize, o: usize) {
    out.push((format!("{prefix}.weight"), vec![o, i, 3, 3]));
    out.push((format!("{prefix}.bias"), vec![o]));
}

fn add_resb(out: &mut Vec<(String, Vec<usize>)>, prefix: &str, i: usize, o: usize) {
    out.push((format!("{prefix}.residual.0.gamma"), vec![i, 1, 1, 1]));
    add_c3(out, &format!("{prefix}.residual.2"), i, o, 3);
    out.push((format!("{prefix}.residual.3.gamma"), vec![o, 1, 1, 1]));
    add_c3(out, &format!("{prefix}.residual.6"), o, o, 3);
    if i != o {
        add_c3(out, &format!("{prefix}.shortcut"), i, o, 1);
    }
}

fn add_attn(out: &mut Vec<(String, Vec<usize>)>, prefix: &str, d: usize) {
    out.push((format!("{prefix}.norm.gamma"), vec![d, 1, 1]));
    add_c2(out, &format!("{prefix}.to_qkv"), d, d * 3);
    add_c2(out, &format!("{prefix}.proj"), d, d);
}

fn add_resample(
    out: &mut Vec<(String, Vec<usize>)>,
    prefix: &str,
    d: usize,
    down: bool,
    temporal: bool,
) {
    if down {
        add_c2_k3(out, &format!("{prefix}.resample.1"), d, d);
        if temporal {
            out.push((format!("{prefix}.time_conv.weight"), vec![d, d, 3, 1, 1]));
            out.push((format!("{prefix}.time_conv.bias"), vec![d]));
        }
    } else {
        add_c2_k3(out, &format!("{prefix}.resample.1"), d, d / 2);
        if temporal {
            out.push((
                format!("{prefix}.time_conv.weight"),
                vec![d * 2, d, 3, 1, 1],
            ));
            out.push((format!("{prefix}.time_conv.bias"), vec![d * 2]));
        }
    }
}

pub(super) fn independent_param_spec(cfg: &WanVaeConfig) -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::new();
    let dm = cfg.dim_mult;
    let m = cfg.dim;
    let ed = [m, m * dm[0], m * dm[1], m * dm[2], m * dm[3]];
    add_c3(&mut out, "encoder.conv1", cfg.image_channels, ed[0], 3);
    let mut idx = 0usize;
    for i in 0..4 {
        let mut in_d = ed[i];
        let out_d = ed[i + 1];
        for _ in 0..cfg.num_res_blocks {
            add_resb(&mut out, &format!("encoder.downsamples.{idx}"), in_d, out_d);
            in_d = out_d;
            idx += 1;
        }
        if i < 3 {
            add_resample(
                &mut out,
                &format!("encoder.downsamples.{idx}"),
                out_d,
                true,
                cfg.temperal_downsample[i],
            );
            idx += 1;
        }
    }
    add_resb(&mut out, "encoder.middle.0", ed[4], ed[4]);
    add_attn(&mut out, "encoder.middle.1", ed[4]);
    add_resb(&mut out, "encoder.middle.2", ed[4], ed[4]);
    out.push(("encoder.head.0.gamma".to_string(), vec![ed[4], 1, 1, 1]));
    add_c3(&mut out, "encoder.head.2", ed[4], cfg.z_dim * 2, 3);
    add_c3(&mut out, "conv1", cfg.z_dim * 2, cfg.z_dim * 2, 1);
    add_c3(&mut out, "conv2", cfg.z_dim, cfg.z_dim, 1);

    let dd = [m * dm[3], m * dm[3], m * dm[2], m * dm[1], m * dm[0]];
    add_c3(&mut out, "decoder.conv1", cfg.z_dim, dd[0], 3);
    add_resb(&mut out, "decoder.middle.0", dd[0], dd[0]);
    add_attn(&mut out, "decoder.middle.1", dd[0]);
    add_resb(&mut out, "decoder.middle.2", dd[0], dd[0]);
    let t_ups = cfg.temperal_upsample();
    let mut uidx = 0usize;
    for i in 0..4 {
        let mut in_d = if i >= 1 { dd[i] / 2 } else { dd[i] };
        let out_d = dd[i + 1];
        for _ in 0..(cfg.num_res_blocks + 1) {
            add_resb(&mut out, &format!("decoder.upsamples.{uidx}"), in_d, out_d);
            in_d = out_d;
            uidx += 1;
        }
        if i < 3 {
            add_resample(
                &mut out,
                &format!("decoder.upsamples.{uidx}"),
                out_d,
                false,
                t_ups[i],
            );
            uidx += 1;
        }
    }
    out.push(("decoder.head.0.gamma".to_string(), vec![dd[4], 1, 1, 1]));
    add_c3(&mut out, "decoder.head.2", dd[4], cfg.conv_out_channels, 3);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

pub(super) fn write_synthetic_vae_file(
    dir: &Path,
    cfg: &WanVaeConfig,
    omit_key: Option<&str>,
    extra_key: bool,
) -> Result<PathBuf> {
    let mut spec = independent_param_spec(cfg);
    if extra_key {
        spec.push(("unexpected_extra.weight".to_string(), vec![1usize]));
    }
    let mut entries: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    for (k, shape) in spec {
        if omit_key == Some(k.as_str()) {
            continue;
        }
        let n: usize = shape.iter().product();
        let bytes: Vec<u8> = if k.ends_with(".gamma") {
            (0..n)
                .flat_map(|_| half::bf16::from_f32(1.0).to_le_bytes())
                .collect()
        } else if k.ends_with(".bias") {
            (0..n)
                .flat_map(|_| half::bf16::from_f32(0.0).to_le_bytes())
                .collect()
        } else {
            (0..n)
                .flat_map(|i| {
                    let v = (f32::from(u8::try_from(i % 13).unwrap_or(0)) - 6.0) * 0.03;
                    half::bf16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        entries.push((k, "BF16", shape, bytes));
    }
    let p = dir.join("synthetic_vae.safetensors");
    write_safetensors_raw(&p, &entries, None, None);
    Ok(p)
}

pub(super) fn tiny_model() -> Result<WanVae> {
    let tmp = make_temp_dir()?;
    let p = write_synthetic_vae_file(&tmp.0, &WanVaeConfig::tiny(), None, false)?;
    let source = SafetensorsSource::open(&p)?;
    WanVae::load(&source, WanVaeConfig::tiny(), Device::Cpu)
}

pub(super) fn fx_f32(man: &str, bin: &[u8], key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let doc: Value =
        serde_json::from_str(man).map_err(|e| Error::validation(format!("fixture json: {e}")))?;
    let entry = &doc["tensors"][key];
    let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone())
        .map_err(|e| Error::validation(format!("fixture shape: {e}")))?;
    let off = usize::try_from(entry["float_offset"].as_u64().unwrap_or(0))
        .map_err(|_| Error::validation("off"))?;
    let cnt = usize::try_from(entry["float_count"].as_u64().unwrap_or(0))
        .map_err(|_| Error::validation("cnt"))?;
    let b0 = off
        .checked_mul(4)
        .ok_or_else(|| Error::validation("off*4"))?;
    let b1 = cnt
        .checked_mul(4)
        .and_then(|v| b0.checked_add(v))
        .ok_or_else(|| Error::validation("b1"))?;
    let slice = bin
        .get(b0..b1)
        .ok_or_else(|| Error::validation("fixture slice oob"))?;
    let vals = slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect::<Vec<f32>>();
    Ok((shape, vals))
}

pub(super) fn t_f32(vals: Vec<f32>, shape: &[usize], dev: &Device) -> Result<Tensor> {
    Ok(Tensor::from_vec(vals, shape.to_vec(), dev)?)
}

pub(super) fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
    let av = a
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bv = b
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if av.len() != bv.len() || av.is_empty() {
        return Err(Error::validation(format!(
            "max_abs_diff length mismatch {} vs {}",
            av.len(),
            bv.len()
        )));
    }
    let mut m = 0.0f64;
    for (&x, &y) in av.iter().zip(bv.iter()) {
        m = m.max(f64::from((x - y).abs()));
    }
    Ok(m)
}
