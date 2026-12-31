//! Shared test-only tiny DiT builders and fixture helpers for `wan`.

use std::fs;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};

use super::blocks::BlockWeights;
use super::config::WanDitConfig;
use super::dit::{TopWeights, WanDit};
use crate::error::{Error, Result};
use crate::ops::{LinearKind, LinearLayer};

pub(super) const REAL_T2V_GGUF: &str =
    "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/diffusion_models/wan2.1-t2v-14b-Q4_K_M.gguf";
pub(super) const REAL_VACE_GGUF: &str =
    "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/diffusion_models/Wan2.1_14B_VACE-Q4_K_M.gguf";
pub(super) const REAL_LORA_ST: &str =
    "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/loras/FastWan_T2V_14B_480p_lora_rank_64_bf16.safetensors";

pub(super) struct TempDir(pub(super) PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn make_temp_dir() -> Result<TempDir> {
    let p = std::env::temp_dir().join(format!("tessari-wan-dit-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&p)?;
    Ok(TempDir(p))
}

pub(super) trait IntoTShape {
    fn into_tshape(self) -> candle_core::Shape;
}
impl IntoTShape for Vec<usize> {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(self)
    }
}
impl IntoTShape for &[usize] {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(self.to_vec())
    }
}
impl IntoTShape for &Vec<usize> {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(self.clone())
    }
}
impl<const N: usize> IntoTShape for &[usize; N] {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(self.to_vec())
    }
}
impl IntoTShape for usize {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(self)
    }
}
impl IntoTShape for (usize, usize) {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(vec![self.0, self.1])
    }
}
impl IntoTShape for (usize, usize, usize) {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(vec![self.0, self.1, self.2])
    }
}
impl IntoTShape for (usize, usize, usize, usize) {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(vec![self.0, self.1, self.2, self.3])
    }
}
impl IntoTShape for (usize, usize, usize, usize, usize) {
    fn into_tshape(self) -> candle_core::Shape {
        candle_core::Shape::from(vec![self.0, self.1, self.2, self.3, self.4])
    }
}

pub(super) fn t_f32<S: IntoTShape>(vals: Vec<f32>, shape: S, dev: &Device) -> Result<Tensor> {
    Ok(Tensor::from_vec(vals, shape.into_tshape(), dev)?)
}

pub(super) fn fx_f32(man: &str, bin: &[u8], key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let doc: serde_json::Value = serde_json::from_str(man)
        .map_err(|e| Error::validation(format!("dit fixture json: {e}")))?;
    let entry = &doc["tensors"][key];
    let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone())
        .map_err(|e| Error::validation(format!("dit fixture shape: {e}")))?;
    let off = usize::try_from(entry["float_offset"].as_u64().unwrap_or(0))
        .map_err(|_| Error::validation("float_offset"))?;
    let cnt = usize::try_from(entry["float_count"].as_u64().unwrap_or(0))
        .map_err(|_| Error::validation("float_count"))?;
    let b0 = off
        .checked_mul(4)
        .ok_or_else(|| Error::validation("off*4"))?;
    let b1 = cnt
        .checked_mul(4)
        .and_then(|v| b0.checked_add(v))
        .ok_or_else(|| Error::validation("b1"))?;
    let slice = bin
        .get(b0..b1)
        .ok_or_else(|| Error::validation("fixture byte range out of bounds"))?;
    let vals = slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect::<Vec<f32>>();
    Ok((shape, vals))
}

pub(super) fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
    let av = to_flat(a)?;
    let bv = to_flat(b)?;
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

pub(super) fn mean_abs_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
    let av = to_flat(a)?;
    let bv = to_flat(b)?;
    if av.len() != bv.len() || av.is_empty() {
        return Err(Error::validation("mean_abs_diff length mismatch"));
    }
    let mut s = 0.0f64;
    for (&x, &y) in av.iter().zip(bv.iter()) {
        s += f64::from((x - y).abs());
    }
    Ok(s / av.len() as f64)
}

fn to_flat(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

fn lin_f32(in_c: usize, out_c: usize, salt: u32, dev: &Device) -> Result<LinearLayer> {
    let n = out_c * in_c;
    let vals: Vec<f32> = (0..n)
        .map(|i| ((i as u32 + salt).wrapping_mul(37) % 41) as f32 * 0.004 - 0.08)
        .collect();
    let w = t_f32(vals, &[out_c, in_c], dev)?;
    let b = t_f32(vec![0.01f32 * (salt as f32 % 5.0); out_c], &[out_c], dev)?;
    Ok(LinearLayer {
        kind: LinearKind::Dense {
            weight: w,
            bias: None,
        },
        adapters: Vec::new(),
        bias: Some(b),
        bias_diff: None,
    })
}

fn vec_t(n: usize, val: f32, dev: &Device) -> Result<Tensor> {
    t_f32(vec![val; n], &[n], dev)
}

pub(super) fn tiny_block(salt: u32, cfg: &WanDitConfig, dev: &Device) -> Result<BlockWeights> {
    let d = cfg.dim;
    Ok(BlockWeights {
        sa_q: lin_f32(d, d, salt + 1, dev)?,
        sa_k: lin_f32(d, d, salt + 2, dev)?,
        sa_v: lin_f32(d, d, salt + 3, dev)?,
        sa_o: lin_f32(d, d, salt + 4, dev)?,
        sa_nq: vec_t(d, 1.0, dev)?,
        sa_nk: vec_t(d, 1.0, dev)?,
        sa_nq_diff: None,
        sa_nk_diff: None,
        ca_q: lin_f32(d, d, salt + 5, dev)?,
        ca_k: lin_f32(d, d, salt + 6, dev)?,
        ca_v: lin_f32(d, d, salt + 7, dev)?,
        ca_o: lin_f32(d, d, salt + 8, dev)?,
        ca_nq: vec_t(d, 1.0, dev)?,
        ca_nk: vec_t(d, 1.0, dev)?,
        ca_nq_diff: None,
        ca_nk_diff: None,
        ffn0: lin_f32(d, cfg.ffn_dim, salt + 9, dev)?,
        ffn2: lin_f32(cfg.ffn_dim, d, salt + 10, dev)?,
        norm3_w: Some(vec_t(d, 1.0, dev)?),
        norm3_b: Some(vec_t(d, 0.0, dev)?),
        norm3_w_diff: None,
        norm3_b_diff: None,
        modulation: t_f32(vec![0.03f32; 6 * d], &[1, 6, d], dev)?,
    })
}

pub(super) fn tiny_top(cfg: &WanDitConfig, dev: &Device) -> Result<TopWeights> {
    let pw = t_f32(
        (0..cfg.dim * cfg.in_dim * 4)
            .map(|i| (i % 23) as f32 * 0.01 - 0.1)
            .collect(),
        &[
            cfg.dim,
            cfg.in_dim,
            cfg.patch_size[0],
            cfg.patch_size[1],
            cfg.patch_size[2],
        ],
        dev,
    )?;
    Ok(TopWeights {
        patch_w: pw,
        patch_b: vec_t(cfg.dim, 0.01, dev)?,
        te0: lin_f32(cfg.text_dim, cfg.dim, 101, dev)?,
        te2: lin_f32(cfg.dim, cfg.dim, 102, dev)?,
        ti0: lin_f32(cfg.freq_dim, cfg.dim, 103, dev)?,
        ti2: lin_f32(cfg.dim, cfg.dim, 104, dev)?,
        tp1: lin_f32(cfg.dim, cfg.dim * 6, 105, dev)?,
        head_modulation: t_f32(vec![0.02f32; 2 * cfg.dim], &[1, 2, cfg.dim], dev)?,
        head_linear: lin_f32(cfg.dim, cfg.out_dim * 4, 106, dev)?,
    })
}

pub(super) fn tiny_wan_dit() -> Result<WanDit> {
    let cfg = WanDitConfig::tiny();
    let dev = Device::Cpu;
    let b0 = tiny_block(10, &cfg, &dev)?;
    let b1 = tiny_block(50, &cfg, &dev)?;
    let top = tiny_top(&cfg, &dev)?;
    WanDit::from_parts(cfg, dev, vec![b0, b1], top, 1.0)
}
