//! Quantization metadata JSON config and INT8 weight/activation quantization math.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::weights::common::weights_err;

use super::hadamard::{hadamard_normalized, validate_group_size};

/// Typed quantization JSON configuration stored in U8 metadata tensors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComfyQuantConfig {
    /// Quant format identifier (`"int8_tensorwise"`).
    pub format: String,
    #[serde(default)]
    /// Whether Hadamard rotation is applied (`None` treated as `false`).
    pub convrot: Option<bool>,
    #[serde(default)]
    /// Hadamard group size in `{1, 4, 16, 64, 256}` (default 256 when `convrot` is `true`).
    pub convrot_groupsize: Option<usize>,
}

/// Parse and validate quantization metadata JSON (`format` must be `int8_tensorwise`).
pub fn parse_comfy_quant(json_bytes: &[u8]) -> Result<ComfyQuantConfig> {
    let cfg: ComfyQuantConfig = serde_json::from_slice(json_bytes)
        .map_err(|e| weights_err(format!("invalid comfy_quant JSON: {e}")))?;
    if cfg.format != "int8_tensorwise" {
        return Err(weights_err(format!(
            "unsupported comfy_quant format '{}', expected int8_tensorwise",
            cfg.format
        )));
    }
    Ok(cfg)
}

pub(super) fn dequantize_signed_rows(
    q_bytes: &[u8],
    row_scales: &[f32],
    out_features: usize,
    in_features: usize,
    out_dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    if out_features == 0 || in_features == 0 {
        return Err(weights_err("int8 weight dimensions must be positive"));
    }
    let expected = out_features
        .checked_mul(in_features)
        .ok_or_else(|| weights_err("int8 weight size overflow"))?;
    if q_bytes.len() != expected {
        return Err(weights_err(format!(
            "int8 weight length {} != expected {expected}",
            q_bytes.len()
        )));
    }
    if row_scales.len() != out_features {
        return Err(weights_err(format!(
            "row scale count {} != out_features {out_features}",
            row_scales.len()
        )));
    }

    if matches!(device, Device::Metal(_)) {
        // Dequantize on the Metal GPU from compact U8 upload (avoids CPU scalar loop + 4x F32 upload).
        // Two's complement byte u in 0..=255 maps to signed value u - 256*floor(u/128) exactly in F32.
        let out = {
            let q_u8 =
                Tensor::from_vec(q_bytes.to_vec(), (out_features, in_features), &Device::Cpu)?
                    .to_device(device)?;
            let u_f = q_u8.to_dtype(DType::F32)?;
            let hi = u_f.affine(1.0 / 128.0, 0.0)?.floor()?;
            let signed = u_f.broadcast_add(&hi.affine(-256.0, 0.0)?)?;
            let scales = Tensor::from_vec(row_scales.to_vec(), (out_features, 1), &Device::Cpu)?
                .to_device(device)?;
            signed.broadcast_mul(&scales)?.to_dtype(out_dtype)?
        };
        // Synchronize GPU and sweep candle's cached Metal buffers (only `out` stays strongly held).
        device.synchronize()?;
        return Ok(out);
    }

    let mut vals = Vec::with_capacity(expected);
    for (row, &s) in q_bytes.chunks(in_features).zip(row_scales.iter()) {
        for &b in row {
            vals.push(f32::from(i8::from_le_bytes([b])) * s);
        }
    }
    let t = Tensor::from_vec(vals, (out_features, in_features), &Device::Cpu)?
        .to_device(device)?
        .to_dtype(out_dtype)?;
    Ok(t)
}

/// Dequantize I8 row-quantized weight matrix `Q_w * s_w` into a 2D tensor `[out, in]` on target device.
pub fn dequantize_int8_weight_rows(
    q_bytes: &[u8],
    row_scales: &[f32],
    out_features: usize,
    in_features: usize,
    out_dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    dequantize_signed_rows(
        q_bytes,
        row_scales,
        out_features,
        in_features,
        out_dtype,
        device,
    )
}

fn rotate_rows_f32(row: &[f32], group_size: usize, h_cols: &[Vec<f32>]) -> Vec<f32> {
    let mut out = vec![0.0f32; row.len()];
    for (in_grp, out_grp) in row.chunks(group_size).zip(out.chunks_mut(group_size)) {
        for (slot, col) in out_grp.iter_mut().zip(h_cols.iter()) {
            *slot = col.iter().zip(in_grp.iter()).map(|(hc, iv)| hc * iv).sum();
        }
    }
    out
}

/// Rotate groups (optional) and quantize activation rows to I8 with per-row scales.
pub fn quantize_activation_rows(
    x: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    convrot_enabled: bool,
) -> Result<(Vec<i8>, Vec<f32>)> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| weights_err("activation size overflow"))?;
    if x.len() != expected || cols == 0 {
        return Err(weights_err("activation length mismatch or zero columns"));
    }
    let h_owned: Vec<f32> = if convrot_enabled {
        validate_group_size(group_size, cols)?;
        hadamard_normalized(group_size)?
    } else {
        Vec::new()
    };
    let h_cols: Vec<Vec<f32>> = if convrot_enabled {
        (0..group_size)
            .map(|j| {
                h_owned
                    .iter()
                    .skip(j)
                    .step_by(group_size)
                    .copied()
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut q_out = Vec::with_capacity(expected);
    let mut s_out = Vec::with_capacity(rows);
    for row in x.chunks(cols) {
        let rotated;
        let vals: &[f32] = if convrot_enabled {
            rotated = rotate_rows_f32(row, group_size, &h_cols);
            &rotated
        } else {
            row
        };
        let max_abs = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        s_out.push(s);
        for &v in vals {
            let qf = (v / s).round().clamp(-127.0, 127.0);
            let qi = qf
                .to_i8()
                .ok_or_else(|| weights_err("int8 activation conversion failed"))?;
            q_out.push(qi);
        }
    }
    Ok((q_out, s_out))
}

/// Exact integer accumulation `Y[r, o] = sum_i(Q_x[r, i] * Q_w[o, i]) * s_x[r] * s_w[o]`.
pub fn int8_matmul_rowwise(
    q_x: &[i8],
    q_w: &[i8],
    sx: &[f32],
    sw: &[f32],
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>> {
    let x_need = rows
        .checked_mul(in_features)
        .ok_or_else(|| weights_err("int8 x size overflow"))?;
    let w_need = out_features
        .checked_mul(in_features)
        .ok_or_else(|| weights_err("int8 w size overflow"))?;
    if q_x.len() != x_need || q_w.len() != w_need || sx.len() != rows || sw.len() != out_features {
        return Err(weights_err("int8 matmul input/scale lengths mismatch"));
    }
    if in_features == 0 {
        return Err(weights_err("int8 matmul in_features zero"));
    }
    let out_need = rows
        .checked_mul(out_features)
        .ok_or_else(|| weights_err("int8 out size overflow"))?;
    let mut out = Vec::with_capacity(out_need);
    for (x_row, &s_x) in q_x.chunks(in_features).zip(sx.iter()) {
        for (w_row, &s_w) in q_w.chunks(in_features).zip(sw.iter()) {
            let mut acc: i64 = 0;
            for (&a, &b) in x_row.iter().zip(w_row.iter()) {
                let prod = i64::from(a)
                    .checked_mul(i64::from(b))
                    .ok_or_else(|| weights_err("int8 product overflow"))?;
                acc = acc
                    .checked_add(prod)
                    .ok_or_else(|| weights_err("i32 accumulation overflow"))?;
            }
            let acc_f = acc
                .to_f32()
                .ok_or_else(|| weights_err("accumulator f32 conversion failed"))?;
            out.push(acc_f * s_x * s_w);
        }
    }
    Ok(out)
}
