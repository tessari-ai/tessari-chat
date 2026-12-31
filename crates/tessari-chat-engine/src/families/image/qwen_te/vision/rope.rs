//! Vision `pos_embed` bilinear interpolation and 2D rotary flat frequencies (merge-block order).

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

fn to_f64(v: usize) -> Result<f64> {
    v.to_f64().ok_or_else(|| Error::validation("usize to f64"))
}

fn to_f32(v: f64) -> Result<f32> {
    v.to_f32()
        .ok_or_else(|| Error::validation("f64 to f32 overflow"))
}

fn cmul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::validation("coord multiplication overflow"))
}

/// Enumerate `(row_i, col_i)` patch coordinates in HF merge-block order `(t, gh_blk, gw_blk, mh, mw)`.
fn patch_coords(grid_thw: &[[u32; 3]], merge_size: usize) -> Result<Vec<(usize, usize)>> {
    if merge_size == 0 {
        return Err(Error::validation("spatial merge_size must be positive"));
    }
    let m_u = u32::try_from(merge_size).map_err(|_| Error::validation("merge u32"))?;
    let mut coords = Vec::new();
    for g in grid_thw {
        let [t, h, w] = *g;
        if h == 0 || w == 0 || !h.is_multiple_of(m_u) || !w.is_multiple_of(m_u) {
            return Err(Error::validation(format!(
                "grid {g:?} h/w must be positive multiples of merge_size {merge_size}"
            )));
        }
        let (t_u, h_u, w_u) = (
            usize::try_from(t).map_err(|_| Error::validation("t usize"))?,
            usize::try_from(h).map_err(|_| Error::validation("h usize"))?,
            usize::try_from(w).map_err(|_| Error::validation("w usize"))?,
        );
        for _ti in 0..t_u {
            for gh_blk in 0..(h_u / merge_size) {
                for gw_blk in 0..(w_u / merge_size) {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let r = cmul(gh_blk, merge_size)?
                                .checked_add(mh)
                                .ok_or_else(|| Error::validation("row coord overflow"))?;
                            let c = cmul(gw_blk, merge_size)?
                                .checked_add(mw)
                                .ok_or_else(|| Error::validation("col coord overflow"))?;
                            coords.push((r, c));
                        }
                    }
                }
            }
        }
    }
    Ok(coords)
}

/// Precompute `(lo, hi, delta_f32)` linspace interpolation triples for `n` positions over `side` points.
fn axis_interp(n: usize, side: usize) -> Result<Vec<(usize, usize, f32)>> {
    if n == 0 || side == 0 {
        return Err(Error::validation("axis_interp zero length"));
    }
    let max_idx = to_f64(side - 1)?;
    let denom = to_f64(n - 1)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let pos = if n > 1 {
            (to_f64(i)? * max_idx) / denom
        } else {
            0.0
        };
        let pos_f32 = to_f32(pos)?;
        let lo_f = pos_f32.floor();
        let lo = lo_f
            .to_usize()
            .ok_or_else(|| Error::validation("lo usize"))?
            .min(side - 1);
        let hi = lo.saturating_add(1).min(side - 1);
        let dh = (pos_f32 - lo_f).max(0.0);
        out.push((lo, hi, dh));
    }
    Ok(out)
}

/// Bilinear `pos_embed` interpolated rows in HF patch order `(t, gh_blk, gw_blk, mh, mw)`.
pub(crate) fn interpolated_pos_embeds(
    pos_table: &Tensor,
    grid_thw: &[[u32; 3]],
    merge_size: usize,
) -> Result<Tensor> {
    if pos_table.rank() != 2 {
        return Err(Error::validation("pos_table must be 2D [N, hidden]"));
    }
    let n_pos = pos_table.dims()[0];
    let hidden = pos_table.dims()[1];
    if n_pos == 0 || hidden == 0 {
        return Err(Error::validation("pos_table dims must be non-empty"));
    }
    let side_f = to_f64(n_pos)?.sqrt();
    let side = side_f
        .round()
        .to_usize()
        .ok_or_else(|| Error::validation("pos table side usize"))?;
    if cmul(side, side)? != n_pos {
        return Err(Error::validation(
            "num_position_embeddings must be a perfect square",
        ));
    }

    let rows_table: Vec<Vec<f32>> = pos_table
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .contiguous()?
        .to_vec2::<f32>()?;
    if rows_table.len() != n_pos {
        return Err(Error::validation("pos_table row count mismatch"));
    }

    let coords = patch_coords(grid_thw, merge_size)?;
    if coords.is_empty() {
        return Tensor::zeros((0usize, hidden), DType::F32, pos_table.device()).map_err(Into::into);
    }

    let mut out_flat: Vec<f32> = Vec::with_capacity(cmul(coords.len(), hidden)?);
    let mut offset = 0usize;
    for g in grid_thw {
        let h_u = usize::try_from(g[1]).map_err(|_| Error::validation("h usize"))?;
        let w_u = usize::try_from(g[2]).map_err(|_| Error::validation("w usize"))?;
        let h_ax = axis_interp(h_u, side)?;
        let w_ax = axis_interp(w_u, side)?;
        let t_u = usize::try_from(g[0]).map_err(|_| Error::validation("t usize"))?;
        let count_img = cmul(cmul(t_u, h_u)?, w_u)?;
        for _ in 0..count_img {
            let (row_i, col_i) = *coords
                .get(offset)
                .ok_or_else(|| Error::validation("coord index out of bounds"))?;
            offset = offset
                .checked_add(1)
                .ok_or_else(|| Error::validation("offset overflow"))?;
            let (hl, hh, dh) = h_ax[row_i];
            let (wl, wh, dw) = w_ax[col_i];
            let one = 1.0f32;
            let w00 = (one - dh) * (one - dw);
            let w01 = (one - dh) * dw;
            let w10 = dh * (one - dw);
            let w11 = dh * dw;
            let i00 = cmul(hl, side)?
                .checked_add(wl)
                .ok_or_else(|| Error::validation("i00"))?;
            let i01 = cmul(hl, side)?
                .checked_add(wh)
                .ok_or_else(|| Error::validation("i01"))?;
            let i10 = cmul(hh, side)?
                .checked_add(wl)
                .ok_or_else(|| Error::validation("i10"))?;
            let i11 = cmul(hh, side)?
                .checked_add(wh)
                .ok_or_else(|| Error::validation("i11"))?;
            let t00 = &rows_table[i00];
            let t01 = &rows_table[i01];
            let t10 = &rows_table[i10];
            let t11 = &rows_table[i11];
            for c in 0..hidden {
                out_flat.push(t00[c] * w00 + t01[c] * w01 + t10[c] * w10 + t11[c] * w11);
            }
        }
    }
    Ok(
        Tensor::from_vec(out_flat, (coords.len(), hidden), &Device::Cpu)?
            .to_device(pos_table.device())?,
    )
}

/// Per-token flat rotary frequencies `[total_patches, head_dim/2]` (`[row_freqs..., col_freqs...]`).
pub(crate) fn vision_rotary_flat(
    grid_thw: &[[u32; 3]],
    merge_size: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<Tensor> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) || !theta.is_finite() || theta <= 0.0 {
        return Err(Error::validation(
            "vision head_dim must be positive multiple of 4 and theta > 0",
        ));
    }
    let dim_arg = head_dim / 2;
    let freq_count = head_dim / 4;
    let dim_arg_f = to_f64(dim_arg)?;
    let mut inv_freq = Vec::with_capacity(freq_count);
    for k in 0..freq_count {
        let kf = to_f64(k)?;
        inv_freq.push(to_f32(1.0 / theta.powf(2.0 * kf / dim_arg_f))?);
    }

    let coords = patch_coords(grid_thw, merge_size)?;
    let half = head_dim / 2;
    if coords.is_empty() {
        return Tensor::zeros((0usize, half), DType::F32, device).map_err(Into::into);
    }
    let mut flat = Vec::with_capacity(cmul(coords.len(), half)?);
    for (r, c) in &coords {
        let rf = to_f32(to_f64(*r)?)?;
        let cf = to_f32(to_f64(*c)?)?;
        for &inv in &inv_freq {
            flat.push(rf * inv);
        }
        for &inv in &inv_freq {
            flat.push(cf * inv);
        }
    }
    Ok(Tensor::from_vec(flat, (coords.len(), half), &Device::Cpu)?.to_device(device)?)
}

/// Build F32 `cos`/`sin` tensors `[1, total_seq, 1, head_dim/2]` for vision `HalfSplit` RoPE.
pub(crate) fn vision_rope_cos_sin(
    grid_thw: &[[u32; 3]],
    merge_size: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let rot = vision_rotary_flat(grid_thw, merge_size, head_dim, theta, device)?;
    let seq = rot.dims()[0];
    let half = rot.dims()[1];
    let cos = rot
        .cos()?
        .reshape((1usize, seq, 1usize, half))?
        .contiguous()?;
    let sin = rot
        .sin()?
        .reshape((1usize, seq, 1usize, half))?
        .contiguous()?;
    Ok((cos, sin))
}
