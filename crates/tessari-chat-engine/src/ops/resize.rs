//! Area interpolation resize via exact bin-overlap weight matrices (fractions.Fraction contract).

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::Result;
use crate::weights::common::weights_err;

/// Exact overlap weights: for output bin `[i*in/out, (i+1)*in/out)` in source pixels,
/// overlap fraction with pixel `j` is `overlap_u / in_len` where `overlap_u` is integer
/// overlap in `1/out_len` pixel units (`weight = overlap_u / in_len`, rows sum to 1).
fn area_weight_matrix(in_len: usize, out_len: usize) -> Result<Vec<f32>> {
    if in_len == 0 || out_len == 0 {
        return Err(weights_err(
            "area resize in/out dims must be positive non-zero",
        ));
    }
    let iu = u64::try_from(in_len).map_err(|_| weights_err("in_len u64 overflow"))?;
    let ou = u64::try_from(out_len).map_err(|_| weights_err("out_len u64 overflow"))?;
    let iu_f = iu
        .to_f64()
        .ok_or_else(|| weights_err("in_len f64 conversion"))?;
    let total = in_len
        .checked_mul(out_len)
        .ok_or_else(|| weights_err("area weight matrix size overflow"))?;
    let mut out = Vec::with_capacity(total);
    for i in 0..out_len {
        let ii = u64::try_from(i).map_err(|_| weights_err("i u64 overflow"))?;
        let a_lo = ii
            .checked_mul(iu)
            .ok_or_else(|| weights_err("bin bound overflow"))?;
        let a_hi = ii
            .checked_add(1)
            .and_then(|n| n.checked_mul(iu))
            .ok_or_else(|| weights_err("bin bound overflow"))?;
        let mut row_sum_check = 0.0f64;
        for j in 0..in_len {
            let jj = u64::try_from(j).map_err(|_| weights_err("j u64 overflow"))?;
            let b_lo = jj
                .checked_mul(ou)
                .ok_or_else(|| weights_err("src bound overflow"))?;
            let b_hi = jj
                .checked_add(1)
                .and_then(|n| n.checked_mul(ou))
                .ok_or_else(|| weights_err("src bound overflow"))?;
            let overlap_u = a_hi.min(b_hi).saturating_sub(a_lo.max(b_lo));
            let wf = overlap_u
                .to_f64()
                .ok_or_else(|| weights_err("overlap f64 conversion"))?
                / iu_f;
            row_sum_check += wf;
            out.push(
                wf.to_f32()
                    .ok_or_else(|| weights_err("weight f32 conversion"))?,
            );
        }
        debug_assert!(
            (row_sum_check - 1.0).abs() < 1e-12,
            "area weight row must sum to 1"
        );
    }
    Ok(out)
}

/// Area resize 2D of `x` `[N, C, H, W]` or `[C, H, W]` to `(out_h, out_w)`.
pub fn area_resize(x: &Tensor, out_h: usize, out_w: usize) -> Result<Tensor> {
    if out_h == 0 || out_w == 0 {
        return Err(weights_err("out_h and out_w must be positive non-zero"));
    }
    if x.rank() != 3 && x.rank() != 4 {
        return Err(weights_err(
            "area_resize expects [C,H,W] or [N,C,H,W] tensor",
        ));
    }
    let is3 = x.rank() == 3;
    let x4 = if is3 { x.unsqueeze(0)? } else { x.clone() };
    let d4 = x4.dims();
    let (n, c, in_h, in_w) = (d4[0], d4[1], d4[2], d4[3]);
    if in_h == 0 || in_w == 0 {
        return Err(weights_err("area_resize input H and W must be positive"));
    }

    let wh = area_weight_matrix(in_h, out_h)?;
    let ww = area_weight_matrix(in_w, out_w)?;
    let cpu = Tensor::from_vec(cpu_flat(&x4)?, (n, c, in_h, in_w), &Device::Cpu)?;
    let wh_t = Tensor::from_vec(wh, (out_h, in_h), &Device::Cpu)?.t()?;
    let ww_t = Tensor::from_vec(ww, (out_w, in_w), &Device::Cpu)?.t()?;

    // Pass 1 along H via transpose to `[n, c, w_in, h_in]` matmul.
    let t1 = cpu.transpose(2, 3)?.contiguous()?;
    let rows1 = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(in_w))
        .ok_or_else(|| weights_err("resize rows1 overflow"))?;
    let after_h = t1
        .reshape((rows1, in_h))?
        .matmul(&wh_t)?
        .reshape((n, c, in_w, out_h))?
        .transpose(2, 3)?
        .contiguous()?;

    // Pass 2 along W via matmul on last axis.
    let rows2 = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(out_h))
        .ok_or_else(|| weights_err("resize rows2 overflow"))?;
    let out4 = after_h
        .reshape((rows2, in_w))?
        .matmul(&ww_t)?
        .reshape((n, c, out_h, out_w))?;

    let out = if is3 { out4.squeeze(0)? } else { out4 };
    Ok(out.to_device(x.device())?.to_dtype(x.dtype())?)
}

fn cpu_flat(x4: &Tensor) -> Result<Vec<f32>> {
    Ok(x4
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?)
}
