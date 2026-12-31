//! Qwen3-VL mRoPE position IDs (`get_rope_index`) and interleaved mRoPE cos/sin tensors.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use super::config::{IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_END_TOKEN_ID, VISION_START_TOKEN_ID};
use crate::error::{Error, Result};

fn iadd(a: i64, b: i64) -> Result<i64> {
    a.checked_add(b)
        .ok_or_else(|| Error::validation("position index overflow"))
}

fn f64_to_f32(v: f64) -> Result<f32> {
    v.to_f32()
        .ok_or_else(|| Error::validation("f64 to f32 overflow"))
}

/// Which axis (`0` = T, `1` = H, `2` = W) supplies pair `pair_idx` under interleaved mRoPE.
pub(crate) fn mrope_pair_axis(pair_idx: usize, mrope_section: [usize; 3]) -> usize {
    let len_h = mrope_section[1].saturating_mul(3);
    let len_w = mrope_section[2].saturating_mul(3);
    if pair_idx < len_h && pair_idx % 3 == 1 {
        1
    } else if pair_idx < len_w && pair_idx % 3 == 2 {
        2
    } else {
        0
    }
}

/// Pure per-token mRoPE angles `[seq_len][head_dim / 2]` (`pos * inv_freq` with axis interleave).
pub(crate) fn mrope_angles(
    position_ids: &[Vec<i64>],
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    mrope_section: [usize; 3],
) -> Result<Vec<Vec<f32>>> {
    if position_ids.len() != 3
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || !theta.is_finite()
        || theta <= 0.0
    {
        return Err(Error::validation("invalid mrope angles parameters"));
    }
    for axis in position_ids {
        if axis.len() != seq_len {
            return Err(Error::validation("position_ids axis length != seq_len"));
        }
    }
    let half = head_dim / 2;
    let section_sum = mrope_section
        .iter()
        .try_fold(0usize, |acc, &v| acc.checked_add(v))
        .ok_or_else(|| Error::validation("mrope section sum overflow"))?;
    if section_sum != half {
        return Err(Error::validation(format!(
            "mrope_section sum {section_sum} must equal head_dim/2 {half}"
        )));
    }
    let head_dim_f = head_dim
        .to_f64()
        .ok_or_else(|| Error::validation("head_dim to f64"))?;
    let mut inv_freq = Vec::with_capacity(half);
    for k in 0..half {
        let k_f = k.to_f64().ok_or_else(|| Error::validation("k to f64"))?;
        inv_freq.push(1.0 / theta.powf(2.0 * k_f / head_dim_f));
    }

    let mut out = Vec::with_capacity(seq_len);
    for s in 0..seq_len {
        let pt = position_ids[0][s]
            .to_f64()
            .ok_or_else(|| Error::validation("pos t f64"))?;
        let ph = position_ids[1][s]
            .to_f64()
            .ok_or_else(|| Error::validation("pos h f64"))?;
        let pw = position_ids[2][s]
            .to_f64()
            .ok_or_else(|| Error::validation("pos w f64"))?;
        let mut row = Vec::with_capacity(half);
        for (k, &inv) in inv_freq.iter().enumerate() {
            let p = match mrope_pair_axis(k, mrope_section) {
                1 => ph,
                2 => pw,
                _ => pt,
            };
            row.push(f64_to_f32(p * inv)?);
        }
        out.push(row);
    }
    Ok(out)
}

/// Compute exact HF `get_rope_index` positions `[axis 0..3][seq]` for batch-1 unpadded tokens.
pub fn compute_mrope_position_ids(input_ids: &[u32], grids: &[[u32; 3]]) -> Result<Vec<Vec<i64>>> {
    if input_ids.contains(&VIDEO_TOKEN_ID) {
        return Err(Error::Unsupported {
            feature: "video tokens in Qwen-Image position IDs (image-only encoder)".to_string(),
        });
    }
    let image_nums = input_ids
        .windows(2)
        .filter(|w| w[0] == VISION_START_TOKEN_ID && w[1] == IMAGE_TOKEN_ID)
        .count();
    if image_nums != grids.len() {
        return Err(Error::validation(format!(
            "image markers count {image_nums} != image_grid_thw count {}",
            grids.len()
        )));
    }

    let seq = input_ids.len();
    let mut pos: Vec<[i64; 3]> = Vec::with_capacity(seq);
    let mut st = 0usize;
    let mut cur_base: i64 = 0;

    for image_index in 0..image_nums {
        let ed = input_ids
            .iter()
            .enumerate()
            .skip(st)
            .find(|(_, &id)| id == IMAGE_TOKEN_ID)
            .map(|(i, _)| i)
            .ok_or_else(|| Error::validation("image_pad token not found from cursor st"))?;
        let [t, h, w] = *grids
            .get(image_index)
            .ok_or_else(|| Error::validation("grid index out of range"))?;
        let lh = h / 2;
        let lw = w / 2;
        if lh == 0 || lw == 0 || !h.is_multiple_of(2) || !w.is_multiple_of(2) {
            return Err(Error::validation(
                "image grid h/w must be positive multiples of merge_size 2",
            ));
        }
        let lt_i = i64::from(t);
        let lh_i = i64::from(lh);
        let lw_i = i64::from(lw);
        let text_len = ed
            .checked_sub(st)
            .ok_or_else(|| Error::validation("ed < st cursor underflow"))?;
        let text_len_i = text_len
            .to_i64()
            .ok_or_else(|| Error::validation("text_len i64 overflow"))?;

        for k in 0..text_len {
            let ko = k.to_i64().ok_or_else(|| Error::validation("k i64"))?;
            let v = iadd(cur_base, ko)?;
            pos.push([v, v, v]);
        }

        let base_img = iadd(cur_base, text_len_i)?;
        let lt_u = usize::try_from(lt_i).map_err(|_| Error::validation("lt usize"))?;
        let lh_u = usize::try_from(lh_i).map_err(|_| Error::validation("lh usize"))?;
        let lw_u = usize::try_from(lw_i).map_err(|_| Error::validation("lw usize"))?;
        for ti in 0..lt_u {
            for hi in 0..lh_u {
                for wi in 0..lw_u {
                    let ti64 = ti.to_i64().ok_or_else(|| Error::validation("ti i64"))?;
                    let hi64 = hi.to_i64().ok_or_else(|| Error::validation("hi i64"))?;
                    let wi64 = wi.to_i64().ok_or_else(|| Error::validation("wi i64"))?;
                    pos.push([
                        iadd(base_img, ti64)?,
                        iadd(base_img, hi64)?,
                        iadd(base_img, wi64)?,
                    ]);
                }
            }
        }

        let grid_count = lt_u
            .checked_mul(lh_u)
            .and_then(|v| v.checked_mul(lw_u))
            .ok_or_else(|| Error::validation("grid token count overflow"))?;
        let end = ed
            .checked_add(grid_count)
            .ok_or_else(|| Error::validation("grid end cursor overflow"))?;
        if end > seq {
            return Err(Error::validation(
                "image_pad span extends past input_ids length",
            ));
        }
        if !input_ids[ed..end].iter().all(|&id| id == IMAGE_TOKEN_ID) {
            return Err(Error::validation(
                "expected contiguous image_pad token run for grid_thw block",
            ));
        }
        if input_ids.get(end) != Some(&VISION_END_TOKEN_ID) {
            return Err(Error::validation(
                "expected <|vision_end|> token immediately after image_pad run",
            ));
        }

        st = end;
        let max_dim = lt_i.max(lh_i).max(lw_i);
        cur_base = iadd(iadd(cur_base, text_len_i)?, max_dim)?;
    }

    if st < seq {
        let remain = seq - st;
        for k in 0..remain {
            let ko = k.to_i64().ok_or_else(|| Error::validation("k i64"))?;
            let v = iadd(cur_base, ko)?;
            pos.push([v, v, v]);
        }
    }
    if pos.len() != seq {
        return Err(Error::validation(
            "computed position count != sequence length",
        ));
    }

    let ax0: Vec<i64> = pos.iter().map(|p| p[0]).collect();
    let ax1: Vec<i64> = pos.iter().map(|p| p[1]).collect();
    let ax2: Vec<i64> = pos.iter().map(|p| p[2]).collect();
    Ok(vec![ax0, ax1, ax2])
}

/// Build F32 `cos` and `sin` tensors shaped `[1, seq_len, 1, head_dim / 2]` for `HalfSplit` RoPE.
pub fn text_rope_cos_sin(
    position_ids: &[Vec<i64>],
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    mrope_section: [usize; 3],
    attention_scaling: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let angles = mrope_angles(position_ids, seq_len, head_dim, theta, mrope_section)?;
    let half = head_dim / 2;
    let scale_f32 = f64_to_f32(attention_scaling)?;
    let mut cos_flat = Vec::with_capacity(seq_len * half);
    let mut sin_flat = Vec::with_capacity(seq_len * half);
    for row in &angles {
        for &a in row {
            cos_flat.push(a.cos() * scale_f32);
            sin_flat.push(a.sin() * scale_f32);
        }
    }
    let cos2 = Tensor::from_vec(cos_flat, (seq_len, half), &Device::Cpu)?.to_device(device)?;
    let sin2 = Tensor::from_vec(sin_flat, (seq_len, half), &Device::Cpu)?.to_device(device)?;
    let cos = cos2
        .to_dtype(DType::F32)?
        .reshape((1usize, seq_len, 1usize, half))?;
    let sin = sin2
        .to_dtype(DType::F32)?
        .reshape((1usize, seq_len, 1usize, half))?;
    Ok((cos, sin))
}
