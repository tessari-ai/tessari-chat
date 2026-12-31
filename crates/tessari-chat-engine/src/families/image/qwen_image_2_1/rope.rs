//! Pure 3D position indices, token metadata, VLM slot expansion and DiT RoPE cos/sin.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// Number of latent tokens represented by one VLM `<|image_pad|>` slot (`2x2` block).
pub const IMG_TOKENS_PER_SLOT: usize = 4;

fn to_i64(v: usize) -> Result<i64> {
    i64::try_from(v).map_err(|_| Error::validation("usize to i64 position overflow"))
}

fn grid_dims(g: &[u32; 3]) -> Result<(usize, usize)> {
    if g[0] != 1 || g[1] == 0 || g[2] == 0 {
        return Err(Error::validation(
            "image grid must be (1, h, w) with positive h, w",
        ));
    }
    Ok((
        usize::try_from(g[1]).map_err(|_| Error::validation("grid h usize"))?,
        usize::try_from(g[2]).map_err(|_| Error::validation("grid w usize"))?,
    ))
}

/// Append target VLM slots (`target_latent_tokens / 4` `true` flags) and return `(expanded_joint_mask, repeats)`.
pub fn expand_vlm_slots(
    vlm_mask: &[bool],
    target_latent_tokens: usize,
) -> Result<(Vec<bool>, Vec<usize>)> {
    if target_latent_tokens == 0 || !target_latent_tokens.is_multiple_of(IMG_TOKENS_PER_SLOT) {
        return Err(Error::validation(
            "target_latent_tokens must be a positive multiple of 4 (2x2 VLM slot grouping)",
        ));
    }
    let target_slots = target_latent_tokens / IMG_TOKENS_PER_SLOT;
    let mut joint_flags = Vec::with_capacity(vlm_mask.len() + target_slots);
    joint_flags.extend_from_slice(vlm_mask);
    joint_flags.resize(vlm_mask.len() + target_slots, true);

    let mut repeats = Vec::with_capacity(joint_flags.len());
    let mut expanded = Vec::new();
    for &m in &joint_flags {
        let r = if m { IMG_TOKENS_PER_SLOT } else { 1 };
        repeats.push(r);
        expanded.resize(expanded.len() + r, m);
    }
    Ok((expanded, repeats))
}

/// Compute `image_ids` (`-1` text, block index at images) and `target_token_mask` over expanded joint mask.
pub fn build_token_metadata(
    joint_mask: &[bool],
    img_shapes: &[[u32; 3]],
) -> Result<(Vec<i64>, Vec<bool>)> {
    if img_shapes.is_empty() {
        return Err(Error::validation(
            "img_shapes must contain at least target grid",
        ));
    }
    let mut lengths = Vec::with_capacity(img_shapes.len());
    for g in img_shapes {
        let (h, w) = grid_dims(g)?;
        let t = usize::try_from(g[0]).map_err(|_| Error::validation("t usize"))?;
        let vol = t
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| Error::validation("grid volume overflow"))?;
        lengths.push(vol);
    }
    let image_positions: Vec<usize> = joint_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| if m { Some(i) } else { None })
        .collect();
    let total_vol = lengths
        .iter()
        .try_fold(0usize, |acc, &l| acc.checked_add(l));
    let total_vol = total_vol.ok_or_else(|| Error::validation("sum grid volume overflow"))?;
    if total_vol != image_positions.len() {
        return Err(Error::validation(format!(
            "img_shapes volume sum {total_vol} != image_pad true count {}",
            image_positions.len()
        )));
    }

    let mut image_ids = vec![-1i64; joint_mask.len()];
    let mut cursor = 0usize;
    for (b, &len_b) in lengths.iter().enumerate() {
        let id = to_i64(b)?;
        for &p in &image_positions[cursor..cursor + len_b] {
            image_ids[p] = id;
        }
        cursor += len_b;
    }

    let mut target_token_mask = vec![false; joint_mask.len()];
    let last_len = *lengths
        .last()
        .ok_or_else(|| Error::validation("missing target"))?;
    if last_len == 0 {
        return Err(Error::validation(
            "target image token count must be positive",
        ));
    }
    let tail_start = image_positions.len() - last_len;
    for &p in &image_positions[tail_start..] {
        target_token_mask[p] = true;
    }
    Ok((image_ids, target_token_mask))
}

/// Compute per-token 3D `(frame, height, width)` position indices (`QwenImage21Rope` convention).
pub fn position_indices(
    joint_mask: &[bool],
    img_shapes: &[[u32; 3]],
) -> Result<Vec<(i64, i64, i64)>> {
    if img_shapes.is_empty() {
        return Err(Error::validation("img_shapes must not be empty"));
    }
    let true_count = joint_mask.iter().filter(|&&m| m).count();
    let mut expected_img_tokens = 0usize;
    for g in img_shapes {
        let (h, w) = grid_dims(g)?;
        expected_img_tokens = expected_img_tokens
            .checked_add(
                h.checked_mul(w)
                    .ok_or_else(|| Error::validation("h*w overflow"))?,
            )
            .ok_or_else(|| Error::validation("image token sum overflow"))?;
    }
    if expected_img_tokens != true_count {
        return Err(Error::validation(format!(
            "img_shapes token sum {expected_img_tokens} != joint mask true count {true_count}"
        )));
    }

    let mut out = Vec::with_capacity(joint_mask.len());
    let mut cursor = 0usize;
    let mut position = 0i64;

    for g in img_shapes {
        let (h, w) = grid_dims(g)?;
        let block_start = (cursor..joint_mask.len())
            .find(|&i| joint_mask[i])
            .ok_or_else(|| Error::validation("image block start not found in joint mask"))?;
        let text_len = block_start - cursor;
        for _ in 0..text_len {
            out.push((position, position, position));
            position = position
                .checked_add(1)
                .ok_or_else(|| Error::validation("position overflow"))?;
        }

        let block_end = block_start
            .checked_add(h * w)
            .ok_or_else(|| Error::validation("block_end overflow"))?;
        if block_end > joint_mask.len() || !joint_mask[block_start..block_end].iter().all(|&m| m) {
            return Err(Error::validation(
                "image block positions in joint mask are not contiguous true",
            ));
        }
        cursor = block_end;

        let hi = to_i64(h)?;
        let wi = to_i64(w)?;
        let h_start = -(hi - hi / 2);
        let w_start = -(wi - wi / 2);
        let h_vals: Vec<i64> = (h_start..(hi / 2)).collect();
        let w_vals: Vec<i64> = (w_start..(wi / 2)).collect();
        if h_vals.len() != h || w_vals.len() != w {
            return Err(Error::validation("spatial position span length mismatch"));
        }
        for &hv in &h_vals {
            for &wv in &w_vals {
                out.push((position, hv, wv));
            }
        }
        position = position
            .checked_add(to_i64(h.max(w))?)
            .ok_or_else(|| Error::validation("position advance overflow"))?;
    }

    while cursor < joint_mask.len() {
        out.push((position, position, position));
        position = position
            .checked_add(1)
            .ok_or_else(|| Error::validation("tail position overflow"))?;
        cursor += 1;
    }
    if out.len() != joint_mask.len() {
        return Err(Error::validation(
            "computed position count != joint sequence length",
        ));
    }
    Ok(out)
}

/// Compute F32 `cos` and `sin` tensors of shape `(seq_len, sum(axes_dims_rope)/2)` on `device`.
pub fn rope_cos_sin(
    positions: &[(i64, i64, i64)],
    axes_dims_rope: [usize; 3],
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    if positions.is_empty() || theta <= 1.0 || !theta.is_finite() {
        return Err(Error::validation(
            "positions non-empty and valid rope_theta required",
        ));
    }
    let mut freqs_per_axis: Vec<Vec<f64>> = Vec::with_capacity(3);
    for &d in &axes_dims_rope {
        if d == 0 || !d.is_multiple_of(2) {
            return Err(Error::validation(
                "axes_dims_rope entries must be positive even",
            ));
        }
        let d_f = d.to_f64().ok_or_else(|| Error::validation("d f64"))?;
        let mut fs = Vec::with_capacity(d / 2);
        for j in 0..(d / 2) {
            let j2 = j
                .checked_mul(2)
                .ok_or_else(|| Error::validation("2j overflow"))?
                .to_f64()
                .ok_or_else(|| Error::validation("2j f64"))?;
            fs.push((-theta.ln() * (j2 / d_f)).exp());
        }
        freqs_per_axis.push(fs);
    }

    let half: usize = freqs_per_axis.iter().map(Vec::len).sum();
    let mut cos_flat = Vec::with_capacity(positions.len() * half);
    let mut sin_flat = Vec::with_capacity(positions.len() * half);
    for &(pf, ph, pw) in positions {
        let coords = [pf, ph, pw];
        for (axis, fs) in freqs_per_axis.iter().enumerate() {
            let p_f = coords[axis]
                .to_f64()
                .ok_or_else(|| Error::validation("position f64"))?;
            for &f in fs {
                let a = p_f * f;
                let cf = a
                    .cos()
                    .to_f32()
                    .ok_or_else(|| Error::validation("cos f32"))?;
                let sf = a
                    .sin()
                    .to_f32()
                    .ok_or_else(|| Error::validation("sin f32"))?;
                cos_flat.push(cf);
                sin_flat.push(sf);
            }
        }
    }
    let cos = Tensor::from_vec(cos_flat, (positions.len(), half), &Device::Cpu)?
        .to_device(device)?
        .to_dtype(DType::F32)?;
    let sin = Tensor::from_vec(sin_flat, (positions.len(), half), &Device::Cpu)?
        .to_device(device)?
        .to_dtype(DType::F32)?;
    Ok((cos, sin))
}
