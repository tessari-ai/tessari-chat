//! Classifier-free and adaptive projected guidance combination on `[B, T, C]` vectors.

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApgConfig {
    pub dims: (usize, usize, usize),
    pub guidance: f32,
    pub strength: f32,
}

fn checked_dims(dims: (usize, usize, usize)) -> Result<(usize, usize, usize, usize)> {
    let (b, t, c) = dims;
    if b == 0 || t == 0 || c == 0 {
        return Err(Error::validation("guidance dimensions must be non-zero"));
    }
    let bt = b
        .checked_mul(t)
        .ok_or_else(|| Error::validation("guidance batch*time overflow"))?;
    let total = bt
        .checked_mul(c)
        .ok_or_else(|| Error::validation("guidance total length overflow"))?;
    Ok((total, bt, frame_len(t, c)?, c))
}

fn frame_len(t: usize, c: usize) -> Result<usize> {
    t.checked_mul(c)
        .ok_or_else(|| Error::validation("guidance frame length overflow"))
}

fn check_triple(a: &[f32], b: &[f32], c: &[f32], total: usize) -> Result<()> {
    if a.len() != total || b.len() != total || c.len() != total {
        return Err(Error::validation("guidance tensor length mismatch"));
    }
    if a.iter().chain(b).chain(c).any(|v| !v.is_finite()) {
        return Err(Error::validation(
            "guidance input contains non-finite value",
        ));
    }
    Ok(())
}

fn masked_direction(reference: &[f32], mask_row: &[f32], c: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(reference.len());
    for (row, &mv) in reference.chunks_exact(c).zip(mask_row.iter()) {
        for &rv in row {
            out.push(rv * mv);
        }
    }
    out
}

pub fn apg_reference(x: &[f32], positive: &[f32], sigma: f32) -> Result<Vec<f32>> {
    if x.is_empty() || x.len() != positive.len() || !sigma.is_finite() {
        return Err(Error::validation("apg_reference shape or sigma invalid"));
    }
    if x.iter().chain(positive).any(|v| !v.is_finite()) {
        return Err(Error::validation("apg_reference input non-finite"));
    }
    Ok(x.iter()
        .zip(positive)
        .map(|(&xi, &pi)| xi - pi * sigma)
        .collect())
}

pub fn apg_combine(
    positive: &[f32],
    negative: &[f32],
    reference: &[f32],
    mask: Option<&[f32]>,
    cfg: ApgConfig,
) -> Result<Vec<f32>> {
    let (total, bt, flen, c) = checked_dims(cfg.dims)?;
    check_triple(positive, negative, reference, total)?;
    if !cfg.guidance.is_finite() || !cfg.strength.is_finite() {
        return Err(Error::validation("guidance or strength non-finite"));
    }
    let t = cfg.dims.1;
    let mask_chunks: Vec<&[f32]> = match mask {
        Some(m) => {
            if m.len() != bt {
                return Err(Error::validation("guidance mask length mismatch"));
            }
            m.chunks_exact(t).collect()
        }
        None => Vec::new(),
    };
    let ones = vec![1.0f32; t];
    let complement = 1.0 - cfg.strength;
    let scale = cfg.guidance - 1.0;
    let mut out = Vec::with_capacity(total);

    for ((pos_b, neg_b), ref_b) in positive
        .chunks_exact(flen)
        .zip(negative.chunks_exact(flen))
        .zip(reference.chunks_exact(flen))
    {
        let bi = out.len() / flen;
        let mrow = mask_chunks.get(bi).copied().unwrap_or(&ones);
        let direction = masked_direction(ref_b, mrow, c);
        let mut diff = Vec::with_capacity(flen);
        for (&p, &n) in pos_b.iter().zip(neg_b.iter()) {
            diff.push(p - n);
        }
        let squared: f32 = direction
            .chunks_exact(c)
            .map(|row| row.iter().map(|&v| v * v).sum::<f32>())
            .sum();
        let denominator = squared + 1e-16_f32;
        let dot: f32 = diff
            .chunks_exact(c)
            .zip(direction.chunks_exact(c))
            .map(|(dr, rr)| dr.iter().zip(rr).map(|(&d, &r)| d * r).sum::<f32>())
            .sum();
        let ratio = dot / denominator;
        for i in 0..flen {
            let parallel = direction.get(i).copied().unwrap_or(0.0) * ratio;
            let dval = diff.get(i).copied().unwrap_or(0.0);
            let mut orthogonal = dval - parallel;
            if mask.is_some() {
                orthogonal *= mrow.get(i / c).copied().unwrap_or(1.0);
            }
            let update = orthogonal * cfg.strength + dval * complement;
            let pval = pos_b.get(i).copied().unwrap_or(0.0);
            out.push(pval + update * scale);
        }
    }
    Ok(out)
}

pub fn linear_cfg(positive: &[f32], negative: &[f32], guidance: f32) -> Result<Vec<f32>> {
    if positive.is_empty() || positive.len() != negative.len() || !guidance.is_finite() {
        return Err(Error::validation("linear_cfg shape or guidance invalid"));
    }
    if positive.iter().chain(negative).any(|v| !v.is_finite()) {
        return Err(Error::validation("linear_cfg input non-finite"));
    }
    Ok(positive
        .iter()
        .zip(negative)
        .map(|(&p, &n)| n + (p - n) * guidance)
        .collect())
}
