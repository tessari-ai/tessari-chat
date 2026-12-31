//! Pure block-causal boolean allow mask (`(q_idx >= kv_idx) or same_image_block`).

use crate::error::{Error, Result};

/// Row-major `q_indices.len() * kv_len` boolean block-causal allow mask for the given absolute query indices.
pub fn dense_block_causal_mask(
    image_ids: &[i64],
    key_valid: Option<&[bool]>,
    q_indices: &[usize],
    kv_len: usize,
) -> Result<Vec<bool>> {
    if let Some(kv) = key_valid {
        if kv.len() != kv_len {
            return Err(Error::validation("key_valid length must equal kv_len"));
        }
    }
    for &q in q_indices.iter() {
        if q >= image_ids.len() {
            return Err(Error::validation("q_idx out of bounds in image_ids"));
        }
    }
    let mut out = Vec::with_capacity(q_indices.len().saturating_mul(kv_len));
    for &q_idx in q_indices {
        let q_id = image_ids[q_idx];
        for kv_idx in 0..kv_len {
            let kv_id = image_ids.get(kv_idx).copied().unwrap_or(-1);
            let structural = (q_idx >= kv_idx) || (q_id >= 0 && q_id == kv_id);
            let valid = key_valid.map(|kv| kv[kv_idx]).unwrap_or(true);
            out.push(structural && valid);
        }
    }
    Ok(out)
}
