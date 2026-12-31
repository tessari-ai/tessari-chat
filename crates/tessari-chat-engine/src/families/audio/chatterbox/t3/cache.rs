//! KV cache storage, concatenation and causal mask builders for T3 decoder.

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};

/// Cached key and value projections for one decoder layer (`[B, heads, T_kv, head_dim]`).
#[derive(Debug, Clone)]
pub struct KvLayer {
    /// Cached keys with shape `[B, kv_heads, T_kv, head_dim]`.
    pub k: Tensor,
    /// Cached values with shape `[B, kv_heads, T_kv, head_dim]`.
    pub v: Tensor,
}

/// Per-layer KV cache of the T3 decoder backbone.
#[derive(Debug, Clone)]
pub struct T3KvCache {
    /// One cache entry per decoder layer in layer order.
    pub layers: Vec<KvLayer>,
}

/// Concatenates new key/value projections along sequence dim onto past cache (or clones when absent).
pub fn concat_kv(past: Option<&KvLayer>, k: &Tensor, v: &Tensor) -> Result<KvLayer> {
    if k.dims().len() != 4 || v.dims() != k.dims() {
        return Err(Error::validation(
            "KV tensor rank/shape mismatch in concat_kv",
        ));
    }
    match past {
        Some(p) => {
            let pd = p.k.dims();
            let kd = k.dims();
            if p.v.dims() != pd || pd[0] != kd[0] || pd[1] != kd[1] || pd[3] != kd[3] {
                return Err(Error::validation("past KV cache batch/head dims mismatch"));
            }
            Ok(KvLayer {
                k: Tensor::cat(&[p.k.clone(), k.clone()], 2)?,
                v: Tensor::cat(&[p.v.clone(), v.clone()], 2)?,
            })
        }
        None => Ok(KvLayer {
            k: k.clone(),
            v: v.clone(),
        }),
    }
}

/// Builds additive causal mask of shape `[1, 1, q_len, past_len + q_len]` (`0.0` allowed, `-inf` future).
pub fn build_causal_mask(past_len: usize, q_len: usize, device: &Device) -> Result<Tensor> {
    if q_len == 0 {
        return Err(Error::validation("causal mask q_len must be positive"));
    }
    let kv_len = past_len
        .checked_add(q_len)
        .ok_or_else(|| Error::validation("kv_len overflow in causal mask"))?;
    let mut data = Vec::with_capacity(
        q_len
            .checked_mul(kv_len)
            .ok_or_else(|| Error::validation("mask elements overflow"))?,
    );
    for qi in 0..q_len {
        let q_abs = past_len
            .checked_add(qi)
            .ok_or_else(|| Error::validation("q_abs overflow"))?;
        for ki in 0..kv_len {
            data.push(if ki <= q_abs {
                0.0f32
            } else {
                f32::NEG_INFINITY
            });
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, q_len, kv_len), device)?)
}

/// Computes maximum absolute elementwise difference across all matching K and V tensors of two KV caches.
pub fn kv_cache_max_abs_diff(a: &T3KvCache, b: &T3KvCache) -> Result<f32> {
    if a.layers.is_empty() || a.layers.len() != b.layers.len() {
        return Err(Error::validation(
            "kv_cache_max_abs_diff layer count mismatch",
        ));
    }
    let mut max_d = 0.0f32;
    for (la, lb) in a.layers.iter().zip(b.layers.iter()) {
        for (ta, tb) in [(&la.k, &lb.k), (&la.v, &lb.v)] {
            let va = ta.flatten_all()?.to_vec1::<f32>()?;
            let vb = tb.flatten_all()?.to_vec1::<f32>()?;
            if va.len() != vb.len() {
                return Err(Error::validation(
                    "KV tensor element count mismatch in diff",
                ));
            }
            for (&x, &y) in va.iter().zip(vb.iter()) {
                max_d = max_d.max((x - y).abs());
            }
        }
    }
    Ok(max_d)
}
