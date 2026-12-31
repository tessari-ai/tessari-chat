//! Causal prefill scaled-dot-product attention with query chunking (bounds score matrix memory).

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};

/// Causal SDPA on `[B, H, S, D]` F32 tensors with query chunks of `q_chunk` rows (`q_chunk == 0` = whole `S`).
pub(crate) fn causal_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    q_chunk: usize,
) -> Result<Tensor> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(Error::validation(
            "causal_sdpa expects rank-4 [B, H, S, D] tensors",
        ));
    }
    let (b, h, s, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    if s == 0 || k.dims() != v.dims() || k.dims() != [b, h, s, d] {
        return Err(Error::validation(
            "causal_sdpa shape mismatch between q, k, v",
        ));
    }
    let chunk = if q_chunk == 0 { s } else { q_chunk.min(s) }.max(1);

    let kc = k.to_dtype(DType::F32)?.contiguous()?;
    let vc = v.to_dtype(DType::F32)?.contiguous()?;
    let kt = kc.transpose(2usize, 3usize)?.contiguous()?;
    let qc_all = q.to_dtype(DType::F32)?.contiguous()?;

    let mut outs: Vec<Tensor> = Vec::new();
    let mut q0 = 0usize;
    while q0 < s {
        let qlen = chunk.min(s - q0);
        let q_chunk_t = qc_all.narrow(2usize, q0, qlen)?.contiguous()?;
        let scores = q_chunk_t.matmul(&kt)?.affine(scale, 0.0)?;

        let mut mask_vals = Vec::with_capacity(qlen * s);
        for r in 0..qlen {
            let q_abs = q0
                .checked_add(r)
                .ok_or_else(|| Error::validation("query index overflow"))?;
            for ki in 0..s {
                mask_vals.push(if ki <= q_abs { 0.0f32 } else { -1e9f32 });
            }
        }
        let mask = Tensor::from_vec(mask_vals, (1usize, 1usize, qlen, s), &Device::Cpu)?
            .to_device(q.device())?;
        let masked = scores.broadcast_add(&mask)?;
        let mx = masked.max_keepdim(3usize)?;
        let e = masked.broadcast_sub(&mx)?.exp()?;
        let probs = e.broadcast_div(&e.sum_keepdim(3usize)?)?;
        let out_c = probs.matmul(&vc)?;
        outs.push(out_c);
        q0 = q0
            .checked_add(qlen)
            .ok_or_else(|| Error::validation("query chunk cursor overflow"))?;
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    Ok(Tensor::cat(refs.as_slice(), 2usize)?.contiguous()?)
}
