//! Masked SDPA with query chunking and exact segment prefill SDPA.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};

use super::kv_cache::PrefixSegment;

/// Shared scalar/mask parameters for SDPA calls (keeps function arity small).
pub(crate) struct SdpaParams<'a> {
    pub(crate) key_valid: Option<&'a [bool]>,
    pub(crate) scale: f64,
    pub(crate) q_chunk: usize,
}

/// Masked SDPA on `[B, H, Sq, D]` and `[B, H, Sk, D]` F32 tensors (`allow_mask` row-major `Sq*Sk`, `None` = all allowed).
pub(crate) fn sdpa_masked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    allow_mask: Option<&[bool]>,
    params: &SdpaParams<'_>,
) -> Result<Tensor> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(Error::validation(
            "sdpa_masked expects rank-4 [B, H, S, D] tensors",
        ));
    }
    let (b, h, sq, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let sk = k.dims()[2];
    if sq == 0
        || sk == 0
        || k.dims() != v.dims()
        || k.dims()[0] != b
        || k.dims()[1] != h
        || k.dims()[3] != d
    {
        return Err(Error::validation("sdpa_masked q/k/v shape mismatch"));
    }
    if let Some(m) = allow_mask {
        let want = sq
            .checked_mul(sk)
            .ok_or_else(|| Error::validation("mask size overflow"))?;
        if m.len() != want {
            return Err(Error::validation("allow_mask length != Sq*Sk"));
        }
    }
    let scale = params.scale;
    let q_chunk = params.q_chunk;
    let chunk = if q_chunk == 0 { sq } else { q_chunk.min(sq) }.max(1);
    let kc = k.to_dtype(DType::F32)?.contiguous()?;
    let vc = v.to_dtype(DType::F32)?.contiguous()?;
    let kt = kc.transpose(2usize, 3usize)?.contiguous()?;
    let qc_all = q.to_dtype(DType::F32)?.contiguous()?;

    // An all-true mask is additive zero: skip f32 mask materialization and broadcast_add.
    let effective_mask = allow_mask.filter(|m| m.iter().any(|&a| !a));
    let mut outs: Vec<Tensor> = Vec::with_capacity(sq.div_ceil(chunk));
    let mut q0 = 0usize;
    while q0 < sq {
        let qlen = chunk.min(sq - q0);
        let out_q = {
            let qc = qc_all.narrow(2usize, q0, qlen)?.contiguous()?;
            let scores = qc.matmul(&kt)?.affine(scale, 0.0)?;
            let masked = match effective_mask {
                Some(m) => {
                    let mut mv = Vec::with_capacity(qlen * sk);
                    for row in m.chunks_exact(sk).skip(q0).take(qlen) {
                        for &a in row {
                            mv.push(if a { 0.0f32 } else { -1e9f32 });
                        }
                    }
                    let mask_t = Tensor::from_vec(mv, (1usize, 1usize, qlen, sk), &Device::Cpu)?
                        .to_device(q.device())?;
                    scores.broadcast_add(&mask_t)?
                }
                None => scores,
            };
            let mx = masked.max_keepdim(3usize)?;
            let e = masked.broadcast_sub(&mx)?.exp()?;
            drop(masked);
            drop(mx);
            let probs = e.broadcast_div(&e.sum_keepdim(3usize)?)?;
            drop(e);
            probs.matmul(&vc)?
        };
        outs.push(out_q);
        q0 = q0
            .checked_add(qlen)
            .ok_or_else(|| Error::validation("q cursor overflow"))?;
        // Backpressure: bound in-flight Metal command-buffer buffers to avoid unbounded pool growth on long prefills.
        if q0 < sq {
            q.device().synchronize()?;
        }
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    Ok(Tensor::cat(refs.as_slice(), 2usize)?.contiguous()?)
}

/// Segment prefill SDPA using segment boundaries (`[0, end)` keys, text causal on own segment, target full).
pub(crate) fn segment_prefill_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    segments: &[PrefixSegment],
    prefix_len: usize,
    params: &SdpaParams<'_>,
) -> Result<Tensor> {
    if segments.is_empty() || prefix_len == 0 || q.dims()[2] < prefix_len {
        return Err(Error::validation(
            "segment_prefill_sdpa invalid segments/prefix_len",
        ));
    }
    let mut prev_end = 0usize;
    for s in segments {
        if s.start != prev_end || s.end <= s.start || s.end > prefix_len {
            return Err(Error::validation(
                "prefix segments must tile 0..prefix_len contiguously",
            ));
        }
        prev_end = s.end;
    }
    if prev_end != prefix_len {
        return Err(Error::validation("segments do not reach prefix_len"));
    }
    let kv_len = k.dims()[2];
    let key_valid = params.key_valid;
    if let Some(kv) = key_valid {
        if kv.len() != kv_len {
            return Err(Error::validation("key_valid length != k kv length"));
        }
    }

    let mut outs = Vec::with_capacity(segments.len() + 1);
    for seg in segments {
        let qlen = seg.end - seg.start;
        let mut allow = Vec::with_capacity(qlen * seg.end);
        for r in 0..qlen {
            let q_abs = seg.start + r;
            let row: Vec<bool> = (0..seg.end)
                .map(|kv| {
                    let own = kv >= seg.start;
                    let seg_ok = if !own || !seg.is_text {
                        true
                    } else {
                        kv <= q_abs
                    };
                    let valid = key_valid.map(|kk| kk[kv]).unwrap_or(true);
                    seg_ok && valid
                })
                .collect();
            allow.extend(row);
        }
        let seg_out = {
            let sq_seg = q.narrow(2usize, seg.start, qlen)?.contiguous()?;
            let sk_seg = k.narrow(2usize, 0, seg.end)?.contiguous()?;
            let sv_seg = v.narrow(2usize, 0, seg.end)?.contiguous()?;
            sdpa_masked(&sq_seg, &sk_seg, &sv_seg, Some(&allow), params)?
        };
        outs.push(seg_out);
    }

    let seq_q = q.dims()[2];
    let t_qlen = seq_q - prefix_len;
    if t_qlen > 0 {
        let sq_t = q.narrow(2usize, prefix_len, t_qlen)?.contiguous()?;
        let needs_mask = key_valid
            .map(|kk| kk.iter().any(|&ok| !ok))
            .unwrap_or(false);
        if needs_mask {
            let mut allow_t = Vec::with_capacity(t_qlen * kv_len);
            for _ in 0..t_qlen {
                for kv in 0..kv_len {
                    allow_t.push(key_valid.map(|kk| kk[kv]).unwrap_or(true));
                }
            }
            outs.push(sdpa_masked(&sq_t, k, v, Some(&allow_t), params)?);
        } else {
            outs.push(sdpa_masked(&sq_t, k, v, None, params)?);
        }
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    Ok(Tensor::cat(refs.as_slice(), 2usize)?.contiguous()?)
}
