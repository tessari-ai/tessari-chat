//! Row/head blocked scaled dot-product attention with checked score-buffer budget.

use candle_core::{DType, Tensor, D};

use crate::error::{Error, Result};

const F32_BYTES: usize = 4;

/// Budget and scaling configuration for `chunked_sdpa`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdpaChunkConfig {
    /// Maximum query rows per inner attention block.
    pub max_chunk_rows: usize,
    /// Maximum transient score matrix buffer size in bytes (F32).
    pub max_score_bytes: usize,
    /// Explicit softmax scale (`None` selects `1 / sqrt(head_dim)`).
    pub scale: Option<f64>,
}

impl SdpaChunkConfig {
    /// Validates and constructs a budget configuration (`scale = None` uses default `1/sqrt(d)`).
    pub fn new(max_chunk_rows: usize, max_score_bytes: usize, scale: Option<f64>) -> Result<Self> {
        if max_chunk_rows == 0 || max_score_bytes < F32_BYTES {
            return Err(Error::validation(
                "sdpa budget requires positive chunk rows and >=4 bytes",
            ));
        }
        Ok(Self {
            max_chunk_rows,
            max_score_bytes,
            scale,
        })
    }
}

/// Computes `(bh_step, ql_step)` block sizes satisfying the score byte budget.
pub fn plan_sdpa_tiling(
    bh_total: usize,
    l_q: usize,
    l_k: usize,
    cfg: &SdpaChunkConfig,
) -> Result<(usize, usize)> {
    if bh_total == 0 || l_q == 0 || l_k == 0 {
        return Err(Error::validation(
            "sdpa dimensions bh_total, l_q, l_k must be positive",
        ));
    }
    if cfg.max_chunk_rows == 0 || cfg.max_score_bytes < F32_BYTES {
        return Err(Error::validation(
            "sdpa config budget or max_chunk_rows invalid",
        ));
    }
    let max_elems = cfg.max_score_bytes / F32_BYTES;
    if max_elems < l_k {
        let row_bytes = l_k
            .checked_mul(F32_BYTES)
            .ok_or_else(|| Error::OutOfMemory {
                detail: "sdpa row byte size overflow".to_string(),
            })?;
        return Err(Error::OutOfMemory {
            detail: format!(
                "sdpa one query row scores {l_k} elements ({row_bytes} bytes) exceed budget {} bytes",
                cfg.max_score_bytes
            ),
        });
    }
    let ql_cap = l_q.min(cfg.max_chunk_rows);
    let cap_elems = ql_cap
        .checked_mul(l_k)
        .ok_or_else(|| Error::validation("sdpa cap element product overflow"))?;
    if cap_elems <= max_elems {
        let bh_cap = max_elems / cap_elems;
        let bh_step = bh_total.min(bh_cap.max(1));
        let prod = bh_step
            .checked_mul(ql_cap)
            .and_then(|v| v.checked_mul(l_k))
            .ok_or_else(|| Error::validation("sdpa tile product overflow"))?;
        if prod > max_elems {
            return Err(Error::OutOfMemory {
                detail: "sdpa computed tile exceeds budget".to_string(),
            });
        }
        Ok((bh_step, ql_cap))
    } else {
        let ql_step = ql_cap.min(max_elems / l_k).max(1);
        Ok((1, ql_step))
    }
}

fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

fn normalize_mask(
    mask: &Tensor,
    l_q: usize,
    l_k: usize,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let m4 = if mask.rank() == 2 {
        mask.unsqueeze(0)?.unsqueeze(0)?
    } else if mask.rank() == 3 {
        mask.unsqueeze(1)?
    } else {
        mask.clone()
    };
    if m4.rank() != 4 || m4.dims()[2] != l_q || m4.dims()[3] != l_k {
        return Err(Error::validation(format!(
            "sdpa mask dims {:?} incompatible with [{l_q}, {l_k}]",
            m4.dims()
        )));
    }
    Ok(m4.to_dtype(DType::F32)?.to_device(device)?)
}

fn cross_entropy_attn(
    qs: &Tensor,
    kh_t: &Tensor,
    vh: &Tensor,
    scale: f64,
    m_opt: Option<&Tensor>,
) -> Result<Tensor> {
    let mut scores = qs.matmul(kh_t)?.affine(scale, 0.0)?;
    if let Some(m) = m_opt {
        scores = scores.broadcast_add(m)?;
    }
    let probs = softmax_last(&scores)?;
    Ok(probs.matmul(vh)?)
}

/// Computes exact row-wise softmax attention `(q @ k^T * scale + mask) -> softmax -> @ v` in bounded blocks.
pub fn chunked_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    cfg: &SdpaChunkConfig,
) -> Result<Tensor> {
    if q.rank() != k.rank() || q.rank() != v.rank() || (q.rank() != 3 && q.rank() != 4) {
        return Err(Error::validation(
            "chunked_sdpa expects matching rank-3 or rank-4 q, k, v",
        ));
    }
    let was_rank3 = q.rank() == 3;
    let q4 = if was_rank3 {
        q.unsqueeze(1)?
    } else {
        q.clone()
    };
    let k4 = if was_rank3 {
        k.unsqueeze(1)?
    } else {
        k.clone()
    };
    let v4 = if was_rank3 {
        v.unsqueeze(1)?
    } else {
        v.clone()
    };

    let (b, h, l_q, d) = (q4.dims()[0], q4.dims()[1], q4.dims()[2], q4.dims()[3]);
    let (bk, hk, l_k, dk) = (k4.dims()[0], k4.dims()[1], k4.dims()[2], k4.dims()[3]);
    let (bv, hv, lv, dv) = (v4.dims()[0], v4.dims()[1], v4.dims()[2], v4.dims()[3]);
    if b == 0 || h == 0 || l_q == 0 || l_k == 0 || d == 0 {
        return Err(Error::validation(
            "chunked_sdpa input dims must be non-empty",
        ));
    }
    if (b, h, l_k) != (bk, hk, lv) || (b, h, l_k) != (bv, hv, lv) || d != dk || d != dv {
        return Err(Error::validation(format!(
            "chunked_sdpa mismatched q/k/v dims {:?} {:?} {:?}",
            q4.dims(),
            k4.dims(),
            v4.dims()
        )));
    }

    let d_u32 = u32::try_from(d).map_err(|_| Error::validation("head_dim exceeds u32"))?;
    let scale = cfg.scale.unwrap_or(1.0f64 / f64::from(d_u32).sqrt());
    let bh_total = b
        .checked_mul(h)
        .ok_or_else(|| Error::validation("b*h overflow"))?;
    let (bh_step, ql_step) = plan_sdpa_tiling(bh_total, l_q, l_k, cfg)?;
    let h_step = bh_step.min(h).max(1);
    let max_elems = cfg.max_score_bytes / F32_BYTES;

    let qf = q4.to_dtype(DType::F32)?;
    let kf = k4.to_dtype(DType::F32)?;
    let vf = v4.to_dtype(DType::F32)?;
    let mf = match mask {
        None => None,
        Some(m) => {
            let m4n = normalize_mask(m, l_q, l_k, q.device())?;
            let mb = m4n.dims()[0];
            let mh = m4n.dims()[1];
            if (mb != 1 && mb != b) || (mh != 1 && mh != h) {
                return Err(Error::validation(
                    "sdpa mask batch/head dims must be 1 or match q",
                ));
            }
            Some(m4n)
        }
    };

    let mut b_parts: Vec<Tensor> = Vec::with_capacity(b);
    for bi in 0..b {
        let qb3 = qf.narrow(0, bi, 1)?.squeeze(0)?.contiguous()?;
        let kb3 = kf.narrow(0, bi, 1)?.squeeze(0)?.contiguous()?;
        let vb3 = vf.narrow(0, bi, 1)?.squeeze(0)?.contiguous()?;
        let mut h_parts: Vec<Tensor> = Vec::new();
        let mut h0 = 0usize;
        while h0 < h {
            let hn = (h - h0).min(h_step);
            let kh = kb3.narrow(0, h0, hn)?.contiguous()?;
            let kh_t = kh.transpose(1, 2)?.contiguous()?;
            let vh = vb3.narrow(0, h0, hn)?.contiguous()?;
            let mut q_parts: Vec<Tensor> = Vec::new();
            let mut q0 = 0usize;
            while q0 < l_q {
                let ql = (l_q - q0).min(ql_step);
                let tile_elems = hn
                    .checked_mul(ql)
                    .and_then(|v| v.checked_mul(l_k))
                    .ok_or_else(|| Error::OutOfMemory {
                        detail: "sdpa tile size overflow".to_string(),
                    })?;
                if tile_elems > max_elems {
                    return Err(Error::OutOfMemory {
                        detail: format!(
                            "sdpa tile {tile_elems} elements exceeds budget {max_elems}"
                        ),
                    });
                }
                let qs = qb3.narrow(0, h0, hn)?.narrow(1, q0, ql)?.contiguous()?;
                let m_slice = match &mf {
                    None => None,
                    Some(m4n) => {
                        let mb = if m4n.dims()[0] == 1 { 0 } else { bi };
                        let (mh0, mhn) = if m4n.dims()[1] == 1 { (0, 1) } else { (h0, hn) };
                        let ms = m4n
                            .narrow(0, mb, 1)?
                            .squeeze(0)?
                            .narrow(0, mh0, mhn)?
                            .narrow(1, q0, ql)?
                            .reshape((mhn, ql, l_k))?;
                        Some(ms)
                    }
                };
                let oc = cross_entropy_attn(&qs, &kh_t, &vh, scale, m_slice.as_ref())?;
                q_parts.push(oc);
                q0 = q0
                    .checked_add(ql)
                    .ok_or_else(|| Error::validation("q0 overflow"))?;
            }
            let qr: Vec<&Tensor> = q_parts.iter().collect();
            h_parts.push(Tensor::cat(&qr, 1)?);
            h0 = h0
                .checked_add(hn)
                .ok_or_else(|| Error::validation("h0 overflow"))?;
        }
        let hr: Vec<&Tensor> = h_parts.iter().collect();
        b_parts.push(Tensor::cat(&hr, 0)?.unsqueeze(0)?);
    }
    let br: Vec<&Tensor> = b_parts.iter().collect();
    let out4 = Tensor::cat(&br, 0)?.to_dtype(q.dtype())?;
    Ok(if was_rank3 { out4.squeeze(1)? } else { out4 })
}
