//! Single-stream DiT attention layer over QKV/O `LinearLayer`s, QK RMSNorm, 3D RoPE and prefix KV cache.

use candle_core::Tensor;

use crate::error::{Error, Result};
use crate::ops::{apply_rope, LinearLayer, RopeLayout};

use super::block::weighted_rms_norm;
use super::kv_cache::{KvCacheMode, LayerKvCache, PrefixSegment};
use super::mask::dense_block_causal_mask;
use super::sdpa::{sdpa_masked, segment_prefill_sdpa, SdpaParams};

/// Shared attention metadata for one forward call across all transformer blocks.
pub(crate) struct AttnContext<'a> {
    pub(crate) cos: &'a Tensor,
    pub(crate) sin: &'a Tensor,
    pub(crate) image_ids: &'a [i64],
    pub(crate) segments: Option<&'a [PrefixSegment]>,
    pub(crate) key_valid: Option<&'a [bool]>,
    pub(crate) prefix_len: usize,
    pub(crate) q_chunk: usize,
}

/// Single-stream attention layer over `to_q, to_k, to_v, to_out` `LinearLayer`s and `norm_q/norm_k` weights.
pub(crate) struct Attention {
    pub(crate) to_q: LinearLayer,
    pub(crate) to_k: LinearLayer,
    pub(crate) to_v: LinearLayer,
    pub(crate) to_out: LinearLayer,
    pub(crate) norm_q: Tensor,
    pub(crate) norm_k: Tensor,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) eps: f64,
}

impl Attention {
    pub(crate) fn forward(
        &self,
        x2: &Tensor,
        ctx: &AttnContext<'_>,
        cache: Option<&mut LayerKvCache>,
        mode: KvCacheMode,
    ) -> Result<Tensor> {
        if x2.rank() != 2 || ctx.cos.rank() != 2 || ctx.sin.rank() != 2 {
            return Err(Error::validation("Attention expects 2D x, cos, sin"));
        }
        let seq_q = x2.dims()[0];
        let hd = self.head_dim;
        if ctx.cos.dims()[0] != seq_q || ctx.sin.dims()[0] != seq_q {
            return Err(Error::validation(
                "cos/sin seq length must equal query seq length",
            ));
        }
        let cr = ctx.cos.reshape((seq_q, 1usize, hd / 2))?;
        let sr = ctx.sin.reshape((seq_q, 1usize, hd / 2))?;

        let q3 = weighted_rms_norm(
            &self.to_q.forward(x2)?.reshape((seq_q, self.heads, hd))?,
            &self.norm_q,
            self.eps,
        )?;
        let k3 = weighted_rms_norm(
            &self.to_k.forward(x2)?.reshape((seq_q, self.heads, hd))?,
            &self.norm_k,
            self.eps,
        )?;
        let qr = apply_rope(&q3, &cr, &sr, RopeLayout::Interleaved)?;
        let kr = apply_rope(&k3, &cr, &sr, RopeLayout::Interleaved)?;
        let q4 = qr
            .unsqueeze(0usize)?
            .transpose(1usize, 2usize)?
            .contiguous()?;
        let mut k4 = kr
            .unsqueeze(0usize)?
            .transpose(1usize, 2usize)?
            .contiguous()?;
        let mut v4 = self
            .to_v
            .forward(x2)?
            .reshape((seq_q, self.heads, hd))?
            .unsqueeze(0usize)?
            .transpose(1usize, 2usize)?
            .contiguous()?;

        let hd_f = num_traits::ToPrimitive::to_f64(&hd)
            .ok_or_else(|| Error::validation("hd to f64 overflow"))?;
        let sp = SdpaParams {
            key_valid: ctx.key_valid,
            scale: hd_f.powf(-0.5),
            q_chunk: ctx.q_chunk,
        };

        let run_prefill = |q4: &Tensor, k4: &Tensor, v4: &Tensor| -> Result<Tensor> {
            match ctx.segments {
                Some(segs) => segment_prefill_sdpa(q4, k4, v4, segs, ctx.prefix_len, &sp),
                None => {
                    let q_indices: Vec<usize> = (0..seq_q).collect();
                    let m = dense_block_causal_mask(
                        ctx.image_ids,
                        ctx.key_valid,
                        &q_indices,
                        k4.dims()[2],
                    )?;
                    sdpa_masked(q4, k4, v4, Some(&m), &sp)
                }
            }
        };

        let out = match mode {
            KvCacheMode::None => run_prefill(&q4, &k4, &v4)?,
            KvCacheMode::Extract => {
                if ctx.prefix_len == 0 || ctx.prefix_len > seq_q {
                    return Err(Error::validation("Extract prefix_len out of bounds"));
                }
                let c = cache
                    .ok_or_else(|| Error::conflict("Extract mode requires layer cache slot"))?;
                let kp = k4.narrow(2usize, 0, ctx.prefix_len)?.contiguous()?;
                let vp = v4.narrow(2usize, 0, ctx.prefix_len)?.contiguous()?;
                c.kv = Some((kp, vp));
                run_prefill(&q4, &k4, &v4)?
            }
            KvCacheMode::Cached => {
                let c = cache
                    .ok_or_else(|| Error::conflict("Cached mode requires layer cache slot"))?;
                let (ck, cv) = c.kv.as_ref().ok_or_else(|| {
                    Error::conflict("prefix KV cache entry not populated for Cached mode")
                })?;
                k4 = Tensor::cat(&[ck, &k4], 2usize)?.contiguous()?;
                v4 = Tensor::cat(&[cv, &v4], 2usize)?.contiguous()?;
                match ctx.key_valid {
                    Some(kv) => {
                        if kv.len() != k4.dims()[2] {
                            return Err(Error::validation(
                                "Cached key_valid length must equal full kv length",
                            ));
                        }
                        let mut mm = Vec::with_capacity(seq_q.saturating_mul(kv.len()));
                        for _ in 0..seq_q {
                            mm.extend_from_slice(kv);
                        }
                        sdpa_masked(&q4, &k4, &v4, Some(&mm), &sp)?
                    }
                    None => sdpa_masked(&q4, &k4, &v4, None, &sp)?,
                }
            }
        };
        let merged = out
            .transpose(1usize, 2usize)?
            .contiguous()?
            .reshape((seq_q, self.heads * hd))?;
        self.to_out.forward(&merged)
    }
}
