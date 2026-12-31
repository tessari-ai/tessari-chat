//! Causal 3D convolutions, channel L2 norm, residual blocks, spatial attention and stream cache.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::ops::Conv3dParams;

use super::im2col_band::{conv2d_im2col_bounded, conv3d_budgeted, VAE_IM2COL_BUDGET_BYTES};
use super::plan::{AttentionSpec, CausalConvSpec, Conv2dSpec, ResidualSpec};
use super::weights::WanVaeWeights;

/// Number of input frames cached per causal convolution slot.
pub(crate) const CACHE_T: usize = 2;

/// Entry stored in a streaming temporal feature cache slot.
#[derive(Clone, Debug)]
pub(crate) enum CacheEntry {
    Tensor(Tensor),
    Rep,
}

/// Per-module streaming cache and running module slot index for one input chunk.
#[derive(Debug)]
pub(crate) struct StreamState {
    pub slots: Vec<Option<CacheEntry>>,
    pub feat_idx: usize,
}

impl StreamState {
    pub(crate) fn new(num_slots: usize) -> Self {
        Self {
            slots: vec![None; num_slots],
            feat_idx: 0,
        }
    }
}

pub(crate) fn ensure_finite(x: &Tensor, label: &str) -> Result<()> {
    let vals = x
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation(format!(
            "{label} contains non-finite values"
        )));
    }
    Ok(())
}

pub(crate) fn ensure_channels(x: &Tensor, expected: usize, label: &str) -> Result<()> {
    let got = x.dims().get(1).copied();
    if got != Some(expected) {
        return Err(Error::validation(format!(
            "{label}: expected {expected} channels, got {got:?}"
        )));
    }
    Ok(())
}

pub(crate) fn rms_norm(x: &Tensor, gamma: &Tensor) -> Result<Tensor> {
    if x.rank() < 2 {
        return Err(Error::validation("rms_norm expects channel axis 1"));
    }
    let c = x.dims()[1];
    if gamma.dims().first().copied() != Some(c) {
        return Err(Error::validation(format!(
            "rms_norm gamma shape {:?} mismatches channels {c}",
            gamma.dims()
        )));
    }
    let xf = x.to_dtype(DType::F32)?;
    let l2 = xf.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12f32, 1e30f32)?;
    let scale = c
        .to_f64()
        .ok_or_else(|| Error::validation("rms_norm dim f64 conversion"))?
        .sqrt();
    let y = xf.broadcast_div(&l2)?.affine(scale, 0.0)?;
    Ok(y.broadcast_mul(&gamma.to_dtype(DType::F32)?)?)
}

pub(crate) fn conv3d_causal_raw(
    x: &Tensor,
    prev_cache: Option<&Tensor>,
    wt: &WanVaeWeights,
    spec: &CausalConvSpec,
) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() != 5 {
        return Err(Error::validation("causal conv3d expects rank-5 input"));
    }
    let xp = if spec.causal_left_pad > 0 {
        let prev_len = match prev_cache {
            Some(pc) => {
                if pc.dims()[1] != dims[1] {
                    return Err(Error::validation("causal cache channel mismatch"));
                }
                pc.dims()[2]
            }
            None => 0,
        };
        let pad_needed = spec.causal_left_pad.saturating_sub(prev_len);
        let zero_t = if pad_needed > 0 {
            Some(Tensor::zeros(
                (dims[0], dims[1], pad_needed, dims[3], dims[4]),
                DType::F32,
                x.device(),
            )?)
        } else {
            None
        };
        let mut refs: Vec<&Tensor> = Vec::with_capacity(3);
        if let Some(z) = &zero_t {
            refs.push(z);
        }
        if let Some(pc) = prev_cache {
            refs.push(pc);
        }
        refs.push(x);
        Tensor::cat(&refs, 2)?
    } else {
        x.clone()
    };
    let w = wt.get(&format!("{}.weight", spec.prefix))?;
    let b = wt.get(&format!("{}.bias", spec.prefix))?;
    let params = Conv3dParams::new(spec.stride_t, spec.stride_hw, 0, 0, spec.pad_hw);
    conv3d_budgeted(&xp, w, Some(b), &params, VAE_IM2COL_BUDGET_BYTES)
}

pub(crate) fn cached_causal_conv(
    wt: &WanVaeWeights,
    spec: &CausalConvSpec,
    x: &Tensor,
    stream: &mut Option<StreamState>,
) -> Result<Tensor> {
    let mut prev: Option<Tensor> = None;
    if let Some(st) = stream.as_mut() {
        let idx = st.feat_idx;
        st.feat_idx = idx
            .checked_add(1)
            .ok_or_else(|| Error::validation("feat_idx overflow"))?;
        let nslots = st.slots.len();
        if idx >= nslots {
            return Err(Error::validation(format!(
                "cache slot {idx} out of bounds {nslots}"
            )));
        }
        let slot = st
            .slots
            .get_mut(idx)
            .ok_or_else(|| Error::validation("cache slot access failed"))?;
        match slot.take() {
            None => {}
            Some(CacheEntry::Tensor(t)) => prev = Some(t),
            Some(CacheEntry::Rep) => {
                return Err(Error::validation(
                    "unexpected Rep marker in causal conv cache slot",
                ));
            }
        }
        let t = x.dims()[2];
        let clen = t.min(CACHE_T);
        let cnew = x.narrow(2, t - clen, clen)?.contiguous()?;
        st.slots[idx] = Some(CacheEntry::Tensor(cnew));
    }
    conv3d_causal_raw(x, prev.as_ref(), wt, spec)
}

pub(crate) fn conv2d_run(wt: &WanVaeWeights, spec: &Conv2dSpec, x4: &Tensor) -> Result<Tensor> {
    let extra = if spec.bottom_right_extra_pad {
        1usize
    } else {
        0usize
    };
    let right_pad = spec
        .pad
        .checked_add(extra)
        .ok_or_else(|| Error::validation("right pad overflow"))?;
    let xp = x4
        .pad_with_zeros(2, spec.pad, right_pad)?
        .pad_with_zeros(3, spec.pad, right_pad)?;
    let w = wt.get(&format!("{}.weight", spec.prefix))?;
    let b = wt.get(&format!("{}.bias", spec.prefix))?;
    if b.elem_count() != spec.out_c {
        return Err(Error::validation("conv2d bias channel count mismatch"));
    }
    let y = conv2d_im2col_bounded(&xp, w, spec.stride, VAE_IM2COL_BUDGET_BYTES)?;
    let bb = b.to_dtype(y.dtype())?.reshape((1, spec.out_c, 1, 1))?;
    Ok(y.broadcast_add(&bb)?)
}

pub(crate) fn to_frame_batch(x: &Tensor) -> Result<(Tensor, usize, usize)> {
    let d = x.dims();
    if d.len() != 5 {
        return Err(Error::validation(
            "to_frame_batch expects rank 5 [B,C,T,H,W]",
        ));
    }
    let (b, c, t, h, w) = (d[0], d[1], d[2], d[3], d[4]);
    let bt = b
        .checked_mul(t)
        .ok_or_else(|| Error::validation("b*t overflow"))?;
    let x4 = x.transpose(1, 2)?.contiguous()?.reshape((bt, c, h, w))?;
    Ok((x4, b, t))
}

pub(crate) fn from_frame_batch(x4: &Tensor, b: usize, t: usize) -> Result<Tensor> {
    let d = x4.dims();
    if d.len() != 4
        || d[0]
            != b.checked_mul(t)
                .ok_or_else(|| Error::validation("b*t overflow"))?
    {
        return Err(Error::validation("from_frame_batch shape mismatch"));
    }
    let (c, h, w) = (d[1], d[2], d[3]);
    Ok(x4.reshape((b, t, c, h, w))?.transpose(1, 2)?.contiguous()?)
}

pub(crate) use super::attention::slice_attention;

pub(crate) fn residual_block(
    wt: &WanVaeWeights,
    spec: &ResidualSpec,
    x: &Tensor,
    stream: &mut Option<StreamState>,
) -> Result<Tensor> {
    ensure_channels(x, spec.in_c, &spec.prefix)?;
    let n0 = wt.get(&spec.norm0_gamma)?;
    let n1 = wt.get(&spec.norm1_gamma)?;
    let h0 = rms_norm(x, n0)?.silu()?;
    let h1 = cached_causal_conv(wt, &spec.c1, &h0, stream)?;
    let h2 = rms_norm(&h1, n1)?.silu()?;
    let ff = cached_causal_conv(wt, &spec.c2, &h2, stream)?;
    let sc = match &spec.shortcut {
        Some(s) => cached_causal_conv(wt, s, x, stream)?,
        None => x.clone(),
    };
    Ok(ff.broadcast_add(&sc)?)
}

pub(crate) fn attention_block(
    wt: &WanVaeWeights,
    spec: &AttentionSpec,
    x: &Tensor,
) -> Result<Tensor> {
    ensure_channels(x, spec.dim, &spec.prefix)?;
    let (x4, b, t) = to_frame_batch(x)?;
    let xn = rms_norm(&x4, wt.get(&spec.norm_gamma)?)?;
    let qkv = conv2d_run(wt, &spec.qkv, &xn)?;
    if qkv.dims()[1] != spec.dim * 3 {
        return Err(Error::validation("attention qkv channel count mismatch"));
    }
    let c = spec.dim;
    let q = qkv.narrow(1, 0, c)?;
    let k = qkv.narrow(1, c, c)?;
    let v = qkv.narrow(1, 2 * c, c)?;
    let att = slice_attention(&q, &k, &v)?;
    let proj = conv2d_run(wt, &spec.proj, &att)?;
    let proj5 = from_frame_batch(&proj, b, t)?;
    Ok(proj5.broadcast_add(x)?)
}
