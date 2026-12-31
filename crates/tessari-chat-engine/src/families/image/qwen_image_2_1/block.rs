//! Parameter-free LayerNorm, RMSNorm variants, modulation row selection and `DiTBlock`.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};
use crate::families::image::qwen_te::rows::gather_rows;
use crate::ops::LinearLayer;

use super::attention::{Attention, AttnContext};
use super::kv_cache::{KvCacheMode, LayerKvCache};

fn last_dim_view(w: &Tensor, x: &Tensor) -> Result<Tensor> {
    let rank = x.rank();
    let last = rank
        .checked_sub(1)
        .ok_or_else(|| Error::validation("norm input must have rank >= 1"))?;
    let n = w.elem_count();
    if x.dims()[last] != n {
        return Err(Error::validation("norm weight count != input last dim"));
    }
    let mut shape = vec![1usize; rank];
    shape[last] = n;
    Ok(w.to_dtype(DType::F32)?
        .to_device(x.device())?
        .reshape(shape.as_slice())?)
}

/// Parameter-free LayerNorm over last dimension with biased variance `mean((x-mu)^2)` in F32.
pub fn layer_norm_no_affine(x: &Tensor, eps: f64) -> Result<Tensor> {
    let last = x
        .rank()
        .checked_sub(1)
        .ok_or_else(|| Error::validation("layer_norm rank >= 1 required"))?;
    let xf = x.to_dtype(DType::F32)?;
    let mu = xf.mean_keepdim(last)?;
    let diff = xf.broadcast_sub(&mu)?;
    let var = diff.sqr()?.mean_keepdim(last)?;
    let inv_std = var.affine(1.0, eps)?.sqrt()?.recip()?;
    Ok(diff.broadcast_mul(&inv_std)?.to_dtype(x.dtype())?)
}

/// Standard RMSNorm `x * rsqrt(mean(x^2)+eps) * weight` (`norm_q`/`norm_k`, weight stored ~1).
pub fn weighted_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let last = x
        .rank()
        .checked_sub(1)
        .ok_or_else(|| Error::validation("rms_norm rank >= 1 required"))?;
    let xf = x.to_dtype(DType::F32)?;
    let inv = xf
        .sqr()?
        .mean_keepdim(last)?
        .affine(1.0, eps)?
        .sqrt()?
        .recip()?;
    let wv = last_dim_view(weight, &xf)?;
    Ok(xf
        .broadcast_mul(&inv)?
        .broadcast_mul(&wv)?
        .to_dtype(x.dtype())?)
}

/// Zero-centered RMSNorm `x * rsqrt(mean(x^2)+eps) * (weight + 1)` (`txt_in.text_norm`).
pub fn zero_center_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let wp1 = weight.affine(1.0, 1.0)?;
    weighted_rms_norm(x, &wp1, eps)
}

/// Select modulation rows per token: row `0` for `true` (target) and last row (`1` for batch 1 `t=0`) for `false`.
/// With `None` mask returns 1-row slice (`params` row 0) suitable for broadcasting.
pub fn select_modulation_rows(
    params: &Tensor,
    target_token_mask: Option<&[bool]>,
) -> Result<Tensor> {
    if params.rank() != 2 || params.dims()[0] == 0 {
        return Err(Error::validation("modulation params must be non-empty 2D"));
    }
    match target_token_mask {
        Some(mask) => {
            if params.dims()[0] < 2 {
                return Err(Error::validation(
                    "causal modulation needs at least 2 rows [t, t=0]",
                ));
            }
            let zero_row = u32::try_from(
                params.dims()[0]
                    .checked_sub(1)
                    .ok_or_else(|| Error::validation("params rows underflow"))?,
            )
            .map_err(|_| Error::validation("zero row u32"))?;
            let mut idx = Vec::with_capacity(mask.len());
            for &is_target in mask {
                idx.push(if is_target { 0u32 } else { zero_row });
            }
            gather_rows(params, &idx)
        }
        None => Ok(params.narrow(0usize, 0, 1)?.contiguous()?),
    }
}

/// Apply `x * (1 + selected_scale)` broadcast over sequence tokens.
pub fn modulate_scale(
    x: &Tensor,
    scale_params: &Tensor,
    target_token_mask: Option<&[bool]>,
) -> Result<Tensor> {
    let s = select_modulation_rows(scale_params, target_token_mask)?.to_device(x.device())?;
    let seq = x
        .rank()
        .checked_sub(2)
        .map(|axis| x.dims()[axis])
        .ok_or_else(|| Error::validation("modulate_scale expects rank >= 2 x"))?;
    if s.dims()[0] != 1 && s.dims()[0] != seq {
        return Err(Error::validation(
            "selected scale rows neither 1 nor sequence length",
        ));
    }
    Ok(x.broadcast_mul(&s.affine(1.0, 1.0)?)?)
}

/// Per-block modulation tensors (`mod1`, `mod2` of `[rows, 2*dim]` and optional target token mask).
pub(crate) struct BlockMods<'a> {
    pub(crate) mod1: &'a Tensor,
    pub(crate) mod2: &'a Tensor,
    pub(crate) target_token_mask: Option<&'a [bool]>,
}

/// Single Qwen-Image-2.1 DiT block (no per-block learned modulation weights).
pub(crate) struct DiTBlock {
    pub(crate) attn: Attention,
    pub(crate) mlp_gate: LinearLayer,
    pub(crate) mlp_proj: LinearLayer,
    pub(crate) mlp_out: LinearLayer,
    pub(crate) eps: f64,
    pub(crate) dim: usize,
}

impl DiTBlock {
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        mods: &BlockMods<'_>,
        ctx: &AttnContext<'_>,
        cache: Option<&mut LayerKvCache>,
        mode: KvCacheMode,
    ) -> Result<Tensor> {
        let tm = mods.target_token_mask;
        let mod1 = mods.mod1;
        let mod2 = mods.mod2;
        if mod1.rank() != 2 || mod1.dims()[1] != 2 * self.dim || mod2.dims() != mod1.dims() {
            return Err(Error::validation(
                "DiT block modulation slices must have last dim 2*dim",
            ));
        }
        let s1 = mod1.narrow(1usize, 0, self.dim)?;
        let g1 = mod1.narrow(1usize, self.dim, self.dim)?;
        let h1 = modulate_scale(&layer_norm_no_affine(x, self.eps)?, &s1, tm)?;
        let a = self.attn.forward(&h1, ctx, cache, mode)?;
        let g1_sel = select_modulation_rows(&g1, tm)?
            .to_device(x.device())?
            .tanh()?;
        let x2 = x.broadcast_add(&g1_sel.broadcast_mul(&a)?)?;
        drop(a);
        drop(g1_sel);
        drop(h1);

        let s2 = mod2.narrow(1usize, 0, self.dim)?;
        let g2 = mod2.narrow(1usize, self.dim, self.dim)?;
        let h2 = modulate_scale(&layer_norm_no_affine(&x2, self.eps)?, &s2, tm)?;
        let prod = {
            let gate = self.mlp_gate.forward(&h2)?.silu()?;
            let proj = self.mlp_proj.forward(&h2)?;
            gate.broadcast_mul(&proj)?
        };
        drop(h2);
        let mlp = self.mlp_out.forward(&prod)?;
        drop(prod);
        let g2_sel = select_modulation_rows(&g2, tm)?
            .to_device(x.device())?
            .tanh()?;
        Ok(x2.broadcast_add(&g2_sel.broadcast_mul(&mlp)?)?)
    }
}
