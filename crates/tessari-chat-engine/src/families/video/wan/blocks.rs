//! AdaLN modulation order, normalization primitives and Wan DiT attention block forward.

use candle_core::{DType, Tensor, D};

use crate::error::{Error, Result};
use crate::ops::attention::{chunked_sdpa, SdpaChunkConfig};
use crate::ops::LinearLayer;

use super::config::WanDitConfig;
use super::rope::apply_wan_rope;

/// Six AdaLN modulation vectors in exact block parameter order.
#[cfg(test)]
pub(crate) const MODULATION_ORDER: [&str; 6] = [
    "shift_msa",
    "scale_msa",
    "gate_msa",
    "shift_mlp",
    "scale_mlp",
    "gate_mlp",
];

pub(crate) fn layer_norm_free(x: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let m = xf.mean_keepdim(D::Minus1)?;
    let xc = xf.broadcast_sub(&m)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xc.broadcast_div(&var.affine(1.0, eps)?.sqrt()?)?)
}

pub(crate) fn layer_norm_affine(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let dev = x.device();
    let y = layer_norm_free(x, eps)?;
    let wf = weight.to_device(dev)?.to_dtype(DType::F32)?;
    let bf = bias.to_device(dev)?.to_dtype(DType::F32)?;
    Ok(y.broadcast_mul(&wf)?.broadcast_add(&bf)?)
}

pub(crate) fn rms_norm_affine(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let ms = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = ms.affine(1.0, eps)?.sqrt()?.recip()?;
    let wf = weight.to_device(x.device())?.to_dtype(DType::F32)?;
    Ok(xf.broadcast_mul(&inv)?.broadcast_mul(&wf)?)
}

pub(crate) fn modulate_shift_scale(
    normed: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
) -> Result<Tensor> {
    Ok(normed
        .broadcast_mul(&scale.affine(1.0, 1.0)?)?
        .broadcast_add(shift)?)
}

pub(crate) struct BlockWeights {
    pub(crate) sa_q: LinearLayer,
    pub(crate) sa_k: LinearLayer,
    pub(crate) sa_v: LinearLayer,
    pub(crate) sa_o: LinearLayer,
    pub(crate) sa_nq: Tensor,
    pub(crate) sa_nk: Tensor,
    pub(crate) sa_nq_diff: Option<Tensor>,
    pub(crate) sa_nk_diff: Option<Tensor>,
    pub(crate) ca_q: LinearLayer,
    pub(crate) ca_k: LinearLayer,
    pub(crate) ca_v: LinearLayer,
    pub(crate) ca_o: LinearLayer,
    pub(crate) ca_nq: Tensor,
    pub(crate) ca_nk: Tensor,
    pub(crate) ca_nq_diff: Option<Tensor>,
    pub(crate) ca_nk_diff: Option<Tensor>,
    pub(crate) ffn0: LinearLayer,
    pub(crate) ffn2: LinearLayer,
    pub(crate) norm3_w: Option<Tensor>,
    pub(crate) norm3_b: Option<Tensor>,
    pub(crate) norm3_w_diff: Option<Tensor>,
    pub(crate) norm3_b_diff: Option<Tensor>,
    pub(crate) modulation: Tensor,
}

pub(crate) struct BlockContext<'a> {
    pub e0: &'a Tensor,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub context: &'a Tensor,
    pub strength: f32,
    pub sdpa_cfg: &'a SdpaChunkConfig,
}

fn norm_w_eff(
    base: &Tensor,
    diff: Option<&Tensor>,
    strength: f32,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let bf = base.to_device(device)?.to_dtype(DType::F32)?;
    match (diff, strength != 0.0) {
        (Some(d), true) => {
            let df = d
                .to_device(device)?
                .to_dtype(DType::F32)?
                .reshape(bf.dims())?
                .affine(f64::from(strength), 0.0)?;
            Ok(bf.broadcast_add(&df)?)
        }
        _ => Ok(bf),
    }
}

struct AttnRefs<'a> {
    q: &'a LinearLayer,
    k: &'a LinearLayer,
    v: &'a LinearLayer,
    o: &'a LinearLayer,
    nq: &'a Tensor,
    nk: &'a Tensor,
    qk_norm: bool,
    eps: f64,
    num_heads: usize,
    sdpa_cfg: &'a SdpaChunkConfig,
}

impl AttnRefs<'_> {
    fn self_attn(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let b = x.dims()[0];
        let l = x.dims()[1];
        let (n, hd) = (self.num_heads, x.dims()[2] / self.num_heads);
        let mut q = self.q.forward(x)?;
        let mut k = self.k.forward(x)?;
        if self.qk_norm {
            q = rms_norm_affine(&q, self.nq, self.eps)?;
            k = rms_norm_affine(&k, self.nk, self.eps)?;
        }
        let q4 = apply_wan_rope(&q.reshape((b, l, n, hd))?, cos, sin)?;
        let k4 = apply_wan_rope(&k.reshape((b, l, n, hd))?, cos, sin)?;
        let qt = q4.transpose(1, 2)?.contiguous()?;
        let kt = k4.transpose(1, 2)?.contiguous()?;
        let vt = self
            .v
            .forward(x)?
            .reshape((b, l, n, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let att = chunked_sdpa(&qt, &kt, &vt, None, self.sdpa_cfg)?;
        let flat = att.transpose(1, 2)?.contiguous()?.reshape((b, l, n * hd))?;
        self.o.forward(&flat)
    }

    fn cross_attn(&self, x: &Tensor, context: &Tensor) -> Result<Tensor> {
        let b = x.dims()[0];
        let l_q = x.dims()[1];
        let l_ctx = context.dims()[1];
        if context.dims()[0] != b {
            return Err(Error::validation("cross-attn batch size mismatch"));
        }
        let (n, hd) = (self.num_heads, x.dims()[2] / self.num_heads);
        let mut q = self.q.forward(x)?;
        let mut k = self.k.forward(context)?;
        if self.qk_norm {
            q = rms_norm_affine(&q, self.nq, self.eps)?;
            k = rms_norm_affine(&k, self.nk, self.eps)?;
        }
        let qt = q.reshape((b, l_q, n, hd))?.transpose(1, 2)?.contiguous()?;
        let kt = k
            .reshape((b, l_ctx, n, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let vt = self
            .v
            .forward(context)?
            .reshape((b, l_ctx, n, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let att = chunked_sdpa(&qt, &kt, &vt, None, self.sdpa_cfg)?;
        let flat = att
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l_q, n * hd))?;
        self.o.forward(&flat)
    }
}

pub(crate) fn block_forward(
    w: &BlockWeights,
    x: &Tensor,
    bctx: &BlockContext<'_>,
    cfg: &WanDitConfig,
) -> Result<Tensor> {
    let dt = x.dtype();
    let dev = x.device().clone();
    let xf = x.to_device(&dev)?.to_dtype(DType::F32)?;
    let b = xf.dims()[0];
    let d_model = cfg.dim;

    let mod_t = w
        .modulation
        .to_device(&dev)?
        .to_dtype(DType::F32)?
        .reshape((1, 1, 6, d_model))?;
    let e0_t = bctx
        .e0
        .to_device(&dev)?
        .to_dtype(DType::F32)?
        .reshape((b, 1, 6, d_model))?;
    let e_sum = mod_t.broadcast_add(&e0_t)?;
    let mut ep: Vec<Tensor> = Vec::with_capacity(6);
    for k in 0..6 {
        ep.push(e_sum.narrow(2, k, 1)?.squeeze(2)?.contiguous()?);
    }
    if ep.len() != 6 {
        return Err(Error::validation("expected 6 modulation slices"));
    }

    let sa_nq = norm_w_eff(&w.sa_nq, w.sa_nq_diff.as_ref(), bctx.strength, &dev)?;
    let sa_nk = norm_w_eff(&w.sa_nk, w.sa_nk_diff.as_ref(), bctx.strength, &dev)?;
    let sa_refs = AttnRefs {
        q: &w.sa_q,
        k: &w.sa_k,
        v: &w.sa_v,
        o: &w.sa_o,
        nq: &sa_nq,
        nk: &sa_nk,
        qk_norm: cfg.qk_norm,
        eps: cfg.eps,
        num_heads: cfg.num_heads,
        sdpa_cfg: bctx.sdpa_cfg,
    };

    // MODULATION_ORDER: [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
    let h1 = layer_norm_free(&xf, cfg.eps)?;
    let hm1 = modulate_shift_scale(&h1, &ep[0], &ep[1])?;
    let sa_out = sa_refs
        .self_attn(&hm1, bctx.cos, bctx.sin)?
        .to_dtype(DType::F32)?;
    let x1 = xf.broadcast_add(&sa_out.broadcast_mul(&ep[2])?)?;

    let h3 = match (&w.norm3_w, &w.norm3_b) {
        (Some(nw), Some(nb)) if cfg.cross_attn_norm => {
            let nw_eff = norm_w_eff(nw, w.norm3_w_diff.as_ref(), bctx.strength, &dev)?;
            let nb_eff = norm_w_eff(nb, w.norm3_b_diff.as_ref(), bctx.strength, &dev)?;
            layer_norm_affine(&x1, &nw_eff, &nb_eff, cfg.eps)?
        }
        _ => layer_norm_free(&x1, cfg.eps)?,
    };

    let ca_nq = norm_w_eff(&w.ca_nq, w.ca_nq_diff.as_ref(), bctx.strength, &dev)?;
    let ca_nk = norm_w_eff(&w.ca_nk, w.ca_nk_diff.as_ref(), bctx.strength, &dev)?;
    let ca_refs = AttnRefs {
        q: &w.ca_q,
        k: &w.ca_k,
        v: &w.ca_v,
        o: &w.ca_o,
        nq: &ca_nq,
        nk: &ca_nk,
        qk_norm: cfg.qk_norm,
        eps: cfg.eps,
        num_heads: cfg.num_heads,
        sdpa_cfg: bctx.sdpa_cfg,
    };
    let ca_out = ca_refs
        .cross_attn(&h3, bctx.context)?
        .to_dtype(DType::F32)?;
    let x2 = x1.broadcast_add(&ca_out)?;

    let h2 = layer_norm_free(&x2, cfg.eps)?;
    let hm2 = modulate_shift_scale(&h2, &ep[3], &ep[4])?;
    let f0 = w.ffn0.forward(&hm2)?.to_dtype(DType::F32)?.gelu()?;
    let ff = w.ffn2.forward(&f0)?.to_dtype(DType::F32)?;
    let x3 = x2.broadcast_add(&ff.broadcast_mul(&ep[5])?)?;
    Ok(x3.to_dtype(dt)?)
}
