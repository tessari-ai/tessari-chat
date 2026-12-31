//! Pre-norm transformer block for CFM estimator (self-attn with additive mask bias and erf GELU FF).

use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{softmax_last, LinW, LnW};

#[derive(Debug)]
pub(crate) struct BasicTfBlock {
    pub norm1: LnW,
    pub to_q: LinW,
    pub to_k: LinW,
    pub to_v: LinW,
    pub to_out: LinW,
    pub norm3: LnW,
    pub ff_proj: LinW,
    pub ff_out: LinW,
    pub heads: usize,
    pub head_dim: usize,
}

impl BasicTfBlock {
    pub(crate) fn forward(&self, hidden_states: &Tensor, attn_bias: &Tensor) -> Result<Tensor> {
        if hidden_states.dims().len() != 3 {
            return Err(Error::validation(
                "BasicTfBlock expects 3D [B, T, C] hidden states",
            ));
        }
        let d = hidden_states.dims();
        let (b_sz, t_len) = (d[0], d[1]);
        let inner = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::validation("attention inner dim overflow"))?;

        let h_norm = self.norm1.apply(hidden_states)?;
        let q = self.to_q.apply(&h_norm)?;
        let k = self.to_k.apply(&h_norm)?;
        let v = self.to_v.apply(&h_norm)?;

        let q4 = q
            .reshape((b_sz, t_len, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k4 = k
            .reshape((b_sz, t_len, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v4 = v
            .reshape((b_sz, t_len, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let hd_f = self.head_dim.to_f64().unwrap_or(64.0);
        let scores = q4
            .matmul(&k4.transpose(2, 3)?)?
            .affine(hd_f.powf(-0.5), 0.0)?
            .broadcast_add(&attn_bias.to_dtype(DType::F32)?)?;
        let probs = softmax_last(&scores)?;
        let ctx = probs
            .matmul(&v4)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_sz, t_len, inner))?;
        let attn_out = self.to_out.apply(&ctx)?;
        let h1 = hidden_states
            .to_dtype(DType::F32)?
            .broadcast_add(&attn_out)?;

        let h_ff = self.norm3.apply(&h1)?;
        let f1 = self.ff_proj.apply(&h_ff)?.gelu_erf()?;
        let ff_out = self.ff_out.apply(&f1)?;
        Ok(h1.broadcast_add(&ff_out)?)
    }

    /// Converts a `[B, 1, T]` 0/1 float mask to `[B, 1, 1, T]` additive bias (`0.0` valid, `-1e10` masked).
    pub(crate) fn mask_to_attn_bias(mask: &Tensor) -> Result<Tensor> {
        Ok(mask
            .to_dtype(DType::F32)?
            .affine(-1.0e10, 1.0e10)?
            .reshape((mask.dims()[0], 1, 1, mask.dims()[mask.dims().len() - 1]))?)
    }
}
