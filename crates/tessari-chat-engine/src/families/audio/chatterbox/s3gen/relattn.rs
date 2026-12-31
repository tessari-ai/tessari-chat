//! Relative-position self-attention and Conformer encoder layer (no conv/macaron module).

use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{softmax_last, LinW, LnW};

#[derive(Debug)]
pub(crate) struct RelSelfAttention {
    pub linear_q: LinW,
    pub linear_k: LinW,
    pub linear_v: LinW,
    pub linear_out: LinW,
    pub linear_pos_w: Tensor,
    pub pos_bias_u: Tensor,
    pub pos_bias_v: Tensor,
    pub heads: usize,
    pub d_k: usize,
}

fn rel_shift(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    let (b, h, t1, w) = (d[0], d[1], d[2], d[3]);
    let zp = Tensor::zeros((b, h, t1, 1), DType::F32, x.device())?;
    let xp = Tensor::cat(&[&zp, x], 3)?;
    let xp = xp
        .reshape((b, h, w.saturating_add(1), t1))?
        .narrow(2, 1, w)?
        .contiguous()?;
    Ok(xp.reshape((b, h, t1, w))?.narrow(3, 0, t1)?)
}

impl RelSelfAttention {
    pub(crate) fn forward(&self, x: &Tensor, mask: &Tensor, pos_emb: &Tensor) -> Result<Tensor> {
        let d = x.dims();
        let (b_sz, t_len) = (d[0], d[1]);
        let inner = self
            .heads
            .checked_mul(self.d_k)
            .ok_or_else(|| Error::validation("rel attn inner overflow"))?;

        let q = self.linear_q.apply(x)?;
        let k = self.linear_k.apply(x)?;
        let v = self.linear_v.apply(x)?;
        let q4 = q
            .reshape((b_sz, t_len, self.heads, self.d_k))?
            .transpose(1, 2)?
            .contiguous()?;
        let k4 = k
            .reshape((b_sz, t_len, self.heads, self.d_k))?
            .transpose(1, 2)?
            .contiguous()?;
        let v4 = v
            .reshape((b_sz, t_len, self.heads, self.d_k))?
            .transpose(1, 2)?
            .contiguous()?;

        let t_pos = pos_emb.dims()[pos_emb.dims().len() - 2];
        let p = crate::families::audio::chatterbox::ops::linear(pos_emb, &self.linear_pos_w, None)?;
        let p4 = p
            .reshape((pos_emb.dims()[0], t_pos, self.heads, self.d_k))?
            .transpose(1, 2)?
            .contiguous()?;

        let bu = self.pos_bias_u.reshape((1, self.heads, 1, self.d_k))?;
        let bv = self.pos_bias_v.reshape((1, self.heads, 1, self.d_k))?;
        let qu = q4.broadcast_add(&bu)?;
        let qv = q4.broadcast_add(&bv)?;
        let matrix_ac = qu.matmul(&k4.transpose(2, 3)?)?;
        let mut matrix_bd = qv.matmul(&p4.transpose(2, 3)?)?;
        if matrix_ac.dims() != matrix_bd.dims() {
            matrix_bd = rel_shift(&matrix_bd)?;
        }
        let dk_f = self.d_k.to_f64().unwrap_or(64.0);
        let mut scores = matrix_ac
            .broadcast_add(&matrix_bd)?
            .affine(dk_f.sqrt().recip(), 0.0)?;

        if mask.dims()[2] > 0 {
            let mf = mask.to_dtype(DType::F32)?;
            let md = mf.dims();
            let bias = mf.affine(-1.0, 1.0)?.affine(1.0e10, 0.0)?; // (1 - m) * 1e10
            let bias4 = bias.reshape((md[0], 1, 1, md[2]))?;
            scores = scores.broadcast_add(&bias4)?;
            let probs = softmax_last(&scores)?;
            let keep4 = mf.reshape((md[0], 1, 1, md[2]))?;
            let probs = probs.broadcast_mul(&keep4)?;
            let ctx = probs
                .matmul(&v4)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, t_len, inner))?;
            return self.linear_out.apply(&ctx);
        }

        let probs = softmax_last(&scores)?;
        let ctx = probs
            .matmul(&v4)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_sz, t_len, inner))?;
        self.linear_out.apply(&ctx)
    }
}

#[derive(Debug)]
pub(crate) struct RelLayer {
    pub norm_mha: LnW,
    pub self_attn: RelSelfAttention,
    pub norm_ff: LnW,
    pub ff_w1: LinW,
    pub ff_w2: LinW,
}

impl RelLayer {
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        chunk_mask: &Tensor,
        pos_emb: &Tensor,
    ) -> Result<Tensor> {
        let h = self.norm_mha.apply(x)?;
        let x_att = self.self_attn.forward(&h, chunk_mask, pos_emb)?;
        let x1 = x.broadcast_add(&x_att)?;
        let h2 = self.norm_ff.apply(&x1)?;
        let ff = self.ff_w2.apply(&self.ff_w1.apply(&h2)?.silu()?)?;
        Ok(x1.broadcast_add(&ff)?)
    }
}
