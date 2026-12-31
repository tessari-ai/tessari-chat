//! Upsample conformer encoder mapping speech-token embeddings to mel-rate features.

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use super::loader::PtLoader;
use super::relattn::{RelLayer, RelSelfAttention};
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{
    conv1d_op, leaky_relu_s, pad1d_zeros, ConvW, LinW, LnW,
};

pub(crate) fn non_pad_mask_f32(lengths: &[f32], max_len: usize, dev: &Device) -> Result<Tensor> {
    let b = lengths.len();
    let mut flat: Vec<f32> = Vec::with_capacity(b * max_len);
    for &len in lengths {
        for p in 0..max_len {
            let pf = p.to_f32().unwrap_or(0.0);
            flat.push(if pf < len { 1.0 } else { 0.0 });
        }
    }
    Ok(Tensor::from_vec(flat, (b, 1, max_len), dev)?)
}

pub(crate) fn rel_pos_emb(t_len: usize, d_model: usize, dev: &Device) -> Result<Tensor> {
    if t_len == 0 || d_model == 0 || !d_model.is_multiple_of(2) {
        return Err(Error::validation("rel_pos_emb invalid dims"));
    }
    let half = d_model / 2;
    let div_denom = d_model
        .to_f32()
        .ok_or_else(|| Error::validation("d_model f32"))?;
    let mut pos_emb_row = Vec::with_capacity(2 * t_len * d_model);
    for idx in 0..(2 * t_len - 1) {
        let rel_i = (t_len - 1).to_f32().unwrap_or(0.0) - idx.to_f32().unwrap_or(0.0);
        for i in 0..half {
            let two_i = i.to_f32().unwrap_or(0.0) * 2.0;
            let div = (-(10000.0f32.ln()) / div_denom * two_i).exp();
            pos_emb_row.push((rel_i * div).sin());
            pos_emb_row.push((rel_i * div).cos());
        }
    }
    Ok(Tensor::from_vec(
        pos_emb_row,
        (1, 2 * t_len - 1, d_model),
        dev,
    )?)
}

#[derive(Debug)]
pub(crate) struct LinearSub {
    pub lin: LinW,
    pub ln: LnW,
}

impl LinearSub {
    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let out = self.lin.apply(x)?;
        let normed = self.ln.apply(&out)?;
        let d_model = normed.dims()[2];
        let xscale = d_model.to_f32().unwrap_or(512.0).sqrt();
        let xs = normed.affine(f64::from(xscale), 0.0)?;
        let pos_emb = rel_pos_emb(x.dims()[1], d_model, x.device())?;
        Ok((xs, pos_emb))
    }
}

#[derive(Debug)]
pub struct FlowEncoder {
    pub(crate) embed: LinearSub,
    pub(crate) pre_c1: ConvW,
    pub(crate) pre_c2: ConvW,
    pub(crate) encoders: Vec<RelLayer>,
    pub(crate) up_conv: Tensor,
    pub(crate) up_bias: Tensor,
    pub(crate) up_embed: LinearSub,
    pub(crate) up_encoders: Vec<RelLayer>,
    pub(crate) after_norm: LnW,
    pub(crate) d_model: usize,
}

pub(crate) fn load_rel_layer(
    pl: &mut PtLoader<'_>,
    prefix: &str,
    heads: usize,
    d_k: usize,
) -> Result<RelLayer> {
    Ok(RelLayer {
        norm_mha: pl.ln(&format!("{prefix}.norm_mha"), 1e-12)?,
        self_attn: RelSelfAttention {
            linear_q: pl.lin(&format!("{prefix}.self_attn.linear_q"), true)?,
            linear_k: pl.lin(&format!("{prefix}.self_attn.linear_k"), true)?,
            linear_v: pl.lin(&format!("{prefix}.self_attn.linear_v"), true)?,
            linear_out: pl.lin(&format!("{prefix}.self_attn.linear_out"), true)?,
            linear_pos_w: pl.tensor(&format!("{prefix}.self_attn.linear_pos.weight"))?,
            pos_bias_u: pl.tensor(&format!("{prefix}.self_attn.pos_bias_u"))?,
            pos_bias_v: pl.tensor(&format!("{prefix}.self_attn.pos_bias_v"))?,
            heads,
            d_k,
        },
        norm_ff: pl.ln(&format!("{prefix}.norm_ff"), 1e-12)?,
        ff_w1: pl.lin(&format!("{prefix}.feed_forward.w_1"), true)?,
        ff_w2: pl.lin(&format!("{prefix}.feed_forward.w_2"), true)?,
    })
}

impl FlowEncoder {
    pub(crate) fn load_from_pt(pl: &mut PtLoader<'_>) -> Result<Self> {
        let ep = "flow.encoder";
        let embed = LinearSub {
            lin: pl.lin(&format!("{ep}.embed.out.0"), true)?,
            ln: pl.ln(&format!("{ep}.embed.out.1"), 1e-5)?,
        };
        let pre_c1 = pl.conv(&format!("{ep}.pre_lookahead_layer.conv1"), true)?;
        let pre_c2 = pl.conv(&format!("{ep}.pre_lookahead_layer.conv2"), true)?;
        let mut encoders = Vec::with_capacity(6);
        for i in 0..6 {
            encoders.push(load_rel_layer(pl, &format!("{ep}.encoders.{i}"), 8, 64)?);
        }
        let up_conv = pl.tensor(&format!("{ep}.up_layer.conv.weight"))?;
        let up_bias = pl.tensor(&format!("{ep}.up_layer.conv.bias"))?;
        let up_embed = LinearSub {
            lin: pl.lin(&format!("{ep}.up_embed.out.0"), true)?,
            ln: pl.ln(&format!("{ep}.up_embed.out.1"), 1e-5)?,
        };
        let mut up_encoders = Vec::with_capacity(4);
        for i in 0..4 {
            up_encoders.push(load_rel_layer(pl, &format!("{ep}.up_encoders.{i}"), 8, 64)?);
        }
        let after_norm = pl.ln(&format!("{ep}.after_norm"), 1e-5)?;
        Ok(Self {
            embed,
            pre_c1,
            pre_c2,
            encoders,
            up_conv,
            up_bias,
            up_embed,
            up_encoders,
            after_norm,
            d_model: 512,
        })
    }

    /// Builds tiny random-weight upsample encoder (`out_size = 32`) for unit tests.
    #[cfg(test)]
    pub(crate) fn synthetic_for_test(device: &Device) -> Result<Self> {
        super::etest::build_tiny_encoder(device)
    }

    /// Encodes `[B, T, out_size]` embeddings to upsampled `[B, 2T, out_size]` features and `[B, 1, 2T]` mask.
    pub fn forward(&self, x: &Tensor, lengths: &[i64]) -> Result<(Tensor, Tensor)> {
        let d = x.dims();
        if d.len() != 3 || d[2] != self.d_model || lengths.len() != d[0] {
            return Err(Error::validation(
                "FlowEncoder expects x [B, T, d_model] and lengths per batch",
            ));
        }
        let (b_sz, t_in) = (d[0], d[1]);
        let _ = b_sz;
        let dev = x.device().clone();
        let lens_f: Vec<f32> = lengths
            .iter()
            .map(|&l| l.max(0).to_f32().unwrap_or(0.0))
            .collect();

        let (mut xs, pos0) = self.embed.forward(x)?;
        let mut masks = non_pad_mask_f32(&lens_f, t_in, &dev)?;

        let xt = xs.transpose(1, 2)?.contiguous()?;
        let xr = pad1d_zeros(&xt, 0, 3)?;
        let c1 = self.pre_c1.conv1d(&xr, 1, 0, 1)?;
        let act = leaky_relu_s(&c1, 0.01)?;
        let al = pad1d_zeros(&act, 2, 0)?;
        let c2 = self.pre_c2.conv1d(&al, 1, 0, 1)?.transpose(1, 2)?;
        xs = c2.broadcast_add(&xs)?;

        for layer in &self.encoders {
            xs = layer.forward(&xs, &masks, &pos0)?;
        }

        let xs_t = xs.transpose(1, 2)?.contiguous()?;
        let up_len = t_in
            .checked_mul(2)
            .ok_or_else(|| Error::validation("upsample length overflow"))?;
        let idx: Vec<u32> = (0..up_len)
            .map(|j| u32::try_from(j / 2).map_err(|_| Error::validation("up index u32 overflow")))
            .collect::<Result<Vec<u32>>>()?;
        let idx_t = Tensor::from_vec(idx, up_len, &dev)?;
        let nearest = xs_t.index_select(&idx_t, 2)?;
        let padded = pad1d_zeros(&nearest, 4, 0)?;
        let up_x =
            conv1d_op(&padded, &self.up_conv, Some(&self.up_bias), 1, 0, 1)?.transpose(1, 2)?;
        let t_new = up_x.dims()[1];
        let lens_up: Vec<f32> = lengths
            .iter()
            .map(|&l| l.max(0).saturating_mul(2).to_f32().unwrap_or(0.0))
            .collect();
        masks = non_pad_mask_f32(&lens_up, t_new, &dev)?;

        let (up_xs, pos1) = self.up_embed.forward(&up_x)?;
        let mut xs = up_xs;
        for layer in &self.up_encoders {
            xs = layer.forward(&xs, &masks, &pos1)?;
        }
        let out = self.after_norm.apply(&xs)?;
        Ok((out, masks))
    }
}
