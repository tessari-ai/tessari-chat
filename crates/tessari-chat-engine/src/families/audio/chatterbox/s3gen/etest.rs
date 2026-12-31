//! Deterministic synthetic tiny weight builders for non-ignored CFM/encoder unit tests.

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use super::encoder::{FlowEncoder, LinearSub};
use super::estimator::{ConditionalEstimator, DownStage, EstDims, MidStage, ResnetW, UpStage};
use super::relattn::{RelLayer, RelSelfAttention};
use super::transformer::BasicTfBlock;
use crate::error::Result;
use crate::families::audio::chatterbox::ops::{ConvW, LinW, LnW};

fn tvec(dims: &[usize], salt: usize, dev: &Device) -> Result<Tensor> {
    let n: usize = dims.iter().product();
    let vals: Vec<f32> = (0..n)
        .map(|i| {
            let raw = ((i * 37 + salt * 23) % 41).to_f32().unwrap_or(0.0) - 20.0;
            raw * 0.03
        })
        .collect();
    Ok(Tensor::from_vec(vals, dims.to_vec(), dev)?)
}

fn ln1(n: usize, eps: f64, dev: &Device) -> LnW {
    LnW {
        w: Tensor::from_vec(vec![1.0f32; n], n, dev).expect("ln w"),
        b: Tensor::zeros(n, DType::F32, dev).expect("ln b"),
        eps,
    }
}

fn lnw(n: usize, salt: usize, eps: f64, dev: &Device) -> Result<LnW> {
    Ok(LnW {
        w: Tensor::from_vec(vec![1.0f32; n], n, dev)?,
        b: tvec(&[n], salt, dev)?,
        eps,
    })
}

fn linw(out_c: usize, in_c: usize, bias: bool, salt: usize, dev: &Device) -> Result<LinW> {
    Ok(LinW {
        w: tvec(&[out_c, in_c], salt, dev)?,
        b: if bias {
            Some(tvec(&[out_c], salt + 1, dev)?)
        } else {
            None
        },
    })
}

fn convw(out_c: usize, in_c: usize, k: usize, salt: usize, dev: &Device) -> Result<ConvW> {
    Ok(ConvW {
        w: tvec(&[out_c, in_c, k], salt, dev)?,
        b: Some(tvec(&[out_c], salt + 1, dev)?),
    })
}

fn tf_block(
    dim: usize,
    ff: usize,
    heads: usize,
    hd: usize,
    salt: usize,
    dev: &Device,
) -> Result<BasicTfBlock> {
    let inner = heads * hd;
    Ok(BasicTfBlock {
        norm1: lnw(dim, salt, 1e-5, dev)?,
        to_q: linw(inner, dim, false, salt + 2, dev)?,
        to_k: linw(inner, dim, false, salt + 4, dev)?,
        to_v: linw(inner, dim, false, salt + 6, dev)?,
        to_out: linw(dim, inner, true, salt + 8, dev)?,
        norm3: lnw(dim, salt + 10, 1e-5, dev)?,
        ff_proj: linw(ff, dim, true, salt + 12, dev)?,
        ff_out: linw(dim, ff, true, salt + 14, dev)?,
        heads,
        head_dim: hd,
    })
}

fn resnet(cin: usize, cout: usize, t_emb: usize, salt: usize, dev: &Device) -> Result<ResnetW> {
    Ok(ResnetW {
        b1_c: convw(cout, cin, 3, salt, dev)?,
        b1_n: lnw(cout, salt + 2, 1e-5, dev)?,
        b2_c: convw(cout, cout, 3, salt + 4, dev)?,
        b2_n: lnw(cout, salt + 6, 1e-5, dev)?,
        mlp: linw(cout, t_emb, true, salt + 8, dev)?,
        res_c: convw(cout, cin, 1, salt + 10, dev)?,
    })
}

pub(crate) fn build_tiny_estimator(device: &Device) -> Result<ConditionalEstimator> {
    let mel_c = 8usize;
    let hid = 16usize;
    let t_sin = 4 * mel_c;
    let t_emb = 4 * hid;
    let ff = 4 * hid;
    let (heads, hd) = (2usize, 8usize);
    Ok(ConditionalEstimator {
        dims: EstDims {
            mel_c,
            t_sin_dim: t_sin,
            heads,
            head_dim: hd,
        },
        time_l1: linw(t_emb, t_sin, true, 1, device)?,
        time_l2: linw(t_emb, t_emb, true, 20, device)?,
        down_blocks: vec![DownStage {
            resnet: resnet(4 * mel_c, hid, t_emb, 40, device)?,
            tfs: (0..2)
                .map(|i| tf_block(hid, ff, heads, hd, 60 + i * 20, device))
                .collect::<Result<Vec<_>>>()?,
            downsample: convw(hid, hid, 3, 110, device)?,
        }],
        mid_blocks: vec![MidStage {
            resnet: resnet(hid, hid, t_emb, 130, device)?,
            tfs: (0..2)
                .map(|i| tf_block(hid, ff, heads, hd, 150 + i * 20, device))
                .collect::<Result<Vec<_>>>()?,
        }],
        up_blocks: vec![UpStage {
            resnet: resnet(2 * hid, hid, t_emb, 200, device)?,
            tfs: (0..2)
                .map(|i| tf_block(hid, ff, heads, hd, 220 + i * 20, device))
                .collect::<Result<Vec<_>>>()?,
            upsample: convw(hid, hid, 3, 270, device)?,
        }],
        fb_c: convw(hid, hid, 3, 290, device)?,
        fb_n: lnw(hid, 300, 1e-5, device)?,
        final_proj: convw(mel_c, hid, 1, 310, device)?,
    })
}

pub(crate) fn build_tiny_encoder(device: &Device) -> Result<FlowEncoder> {
    let d = 32usize;
    let mk_sub = |s: usize| -> Result<LinearSub> {
        Ok(LinearSub {
            lin: linw(d, d, true, s, device)?,
            ln: lnw(d, s + 5, 1e-5, device)?,
        })
    };
    let mk_layer = |s: usize| -> Result<RelLayer> {
        Ok(RelLayer {
            norm_mha: ln1(d, 1e-12, device),
            self_attn: RelSelfAttention {
                linear_q: linw(d, d, true, s, device)?,
                linear_k: linw(d, d, true, s + 5, device)?,
                linear_v: linw(d, d, true, s + 10, device)?,
                linear_out: linw(d, d, true, s + 15, device)?,
                linear_pos_w: tvec(&[d, d], s + 20, device)?,
                pos_bias_u: tvec(&[4, 8], s + 25, device)?,
                pos_bias_v: tvec(&[4, 8], s + 30, device)?,
                heads: 4,
                d_k: 8,
            },
            norm_ff: ln1(d, 1e-12, device),
            ff_w1: linw(4 * d, d, true, s + 35, device)?,
            ff_w2: linw(d, 4 * d, true, s + 40, device)?,
        })
    };
    Ok(FlowEncoder {
        embed: mk_sub(1)?,
        pre_c1: convw(d, d, 4, 5, device)?,
        pre_c2: convw(d, d, 3, 8, device)?,
        encoders: vec![mk_layer(20)?],
        up_conv: tvec(&[d, d, 5], 80, device)?,
        up_bias: tvec(&[d], 90, device)?,
        up_embed: mk_sub(100)?,
        up_encoders: vec![mk_layer(120)?],
        after_norm: lnw(d, 160, 1e-5, device)?,
        d_model: d,
    })
}
