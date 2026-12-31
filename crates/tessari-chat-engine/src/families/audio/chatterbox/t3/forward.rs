//! Decoder forward execution with KV caching and tracked alignment attention heads.

use std::collections::BTreeMap;

use candle_core::{DType, Tensor};

use super::block::{linear_bias, rms_norm, validate_block_config, BlockWeights, CoreForwardOut};
use super::cache::{build_causal_mask, concat_kv, KvLayer, T3KvCache};
use super::config::T3Config;
use crate::error::{Error, Result};

struct PassCtx<'a> {
    cos: &'a Tensor,
    sin: &'a Tensor,
    mask: &'a Tensor,
    past: Option<&'a KvLayer>,
    track_head: Option<usize>,
    n_heads: usize,
    head_dim: usize,
}

fn softmax_last(x: &Tensor) -> candle_core::Result<Tensor> {
    let m = x.max_keepdim(candle_core::D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(candle_core::D::Minus1)?)
}

fn apply_rope_half(x4: &Tensor, cos_b: &Tensor, sin_b: &Tensor) -> Result<Tensor> {
    let d = x4.dims()[3];
    let half = d / 2;
    let x1 = x4.narrow(3, 0, half)?;
    let x2 = x4.narrow(3, half, half)?;
    let rot = Tensor::cat(&[x2.neg()?, x1], 3)?;
    Ok(x4
        .broadcast_mul(cos_b)?
        .broadcast_add(&rot.broadcast_mul(sin_b)?)?)
}

fn block_forward(
    x: &Tensor,
    w: &BlockWeights,
    cfg: &T3Config,
    ctx: &PassCtx<'_>,
) -> Result<(Tensor, KvLayer, Option<Vec<f32>>)> {
    let d = x.dims();
    let (b_sz, q_len) = (d[0], d[1]);
    let h = rms_norm(x, &w.in_ln_w, cfg.rms_eps)?;
    let q = linear_bias(&h, &w.q_w, None)?;
    let k = linear_bias(&h, &w.k_w, None)?;
    let v = linear_bias(&h, &w.v_w, None)?;

    let q4 = q
        .reshape((b_sz, q_len, ctx.n_heads, ctx.head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let k4 = k
        .reshape((b_sz, q_len, cfg.num_kv_heads, ctx.head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let v4 = v
        .reshape((b_sz, q_len, cfg.num_kv_heads, ctx.head_dim))?
        .transpose(1, 2)?
        .contiguous()?;

    let q_rot = apply_rope_half(&q4, ctx.cos, ctx.sin)?;
    let k_rot = apply_rope_half(&k4, ctx.cos, ctx.sin)?;
    let kv = concat_kv(ctx.past, &k_rot, &v4)?;

    let scale_f = num_traits::ToPrimitive::to_f64(&ctx.head_dim)
        .unwrap_or(64.0)
        .powf(-0.5);
    let k_t = kv.k.transpose(2, 3)?;
    let scores = q_rot
        .matmul(&k_t)?
        .affine(scale_f, 0.0)?
        .broadcast_add(ctx.mask)?;
    let probs = softmax_last(&scores.to_dtype(DType::F32)?)?;
    let attn =
        probs
            .matmul(&kv.v)?
            .transpose(1, 2)?
            .reshape((b_sz, q_len, ctx.n_heads * ctx.head_dim))?;
    let o = linear_bias(&attn, &w.o_w, None)?;
    let x1 = x.broadcast_add(&o)?;

    let h2 = rms_norm(&x1, &w.post_ln_w, cfg.rms_eps)?;
    let g = linear_bias(&h2, &w.gate_w, None)?.silu()?;
    let u = linear_bias(&h2, &w.up_w, None)?;
    let mlp = linear_bias(&g.broadcast_mul(&u)?, &w.down_w, None)?;
    let out = x1.broadcast_add(&mlp)?;

    let tracked = match ctx.track_head {
        Some(h_idx) => {
            let kv_len = kv.k.dims()[2];
            let mat = probs
                .narrow(0, 0, 1)?
                .narrow(1, h_idx, 1)?
                .reshape(q_len * kv_len)?
                .to_vec1::<f32>()?;
            Some(mat)
        }
        None => None,
    };
    Ok((out, kv, tracked))
}

/// Runs pre-norm decoder blocks with KV caching and final RMSNorm on batch-first embeddings.
pub fn decoder_forward(
    blocks: &[BlockWeights],
    final_norm_w: &Tensor,
    config: &T3Config,
    inputs_embeds: &Tensor,
    past: Option<&T3KvCache>,
    track_heads: Option<&[(usize, usize)]>,
) -> Result<CoreForwardOut> {
    validate_block_config(blocks, config)?;
    let d = inputs_embeds.dims();
    let model_dim = config
        .n_heads
        .checked_mul(config.head_dim)
        .ok_or_else(|| Error::validation("model_dim overflow"))?;
    if d.len() != 3 || d[2] != model_dim || d[1] == 0 {
        return Err(Error::validation(
            "decoder_forward expects inputs_embeds [B, q_len, hidden]",
        ));
    }
    let past_len = match past {
        Some(p) => {
            if p.layers.len() != blocks.len() {
                return Err(Error::validation("past KV cache layer count mismatch"));
            }
            p.layers[0].k.dims()[2]
        }
        None => 0,
    };
    let (cos, sin) = super::block::build_rope_tables(
        &config.inv_freq,
        past_len,
        d[1],
        config.head_dim,
        inputs_embeds.device(),
    )?;
    let mask = build_causal_mask(past_len, d[1], inputs_embeds.device())?;

    let mut h = inputs_embeds.clone();
    let mut new_layers = Vec::with_capacity(blocks.len());
    let mut captured: BTreeMap<usize, Vec<f32>> = BTreeMap::new();

    for (li, bw) in blocks.iter().enumerate() {
        let track_head = track_heads.and_then(|th| {
            th.iter()
                .find(|(layer_idx, _)| *layer_idx == li)
                .map(|(_, h_idx)| *h_idx)
        });
        let ctx = PassCtx {
            cos: &cos,
            sin: &sin,
            mask: &mask,
            past: past.map(|p| &p.layers[li]),
            track_head,
            n_heads: config.n_heads,
            head_dim: config.head_dim,
        };
        let (next_h, kv_new, tr) = block_forward(&h, bw, config, &ctx)?;
        h = next_h;
        new_layers.push(kv_new);
        if let Some(mat) = tr {
            captured.insert(li, mat);
        }
    }

    let mut tracked_attn = Vec::new();
    if let Some(th) = track_heads {
        for (layer_idx, _) in th {
            match captured.get(layer_idx) {
                Some(m) => tracked_attn.push(m.clone()),
                None => {
                    return Err(Error::validation(
                        "requested track_heads layer not captured",
                    ));
                }
            }
        }
    }

    let last_hidden = rms_norm(&h, final_norm_w, config.rms_eps)?;
    Ok(CoreForwardOut {
        last_hidden,
        cache: T3KvCache { layers: new_layers },
        tracked_attn,
    })
}
