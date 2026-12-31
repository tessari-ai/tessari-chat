//! SAME transformer stack composition (medium, chunk-midpoint-shift and plain branches).

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

use super::geometry::{same_block_tokens, SfxSameConfig};
use super::units::{same_transformer_layer, SfxSameLayerWeights};

pub fn same_transformer_stack(
    hidden: &Tensor,
    layers: &[SfxSameLayerWeights],
    cfg: &SfxSameConfig,
) -> Result<Tensor> {
    if hidden.rank() != 3
        || hidden.dims()[2] != cfg.dim
        || layers.is_empty()
        || layers.len() != cfg.depth
    {
        return Err(Error::validation(
            "same_transformer_stack input or layer count mismatch",
        ));
    }
    cfg.validate()?;
    let batch = hidden.dims()[0];
    let l_total = hidden.dims()[1];
    let dim = cfg.dim;
    let s1 = cfg
        .stride
        .checked_add(1)
        .ok_or_else(|| Error::validation("stride+1"))?;
    let graph_latents = l_total
        .checked_div(s1)
        .ok_or_else(|| Error::validation("graph_latents derive failed"))?;
    let bt = same_block_tokens(cfg, graph_latents)?;

    if cfg.medium_architecture {
        let mut h = hidden.to_dtype(DType::F32)?;
        let depth = layers.len();
        for (i, lw) in layers.iter().enumerate() {
            let use_sin = depth
                .checked_sub(i.saturating_add(1))
                .map(|rem| rem < cfg.sin_blocks_last)
                .unwrap_or(false);
            h = same_transformer_layer(&h, lw, cfg, use_sin)?;
        }
        return Ok(h);
    }

    if l_total == 0 || !l_total.is_multiple_of(bt) || bt == 0 {
        return Err(Error::validation(
            "sequence length not divisible by block_tokens",
        ));
    }

    if cfg.midpoint_shift {
        let shift = bt / 2;
        if shift == 0 {
            return Err(Error::validation("midpoint shift must be positive"));
        }
        let chunks = l_total / bt;
        let bc = batch
            .checked_mul(chunks)
            .ok_or_else(|| Error::validation("batch*chunks overflow"))?;
        let depth = layers.len();
        let split = depth / 2;
        let mut h = hidden.to_dtype(DType::F32)?.reshape((bc, bt, dim))?;
        for lw in layers.iter().take(split) {
            h = same_transformer_layer(&h, lw, cfg, false)?;
        }
        h = h.reshape((batch, l_total, dim))?;
        let prefix = h.narrow(1, 0, shift)?;
        let s_start = l_total
            .checked_sub(shift)
            .ok_or_else(|| Error::validation("suffix start underflow"))?;
        let suffix = h.narrow(1, s_start, shift)?;
        let hs = Tensor::cat(&[&prefix, &h, &suffix], 1)?;
        let len2 = hs.dims()[1];
        if len2 == 0 || !len2.is_multiple_of(bt) {
            return Err(Error::validation(
                "shifted length not divisible by block_tokens",
            ));
        }
        let shifted_chunks = len2 / bt;
        let bsc = batch
            .checked_mul(shifted_chunks)
            .ok_or_else(|| Error::validation("batch*shifted_chunks overflow"))?;
        let mut h2 = hs.reshape((bsc, bt, dim))?;
        for lw in layers.iter().skip(split) {
            h2 = same_transformer_layer(&h2, lw, cfg, false)?;
        }
        let slen = shifted_chunks
            .checked_mul(bt)
            .ok_or_else(|| Error::validation("shifted length overflow"))?;
        let hout = h2.reshape((batch, slen, dim))?;
        let two_shift = shift
            .checked_mul(2)
            .ok_or_else(|| Error::validation("2*shift"))?;
        let keep_len = slen
            .checked_sub(two_shift)
            .ok_or_else(|| Error::validation("midpoint output length underflow"))?;
        return Ok(hout.narrow(1, shift, keep_len)?);
    }

    let groups = l_total / bt;
    let bg = batch
        .checked_mul(groups)
        .ok_or_else(|| Error::validation("batch*groups overflow"))?;
    let mut h = hidden.to_dtype(DType::F32)?.reshape((bg, bt, dim))?;
    for lw in layers {
        h = same_transformer_layer(&h, lw, cfg, false)?;
    }
    Ok(h.reshape((batch, l_total, dim))?)
}
