//! SAME transformer stack (midpoint/plain/medium) and chunk/full latent decoding.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::nn::math::linear;

use super::geometry::{decode_starts, decoder_graph_latents, stitch_chunks, SfxSameConfig};
use super::sameweights::SfxSameDecoderWeights;
use super::solver::draw_standard_normal;
pub use super::stack::same_transformer_stack;

pub fn same_decode_chunk(
    latents_bct: &Tensor,
    latent_dims: (usize, usize),
    cfg: &SfxSameConfig,
    w: &SfxSameDecoderWeights,
    noise_seed: Option<u64>,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Tensor> {
    if is_cancelled() {
        return Err(Error::Cancelled);
    }
    cfg.validate()?;
    let (graph_latents, source_latents) = latent_dims;
    if graph_latents == 0
        || source_latents > graph_latents
        || latents_bct.rank() != 3
        || latents_bct.dims()[1] != cfg.latent_dim
        || latents_bct.dims()[2] != graph_latents
        || w.running_std.elem_count() != 1
        || w.new_tokens.elem_count() != cfg.dim
        || w.layers.len() != cfg.depth
    {
        return Err(Error::validation(
            "same_decode_chunk input/weights shape mismatch",
        ));
    }
    let batch = latents_bct.dims()[0];
    let dev = latents_bct.device();
    let rs = w
        .running_std
        .to_dtype(DType::F32)?
        .to_device(dev)?
        .reshape((1, 1, 1))?;
    let mut hidden = latents_bct.to_dtype(DType::F32)?.broadcast_mul(&rs)?;

    if let Some(seed) = noise_seed {
        let n_elems = batch
            .checked_mul(cfg.latent_dim)
            .and_then(|v| v.checked_mul(graph_latents))
            .ok_or_else(|| Error::validation("bottleneck noise size overflow"))?;
        let mut nv = draw_standard_normal(n_elems, seed)?;
        if source_latents < graph_latents {
            for row in nv.chunks_exact_mut(graph_latents) {
                for x in row.iter_mut().skip(source_latents) {
                    *x = 0.0;
                }
            }
        }
        let bn = Tensor::from_vec(nv, (batch, cfg.latent_dim, graph_latents), dev)?;
        let noise_term = bn.broadcast_mul(&rs)?.affine(1e-3, 0.0)?;
        hidden = hidden.broadcast_add(&noise_term)?;
    }

    if is_cancelled() {
        return Err(Error::Cancelled);
    }

    let h_btc = hidden.transpose(1, 2)?;
    let dec_in = linear(&h_btc, &w.decoder_in_w, Some(&w.decoder_in_b))?;
    let rows = batch
        .checked_mul(graph_latents)
        .ok_or_else(|| Error::validation("rows overflow"))?;
    let h_rows = dec_in.reshape((rows, 1, cfg.dim))?;
    let nt = w
        .new_tokens
        .to_dtype(DType::F32)?
        .to_device(dev)?
        .reshape((1, 1, cfg.dim))?;
    let ones = Tensor::ones((rows, cfg.stride, cfg.dim), DType::F32, dev)?;
    let mut nt_exp = nt.broadcast_mul(&ones)?;

    if cfg.mask_noise > 0.0 {
        let nlen = rows
            .checked_mul(cfg.stride)
            .and_then(|v| v.checked_mul(cfg.dim))
            .ok_or_else(|| Error::validation("new_token_noise size overflow"))?;
        let ntn_vec = match noise_seed {
            Some(s) => draw_standard_normal(nlen, s.wrapping_add(0x9E37_79B9_7F4A_7C15))?,
            None => vec![0.0f32; nlen],
        };
        let ntn = Tensor::from_vec(ntn_vec, (rows, cfg.stride, cfg.dim), dev)?;
        nt_exp = nt_exp.broadcast_add(&ntn.affine(f64::from(cfg.mask_noise), 0.0)?)?;
    }

    let combined = Tensor::cat(&[&h_rows, &nt_exp], 1)?;
    let l_exp = graph_latents
        .checked_mul(
            cfg.stride
                .checked_add(1)
                .ok_or_else(|| Error::validation("s+1"))?,
        )
        .ok_or_else(|| Error::validation("l_exp overflow"))?;
    let hidden_btc = combined.reshape((batch, l_exp, cfg.dim))?;
    let stacked = same_transformer_stack(&hidden_btc, &w.layers, cfg)?;

    if is_cancelled() {
        return Err(Error::Cancelled);
    }

    let grouped = stacked.reshape((rows, cfg.stride + 1, cfg.dim))?;
    let sliced = grouped.narrow(1, 1, cfg.stride)?;
    let seq_len = graph_latents
        .checked_mul(cfg.stride)
        .ok_or_else(|| Error::validation("seq_len overflow"))?;
    let btc = sliced.reshape((batch, seq_len, cfg.dim))?;
    let bct = btc.transpose(1, 2)?;

    let kernel = if cfg.conv_mapping { 3usize } else { 1usize };
    let pad = kernel / 2;
    let wc = w
        .mapping_w
        .to_dtype(DType::F32)?
        .to_device(dev)?
        .contiguous()?;
    let bc_in = bct.to_dtype(DType::F32)?.contiguous()?;
    let conv = bc_in.conv1d(&wc, pad, 1, 1, 1)?;
    let cb = w.mapping_b.to_dtype(DType::F32)?.to_device(dev)?.reshape((
        1,
        cfg.mapping_out_channels,
        1,
    ))?;
    let conv = conv.broadcast_add(&cb)?;

    let u4 = conv.reshape((batch, cfg.audio_channels, cfg.patch_size, seq_len))?;
    let u_t = u4.transpose(2, 3)?;
    let out_frames = graph_latents
        .checked_mul(cfg.downsampling_ratio)
        .ok_or_else(|| Error::validation("out_frames overflow"))?;
    Ok(u_t.reshape((batch, cfg.audio_channels, out_frames))?)
}

pub fn decode_sfx_latents(
    latents_bct: &Tensor,
    latent_tokens: usize,
    chunked: bool,
    cfg: &SfxSameConfig,
    w: &SfxSameDecoderWeights,
    seed: u64,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Vec<Vec<f32>>> {
    if is_cancelled() {
        return Err(Error::Cancelled);
    }
    cfg.validate()?;
    if latent_tokens == 0
        || latents_bct.rank() != 3
        || latents_bct.dims()[1] != cfg.latent_dim
        || latents_bct.dims()[2] != latent_tokens
    {
        return Err(Error::validation(
            "decode_sfx_latents input latent shape mismatch",
        ));
    }
    let batch = latents_bct.dims()[0];
    let graph_latents = decoder_graph_latents(cfg, latent_tokens, chunked)?;
    let starts = decode_starts(latent_tokens, chunked)?;
    let mut decoded_chunks: Vec<Vec<f32>> = Vec::with_capacity(starts.len());

    for (ci, &start) in starts.iter().enumerate() {
        if is_cancelled() {
            return Err(Error::Cancelled);
        }
        let remaining = latent_tokens
            .checked_sub(start)
            .ok_or_else(|| Error::validation("chunk start exceeds latent_tokens"))?;
        let source_latents = graph_latents.min(remaining);
        let part = latents_bct.narrow(2, start, source_latents)?;
        let chunk_t = if source_latents < graph_latents {
            let pad_len = graph_latents
                .checked_sub(source_latents)
                .ok_or_else(|| Error::validation("chunk pad underflow"))?;
            let z = Tensor::zeros(
                (batch, cfg.latent_dim, pad_len),
                DType::F32,
                latents_bct.device(),
            )?;
            Tensor::cat(&[&part, &z], 2)?
        } else {
            part.contiguous()?
        };
        let chunk_seed = seed.wrapping_add(
            u64::try_from(ci)
                .unwrap_or(0)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let dec = same_decode_chunk(
            &chunk_t,
            (graph_latents, source_latents),
            cfg,
            w,
            Some(chunk_seed),
            is_cancelled,
        )?;
        let flat = dec
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        decoded_chunks.push(flat);
    }

    let stitched = stitch_chunks(&decoded_chunks, cfg, batch, &starts, latent_tokens, chunked)?;
    let per_batch = (latent_tokens
        .checked_mul(cfg.downsampling_ratio)
        .and_then(|v| v.checked_mul(cfg.audio_channels)))
    .ok_or_else(|| Error::validation("per-batch output length overflow"))?;
    Ok(stitched
        .chunks_exact(per_batch)
        .map(<[f32]>::to_vec)
        .collect())
}
