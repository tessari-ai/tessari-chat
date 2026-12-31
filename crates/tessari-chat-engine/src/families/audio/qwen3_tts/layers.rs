//! 12 Hz codec quantizer decode, pre-transformer attention and offline decoder graph.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::nn::math;

use super::codec::{CodecWeights, QuantizerTables, SpeechTokenizerConfig};
use super::convs::{
    causal_conv1d, causal_conv_transpose1d, depthwise_causal_conv1d, layer_norm_last_dim,
    sliding_window_mask, snake_beta,
};

/// Normalize codebook rows `embedding_sum / max(cluster_usage, 1e-5)` without NaN on zero usage.
pub(crate) fn normalize_codebook(embedding_sum: &Tensor, cluster_usage: &Tensor) -> Result<Tensor> {
    if embedding_sum.rank() != 2 || cluster_usage.elem_count() != embedding_sum.dims()[0] {
        return Err(Error::validation("codebook sum/usage shape mismatch"));
    }
    let rows = embedding_sum.dims()[0];
    let u = cluster_usage
        .to_dtype(DType::F32)?
        .reshape((rows, 1))?
        .clamp(1e-5f32, 1e30f32)?;
    Ok(embedding_sum.to_dtype(DType::F32)?.broadcast_div(&u)?)
}

fn col_ids(codes: &[u32], col: usize, q: usize) -> Vec<u32> {
    codes.iter().skip(col).step_by(q).copied().collect()
}

fn sum_group_embed(tables: &[Tensor], cols: Vec<Vec<u32>>, t_len: usize) -> Result<Tensor> {
    if tables.is_empty() || tables.len() != cols.len() {
        return Err(Error::validation("group table count mismatch"));
    }
    let mut acc: Option<Tensor> = None;
    for (tb, col) in tables.iter().zip(cols) {
        let idx_t = Tensor::from_vec(col, vec![t_len], tb.device())?;
        let emb = tb.index_select(&idx_t, 0)?;
        acc = Some(match acc {
            None => emb,
            Some(prev) => prev.broadcast_add(&emb)?,
        });
    }
    acc.ok_or_else(|| Error::validation("empty group sum"))
}

/// Sum semantic (`rvq_first`) and acoustic (`rvq_rest`) codebook embeddings projected to hidden.
pub(crate) fn quantizer_decode(
    tables: &QuantizerTables,
    codes: &[u32],
    t_len: usize,
    cfg: &SpeechTokenizerConfig,
) -> Result<Tensor> {
    let dc = &cfg.decoder_config;
    if t_len == 0 || codes.len() != t_len.saturating_mul(dc.num_quantizers) {
        return Err(Error::validation(
            "codes length must equal t_len * num_quantizers with t_len > 0",
        ));
    }
    let cb_u32 = u32::try_from(dc.codebook_size)
        .map_err(|_| Error::validation("codebook_size u32 overflow"))?;
    if codes.iter().any(|&c| c >= cb_u32) {
        return Err(Error::validation(
            "code index out of range >= codebook_size",
        ));
    }
    if dc.num_quantizers == 0 || !dc.codebook_dim.is_multiple_of(2) {
        return Err(Error::validation(
            "invalid num_quantizers or codebook_dim split",
        ));
    }
    let n_rest = dc.num_quantizers.saturating_sub(dc.num_semantic_quantizers);
    if tables.rvq_first.len() != dc.num_semantic_quantizers || tables.rvq_rest.len() != n_rest {
        return Err(Error::validation(
            "quantizer table count mismatch with config",
        ));
    }
    let sem_cols: Vec<Vec<u32>> = (0..dc.num_semantic_quantizers)
        .map(|g| col_ids(codes, g, dc.num_quantizers))
        .collect();
    let ac_cols: Vec<Vec<u32>> = (0..n_rest)
        .map(|j| col_ids(codes, dc.num_semantic_quantizers + j, dc.num_quantizers))
        .collect();
    let sem_sum = sum_group_embed(&tables.rvq_first, sem_cols, t_len)?;
    let ac_sum = sum_group_embed(&tables.rvq_rest, ac_cols, t_len)?;
    let sem_p = math::linear(&sem_sum, &tables.out_first_w, None)?;
    let ac_p = math::linear(&ac_sum, &tables.out_rest_w, None)?;
    Ok(sem_p.broadcast_add(&ac_p)?)
}

fn pre_transformer_layer(
    x: &Tensor,
    w: &CodecWeights,
    l: usize,
    cfg: &SpeechTokenizerConfig,
    mask4: &Tensor,
) -> Result<Tensor> {
    let dc = &cfg.decoder_config;
    let b = x.dims()[0];
    let t = x.dims()[1];
    let eps = f64::from(dc.rms_norm_eps);
    let attn_in = math::rms_norm(x, &w.ln1[l], eps)?;
    let heads = dc.num_attention_heads;
    let kv_heads = dc.num_key_value_heads;
    let hd = dc.head_dim;

    let q = math::linear(&attn_in, &w.qw[l], None)?;
    let k = math::linear(&attn_in, &w.kw[l], None)?;
    let v = math::linear(&attn_in, &w.vw[l], None)?;
    let q4 = q
        .reshape((b, t, heads, hd))?
        .transpose(1, 2)?
        .contiguous()?;
    let k4 = k
        .reshape((b, t, kv_heads, hd))?
        .transpose(1, 2)?
        .contiguous()?;
    let v4 = v
        .reshape((b, t, kv_heads, hd))?
        .transpose(1, 2)?
        .contiguous()?;
    let (cos, sin) = math::rotary_cos_sin(0, t, hd, f64::from(dc.rope_theta), x.device())?;
    let qr = math::apply_rope_half(&q4, &cos, &sin)?;
    let kr = math::apply_rope_half(&k4, &cos, &sin)?;
    let ctx = math::sdpa(&qr, &kr, &v4, Some(mask4))?;
    let q_width = heads
        .checked_mul(hd)
        .ok_or_else(|| Error::validation("q width overflow"))?;
    let ctx2 = ctx
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, t, q_width))?;
    let proj = math::linear(&ctx2, &w.ow[l], None)?;
    let scaled = proj.broadcast_mul(&w.ascale[l].reshape((1, 1, dc.hidden_size))?)?;
    let x1 = x.broadcast_add(&scaled)?;

    let mlp_in = math::rms_norm(&x1, &w.ln2[l], eps)?;
    let g = math::linear(&mlp_in, &w.gate[l], None)?;
    let u = math::linear(&mlp_in, &w.up[l], None)?;
    let h = math::swiglu(&g, &u)?;
    let mlp_out = math::linear(&h, &w.down[l], None)?;
    let mscaled = mlp_out.broadcast_mul(&w.mscale[l].reshape((1, 1, dc.hidden_size))?)?;
    Ok(x1.broadcast_add(&mscaled)?)
}

/// Offline 12 Hz codec decode to clamped mono float samples.
pub(crate) fn codec_graph(
    w: &CodecWeights,
    cfg: &SpeechTokenizerConfig,
    codes: &[u32],
    t_len: usize,
    cancel: &dyn Fn() -> Result<()>,
) -> Result<Vec<f32>> {
    cancel()?;
    let dc = &cfg.decoder_config;
    let q_emb = w.quant.decode(codes, t_len, cfg)?;
    let h = dc.hidden_size;
    let q_bct = q_emb.unsqueeze(0)?.transpose(1, 2)?.contiguous()?;
    let mut cur_btc = causal_conv1d(&q_bct, &w.pre_conv_w, Some(&w.pre_conv_b), 1)?;
    cur_btc = cur_btc.transpose(1, 2)?.contiguous()?;
    let mut x = math::linear(&cur_btc, &w.in_proj_w, Some(&w.in_proj_b))?;
    if x.dims() != [1, t_len, h] {
        return Err(Error::validation("codec input_proj output shape mismatch"));
    }
    let mask4 =
        sliding_window_mask(t_len, dc.sliding_window, x.device())?.reshape((1, 1, t_len, t_len))?;
    for l in 0..dc.num_hidden_layers {
        cancel()?;
        x = pre_transformer_layer(&x, w, l, cfg, &mask4)?;
    }
    let hn = math::rms_norm(&x, &w.post_norm, f64::from(dc.rms_norm_eps))?;
    let out_p = math::linear(&hn, &w.out_proj_w, Some(&w.out_proj_b))?;
    let mut bct = out_p.transpose(1, 2)?.contiguous()?;

    for (i, upw) in w.upsamples.iter().enumerate() {
        cancel()?;
        let stride = dc.upsampling_ratios[i];
        let u = causal_conv_transpose1d(&bct, &upw.up_w, Some(&upw.up_b), stride)?;
        let dw = depthwise_causal_conv1d(&u, &upw.dw_w, Some(&upw.dw_b), 1)?;
        let dw_btc = dw.transpose(1, 2)?.contiguous()?;
        let ln = layer_norm_last_dim(&dw_btc, &upw.ln_w, &upw.ln_b, 1e-6)?;
        let p1 = math::linear(&ln, &upw.pw1_w, Some(&upw.pw1_b))?.gelu_erf()?;
        let p2 = math::linear(&p1, &upw.pw2_w, Some(&upw.pw2_b))?;
        let c = u.dims()[1];
        let p2s = p2.broadcast_mul(&upw.gamma.reshape((1, 1, c))?)?;
        let next_bct = p2s.transpose(1, 2)?.contiguous()?;
        bct = u.broadcast_add(&next_bct)?;
    }

    let mut y = causal_conv1d(&bct, &w.dec0_w, Some(&w.dec0_b), 1)?;
    let dils = [1usize, 3, 9];
    for (bi, blk) in w.blocks.iter().enumerate() {
        cancel()?;
        let stride = dc.upsample_rates[bi];
        let mut h = snake_beta(&y, &blk.alpha0, &blk.beta0)?;
        h = causal_conv_transpose1d(&h, &blk.up_w, Some(&blk.up_b), stride)?;
        for (ui, unit) in blk.units.iter().enumerate() {
            cancel()?;
            let dil = dils[ui.min(2)];
            let mut r = snake_beta(&h, &unit.a1, &unit.b1)?;
            r = causal_conv1d(&r, &unit.c1_w, Some(&unit.c1_b), dil)?;
            r = snake_beta(&r, &unit.a2, &unit.b2)?;
            r = causal_conv1d(&r, &unit.c2_w, Some(&unit.c2_b), 1)?;
            h = h.broadcast_add(&r)?;
        }
        y = h;
    }
    let fin = snake_beta(&y, &w.final_alpha, &w.final_beta)?;
    let fin = causal_conv1d(&fin, &w.final_w, Some(&w.final_b), 1)?;
    let fin = fin.clamp(-1.0f32, 1.0f32)?;
    let samples = fin
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;
    let expected = t_len
        .checked_mul(cfg.decode_upsample_rate)
        .ok_or_else(|| Error::validation("expected sample count overflow"))?;
    if samples.len() != expected || !samples.iter().all(|s| s.is_finite()) {
        return Err(Error::validation(format!(
            "codec output invalid: len {} expected {expected} or non-finite",
            samples.len()
        )));
    }
    Ok(samples)
}
