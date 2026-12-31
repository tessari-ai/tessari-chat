//! Condition assembly: prompt embeddings, lyric embeddings, silence latents and context latents.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};

/// Bundled conditioning tensors ready for DiT (`enc_hidden` `[B, T_enc, 2048]` and `context_latents` `[B, L, 128]`).
#[derive(Debug)]
pub struct ConditionPrepared {
    /// Combined lyric, timbre and text projected embeddings along sequence axis.
    pub enc_hidden: Tensor,
    /// Concatenation of 25 Hz `lm_hints` (64 channels) and ones chunk mask (64 channels).
    pub context_latents: Tensor,
}

/// Typed inputs for `ConditionEncoder::prepare_condition`.
pub struct ConditionInputs<'a> {
    /// Text hidden states `[B, T_text, 1024]`.
    pub text_hidden: &'a Tensor,
    /// Lyric hidden embeddings `[B, T_lyr, 1024]`.
    pub lyric_hidden: &'a Tensor,
    /// 25 Hz `lm_hints` `[B, T_25, 64]` (sliced internally to `x_time_major` length).
    pub lm_hints_25hz: &'a Tensor,
    /// Refer audio packed time-major `[B, length, 64]` (silence latent on default route).
    pub refer_audio_time_major: &'a Tensor,
    /// Current latent `x` time-major `[B, length, 64]`.
    pub x_time_major: &'a Tensor,
    /// When true replaces `enc_hidden` with broadcast `null_condition_emb`.
    pub replace_with_null: bool,
    /// `null_condition_emb` parameter `[1, 1, 2048]`.
    pub null_condition_emb: &'a Tensor,
}

/// Constructs silence latent reference `[1, 64, length]` on `device` (head rows in first 4 frames, body repeated).
pub fn silence_latent(length: usize, device: &Device) -> Result<Tensor> {
    if length == 0 {
        return Err(Error::validation("silence latent length must be positive"));
    }
    let v: serde_json::Value = serde_json::from_str(include_str!("fixtures/silence_latent.json"))
        .map_err(|e| {
        Error::validation(format!("invalid embedded silence latent fixture: {e}"))
    })?;
    let head: Vec<Vec<f32>> = serde_json::from_value(v["head_4x64"].clone())
        .map_err(|e| Error::validation(format!("silence head decode failed: {e}")))?;
    let body: Vec<f32> = serde_json::from_value(v["body_1x64"].clone())
        .map_err(|e| Error::validation(format!("silence body decode failed: {e}")))?;
    if head.len() != 4 || body.len() != 64 || head.iter().any(|r| r.len() != 64) {
        return Err(Error::validation("silence fixture dimensions invalid"));
    }
    let mut flat = Vec::with_capacity(64 * length);
    for c in 0..64 {
        let n_head = length.min(head.len());
        for row in head.iter().take(n_head) {
            flat.push(row[c]);
        }
        for _ in n_head..length {
            flat.push(body[c]);
        }
    }
    Ok(Tensor::from_vec(flat, (1, 64, length), device)?)
}

/// Builds `context_latents = cat([lm_hints (64 ch), ones_like(x) (64 ch)], dim=-1)` -> `[B, T, 128]`.
pub fn pack_context_latents(lm_hints: &Tensor, x_time_major: &Tensor) -> Result<Tensor> {
    if lm_hints.rank() != 3 || x_time_major.rank() != 3 {
        return Err(Error::validation(
            "pack_context_latents expects rank-3 tensors",
        ));
    }
    if lm_hints.dims()[0] != x_time_major.dims()[0] || lm_hints.dims()[1] != x_time_major.dims()[1]
    {
        return Err(Error::validation(
            "lm_hints and x batch/time dims must match",
        ));
    }
    let ones = x_time_major.to_dtype(DType::F32)?.ones_like()?;
    Ok(Tensor::cat(&[&lm_hints.to_dtype(DType::F32)?, &ones], 2)?)
}

/// Computes reference `process_tokens` key attention mask (`1` valid, `0` pad or after first non-leading pad token).
pub fn attention_mask_for_ids(ids: &[u32], pad_token_id: u32) -> Result<Vec<u32>> {
    if ids.is_empty() {
        return Err(Error::validation(
            "ids must be non-empty for attention mask",
        ));
    }
    let mut left_pad = false;
    let mut eos = false;
    let mut out = Vec::with_capacity(ids.len());
    for (index, &token) in ids.iter().enumerate() {
        if index == 0 && token == pad_token_id {
            left_pad = true;
        }
        if eos || (left_pad && token == pad_token_id) {
            out.push(0);
        } else {
            out.push(1);
            left_pad = false;
            if !eos && token == pad_token_id {
                if let Some(last) = out.last_mut() {
                    *last = 0;
                }
                eos = true;
            }
        }
    }
    Ok(out)
}

/// Left-pads shorter sequences with `pad_token_id` to maximum sequence length in the batch.
pub fn left_pad_batch(batch_ids: &[Vec<u32>], pad_token_id: u32) -> Result<Vec<Vec<u32>>> {
    if batch_ids.is_empty() {
        return Err(Error::validation("batch_ids must not be empty"));
    }
    let max_len = batch_ids.iter().map(Vec::len).max().unwrap_or(0);
    if max_len == 0 {
        return Err(Error::validation("all sequences in batch are empty"));
    }
    Ok(batch_ids
        .iter()
        .map(|seq| {
            let mut row = vec![pad_token_id; max_len - seq.len()];
            row.extend_from_slice(seq);
            row
        })
        .collect())
}

/// Encodes text condition (`base_out` after final norm) and lyric raw embeddings (`lyric_hidden`) from Qwen3 0.6B.
pub fn encode_condition_embeddings(
    text_model: &crate::nn::Qwen3Model,
    text_ids: &[u32],
    lyric_ids: &[u32],
) -> Result<(Tensor, Tensor)> {
    if text_ids.is_empty() || lyric_ids.is_empty() {
        return Err(Error::validation(
            "text_ids and lyric_ids must be non-empty",
        ));
    }
    let dev = text_model.device();
    let t_ids = Tensor::from_vec(text_ids.to_vec(), (1, text_ids.len()), dev)?;
    let mask_u = attention_mask_for_ids(text_ids, 151_643)?;
    let mask_f: Vec<f32> = mask_u
        .into_iter()
        .map(|v| if v == 1 { 1.0 } else { 0.0 })
        .collect();
    let t_mask = Tensor::from_vec(mask_f, (1, text_ids.len()), dev)?;
    let context = text_model.full_hidden(&t_ids, Some(&t_mask))?;
    let lyr_t = Tensor::from_vec(lyric_ids.to_vec(), (1, lyric_ids.len()), dev)?;
    let lyric_embed = text_model.embedding_lookup(&lyr_t)?;
    Ok((context, lyric_embed))
}
