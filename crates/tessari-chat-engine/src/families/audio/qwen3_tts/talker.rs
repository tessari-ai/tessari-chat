//! Qwen3-TTS talker text projection, frame embedding, KV forward and first-code loop.

use candle_core::{DType, Tensor};
use rand::{rngs::StdRng, SeedableRng};

use crate::error::{Error, Result};
use crate::nn::blocks::forward_qwen3_layer;
use crate::nn::math::{linear, AttnGeom};
use crate::nn::Qwen3LayerWeights;

use super::sampling::{apply_main_talker_processors, sample_or_argmax, SamplingParams};

/// Text projection `linear_fc2(silu(linear_fc1(x)))` with biases.
pub fn text_project(
    x: &Tensor,
    fc1_w: &Tensor,
    fc1_b: &Tensor,
    fc2_w: &Tensor,
    fc2_b: &Tensor,
) -> Result<Tensor> {
    let h = linear(x, fc1_w, Some(fc1_b))?;
    let act = h.to_dtype(DType::F32)?.silu()?;
    linear(&act, fc2_w, Some(fc2_b))
}

/// Frame embedding: `text_hidden + codec_embedding[codes[0]] + sum_{g=1..G-1} table[g-1][codes[g]]`.
pub fn frame_embedding(
    text_hidden_row: &Tensor,
    codes: &[u32],
    codec_embedding: &Tensor,
    predictor_tables: &[Tensor],
) -> Result<Tensor> {
    if codes.is_empty() || codes.len() != predictor_tables.len().saturating_add(1) {
        return Err(Error::validation(
            "frame codes count must match group tables",
        ));
    }
    let hidden = text_hidden_row.elem_count();
    if hidden == 0 || codec_embedding.rank() != 2 || codec_embedding.dims()[1] != hidden {
        return Err(Error::validation("frame_embedding table/hidden mismatch"));
    }
    let first = codes
        .first()
        .copied()
        .ok_or_else(|| Error::validation("frame codes empty"))?;
    let idx0 =
        usize::try_from(first).map_err(|_| Error::validation("first code index overflow"))?;
    if idx0 >= codec_embedding.dims()[0] {
        return Err(Error::validation("first codec code out of table range"));
    }
    let mut acc = text_hidden_row.to_dtype(DType::F32)?.reshape(hidden)?.add(
        &codec_embedding
            .narrow(0, idx0, 1)?
            .reshape(hidden)?
            .to_dtype(DType::F32)?,
    )?;
    for (i, &code) in codes.iter().enumerate().skip(1) {
        let table = &predictor_tables[i - 1];
        if table.rank() != 2 || table.dims()[1] != hidden {
            return Err(Error::validation("predictor table shape mismatch"));
        }
        let idx =
            usize::try_from(code).map_err(|_| Error::validation("group code index overflow"))?;
        if idx >= table.dims()[0] {
            return Err(Error::validation("group code out of table range"));
        }
        let row = table
            .narrow(0, idx, 1)?
            .reshape(hidden)?
            .to_dtype(DType::F32)?;
        acc = acc.add(&row)?;
    }
    Ok(acc)
}

pub(crate) fn forward_layers_cached(
    x: &Tensor,
    layers: &[Qwen3LayerWeights],
    geom: &AttnGeom,
    caches: &mut [Option<(Tensor, Tensor)>],
) -> Result<Tensor> {
    if caches.len() != layers.len() {
        return Err(Error::validation("KV cache length must equal layer count"));
    }
    let past_len = caches
        .iter()
        .flatten()
        .next()
        .map_or(0, |(k, _)| k.dims()[2]);
    let mut h = x.clone();
    for (i, w) in layers.iter().enumerate() {
        let (out, k_full, v_full) =
            forward_qwen3_layer(&h, w, geom, caches[i].as_ref(), None, past_len)?;
        caches[i] = Some((k_full, v_full));
        h = out;
    }
    Ok(h)
}

/// Logits closure seam `(step, generated_codes) -> logits` for the talker loop.
pub type TalkerLogitsFn<'a> = dyn Fn(usize, &[u32]) -> Result<Vec<f32>> + 'a;

/// First-code talker loop with main processors, EOS/cap stop and per-step cancel seam.
#[expect(
    clippy::too_many_arguments,
    reason = "talker first-code loop keeps explicit codebook, sampling and cancel/hook parameters matching reference loop seam"
)]
pub fn run_talker_first_code_loop(
    max_new_tokens: usize,
    vocab_size: usize,
    codec_eos: u32,
    params: &SamplingParams,
    seed: u64,
    cancel: &dyn Fn() -> Result<()>,
    logits_fn: &TalkerLogitsFn<'_>,
    on_code: &dyn Fn(usize, u32) -> Result<()>,
) -> Result<Vec<u32>> {
    if max_new_tokens == 0 {
        return Err(Error::validation("max_new_tokens must be >= 1"));
    }
    if vocab_size == 0 {
        return Err(Error::validation("vocab_size must be > 0"));
    }
    let eos_idx =
        usize::try_from(codec_eos).map_err(|_| Error::validation("codec_eos index overflow"))?;
    if eos_idx >= vocab_size {
        return Err(Error::validation("codec_eos outside vocab size"));
    }
    let codebook_bound = vocab_size.saturating_sub(1024);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut codes = Vec::<u32>::new();
    for step in 0..max_new_tokens {
        cancel()?;
        let mut logits = logits_fn(step, &codes)?;
        apply_main_talker_processors(
            &mut logits,
            vocab_size,
            eos_idx,
            step,
            params.repetition_penalty,
            &codes,
        )?;
        let chosen = sample_or_argmax(&logits, params, &mut rng)?;
        if chosen == eos_idx {
            break;
        }
        if step.checked_add(1).is_none_or(|n| n >= max_new_tokens) {
            break;
        }
        if chosen >= codebook_bound {
            return Err(Error::validation("first_code outside codebook bound"));
        }
        let code =
            u32::try_from(chosen).map_err(|_| Error::validation("first_code exceeds u32 range"))?;
        codes.push(code);
        on_code(step, code)?;
    }
    Ok(codes)
}
