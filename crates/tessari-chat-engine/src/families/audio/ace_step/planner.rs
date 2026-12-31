//! Autoregressive 5 Hz audio-code planner on Qwen3 2B with KV cache and planner CFG sampling.

use num_traits::ToPrimitive;
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::nn::{KvCache, Qwen3Model};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};

use super::condition::{attention_mask_for_ids, left_pad_batch};
use super::sample::{
    apply_sampling_warpers, pick_planner_token, planner_cfg_logits, substream_seed,
    PlannerSamplingParams, TokenIdBands, PLANNER_STREAM_DOMAIN,
};

const PAD_TOKEN_ID: u32 = 151_643;
const EOS_TOKEN_ID: u32 = 151_645;

/// Full planner generation parameters (sampling hyperparameters plus token bounds and seed).
#[derive(Clone, Debug, PartialEq)]
pub struct PlannerGenParams {
    /// Planner CFG scale (default `1.5`).
    pub cfg_scale: f64,
    /// Temperature (default `0.85`).
    pub temperature: f64,
    /// Nucleus `top_p` (default `0.9`).
    pub top_p: f64,
    /// `top_k` cutoff (default `50`).
    pub top_k: usize,
    /// `min_p` cutoff (default `0.0`).
    pub min_p: f64,
    /// Minimum codes threshold for EOS scoring (`min_tokens`).
    pub min_tokens: usize,
    /// Maximum codes to generate (`max_tokens` — equals `min_tokens` on default node route).
    pub max_tokens: usize,
    /// Seed for CPU sampler RNG.
    pub seed: u64,
}

impl Default for PlannerGenParams {
    fn default() -> Self {
        Self {
            cfg_scale: 1.5,
            temperature: 0.85,
            top_p: 0.9,
            top_k: 50,
            min_p: 0.0,
            min_tokens: 50,
            max_tokens: 50,
            seed: 42,
        }
    }
}

type PrefillBatch = (Vec<u32>, Vec<Vec<u32>>, usize, usize);

/// 5 Hz audio-code autoregressive planner over `qwen3_2b` tied embedding logits.
#[derive(Debug)]
pub struct AudioCodePlanner {
    pub(crate) model: Qwen3Model,
}

impl AudioCodePlanner {
    /// Wraps a loaded Qwen3 2B model as planner.
    pub fn new(model: Qwen3Model) -> Self {
        Self { model }
    }

    /// Underlying Qwen3 model reference.
    pub fn model(&self) -> &Qwen3Model {
        &self.model
    }

    fn make_prefill_tensors(
        &self,
        pos_ids: &[u32],
        neg_ids: &[u32],
        cfg_scale: f64,
    ) -> Result<PrefillBatch> {
        if pos_ids.is_empty() {
            return Err(Error::validation(
                "positive planner prompt ids must not be empty",
            ));
        }
        let raw_rows: Vec<Vec<u32>> = if cfg_scale != 1.0 {
            vec![pos_ids.to_vec(), neg_ids.to_vec()]
        } else {
            vec![pos_ids.to_vec()]
        };
        let padded = left_pad_batch(&raw_rows, PAD_TOKEN_ID)?;
        let seq_len = padded[0].len();
        let batch_n = padded.len();
        let flat_ids: Vec<u32> = padded.iter().flat_map(|r| r.iter().copied()).collect();
        Ok((flat_ids, padded, seq_len, batch_n))
    }

    fn mask_tensor_from_rows(
        &self,
        mask_u_rows: &[Vec<u32>],
        batch_n: usize,
        seq_len: usize,
    ) -> Result<candle_core::Tensor> {
        let mut mask_flat: Vec<f32> = Vec::with_capacity(batch_n * seq_len);
        for r in mask_u_rows {
            if r.len() != seq_len {
                return Err(Error::validation("attention mask row length mismatch"));
            }
            for &v in r {
                mask_flat.push(if v == 1 { 1.0f32 } else { 0.0f32 });
            }
        }
        Ok(candle_core::Tensor::from_vec(
            mask_flat,
            (batch_n, seq_len),
            self.model.device(),
        )?)
    }

    /// Runs prefill on positive and optional left-padded negative prompts and returns first-step audio logits.
    ///
    /// Returns `(cond_audio_logits [64000], uncond_audio_logits [64000] or None when cfg_scale == 1.0)`.
    pub fn prefill_audio_logits(
        &self,
        pos_ids: &[u32],
        neg_ids: &[u32],
        params: &PlannerGenParams,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (flat_ids, padded, seq_len, batch_n) =
            self.make_prefill_tensors(pos_ids, neg_ids, params.cfg_scale)?;
        let ids_t =
            candle_core::Tensor::from_vec(flat_ids, (batch_n, seq_len), self.model.device())?;
        let mut mask_u = Vec::with_capacity(batch_n);
        for row in &padded {
            mask_u.push(attention_mask_for_ids(row, PAD_TOKEN_ID)?);
        }
        let mask_t = self.mask_tensor_from_rows(&mask_u, batch_n, seq_len)?;
        let hidden = self.model.full_hidden(&ids_t, Some(&mask_t))?;
        let a0 = usize::try_from(TokenIdBands::default().audio_start_id)
            .map_err(|_| Error::validation("audio start u32"))?;
        let a1 = usize::try_from(TokenIdBands::default().audio_end_id)
            .map_err(|_| Error::validation("audio end u32"))?;
        let rows = self
            .model
            .tied_slice_logits(&hidden, a0, a1)?
            .to_vec2::<f32>()?;
        let cond = rows
            .first()
            .cloned()
            .ok_or_else(|| Error::validation("planner cond logits row missing"))?;
        let uncond = if params.cfg_scale != 1.0 {
            Some(
                rows.get(1)
                    .cloned()
                    .ok_or_else(|| Error::validation("planner uncond logits row missing"))?,
            )
        } else {
            None
        };
        Ok((cond, uncond))
    }

    /// Generates audio codes (`0..64000`) autoregressively with KV cache, per-token cancel and progress.
    pub fn generate_codes(
        &self,
        pos_ids: &[u32],
        neg_ids: &[u32],
        params: &PlannerGenParams,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<Vec<u32>> {
        cancel.check()?;
        if params.max_tokens == 0 || pos_ids.is_empty() {
            return Err(Error::validation(
                "planner max_tokens must be positive and pos_ids non-empty",
            ));
        }
        let sp = PlannerSamplingParams {
            cfg_scale: params.cfg_scale,
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k,
            min_p: params.min_p,
        };
        let cfg_f32 = params
            .cfg_scale
            .to_f32()
            .ok_or_else(|| Error::validation("cfg_scale conversion failed"))?;
        let bands = TokenIdBands::default();
        let a0 = usize::try_from(bands.audio_start_id)
            .map_err(|_| Error::validation("audio start u32"))?;
        let a1 =
            usize::try_from(bands.audio_end_id).map_err(|_| Error::validation("audio end u32"))?;
        let mut rng = StdRng::seed_from_u64(substream_seed(params.seed, PLANNER_STREAM_DOMAIN));
        let (_, init_rows, _, batch_n) =
            self.make_prefill_tensors(pos_ids, neg_ids, params.cfg_scale)?;
        let mut km_rows: Vec<Vec<u32>> = Vec::with_capacity(batch_n);
        for r in &init_rows {
            km_rows.push(attention_mask_for_ids(r, PAD_TOKEN_ID)?);
        }
        let mut cache = KvCache::new(self.model().config().num_layers);
        let mut last_tokens = init_rows;
        let mut out_codes: Vec<u32> = Vec::with_capacity(params.max_tokens);

        for step in 0..params.max_tokens {
            cancel.check()?;
            let cur_len = last_tokens[0].len();
            let total_k = km_rows[0].len();
            let ids_flat: Vec<u32> = last_tokens.iter().flat_map(|r| r.iter().copied()).collect();
            let ids_t =
                candle_core::Tensor::from_vec(ids_flat, (batch_n, cur_len), self.model.device())?;
            let mask_t = self.mask_tensor_from_rows(&km_rows, batch_n, total_k)?;
            let hidden = self
                .model
                .forward_cached(&ids_t, Some(&mask_t), &mut cache)?;
            let lg_t = self.model.tied_slice_logits(&hidden, a0, a1)?;
            let rows = lg_t.to_vec2::<f32>()?;
            let cond = rows
                .first()
                .cloned()
                .ok_or_else(|| Error::validation("planner cond row"))?;
            let uncond = if params.cfg_scale != 1.0 {
                Some(
                    rows.get(1)
                        .cloned()
                        .ok_or_else(|| Error::validation("planner uncond row"))?,
                )
            } else {
                None
            };
            let cfg_audio = planner_cfg_logits(&cond, uncond.as_deref(), params.cfg_scale)?;
            let use_eos = params.min_tokens < step;
            let candidates = if use_eos {
                let eos_a =
                    usize::try_from(EOS_TOKEN_ID).map_err(|_| Error::validation("eos u32"))?;
                let eos_rows = self
                    .model
                    .tied_slice_logits(&hidden, eos_a, eos_a + 1)?
                    .to_vec2::<f32>()?;
                let ce = *eos_rows
                    .first()
                    .and_then(|r| r.first())
                    .ok_or_else(|| Error::validation("eos cond"))?;
                let es = if params.cfg_scale != 1.0 {
                    let ue = *eos_rows
                        .get(1)
                        .and_then(|r| r.first())
                        .ok_or_else(|| Error::validation("eos uncond"))?;
                    ue + cfg_f32 * (ce - ue)
                } else {
                    ce
                };
                let mut c = Vec::with_capacity(cfg_audio.len() + 1);
                c.push(es);
                c.extend_from_slice(&cfg_audio);
                c
            } else {
                cfg_audio
            };
            let warped = apply_sampling_warpers(&candidates, &sp)?;
            let next_token =
                pick_planner_token(&warped, use_eos, params.temperature, &bands, &mut rng)?;

            let msg = format!(
                "planner code {} of {}",
                step.saturating_add(1),
                params.max_tokens
            );
            progress.report(ProgressSnapshot::indeterminate(Stage::PlanningCodes, msg));
            cancel.check()?;

            if next_token == bands.eos_token_id {
                break;
            }
            let code = next_token
                .checked_sub(bands.audio_start_id)
                .ok_or_else(|| Error::validation("planner token below audio_start_id"))?;
            out_codes.push(code);
            for row in km_rows.iter_mut() {
                row.push(1u32);
            }
            last_tokens = vec![vec![next_token]; batch_n];
        }

        Ok(out_codes)
    }
}
