//! Autoregressive T3 token generation loop with CFG, alignment analyzer, sampling and cancellation.

use num_traits::ToPrimitive;
use rand::{rngs::StdRng, SeedableRng};

use super::super::conds::T3Conditionals;
use super::sampling::{self, sample_next_token};
use super::{
    analyzer::AlignmentStreamAnalyzer, check_cancel, drop_invalid_speech_tokens, T3Talker,
    T3TalkerParams,
};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};

pub(crate) fn run_generation(
    t3: &T3Talker,
    cond: &T3Conditionals,
    text_tokens: &[i64],
    params: &T3TalkerParams,
    cancel: &CancelToken,
    progress: &mut dyn ProgressSink,
) -> Result<Vec<i64>> {
    params.validate(text_tokens)?;
    check_cancel(cancel)?;

    let (inputs_embeds, len_cond) =
        t3.build_prefill_embeds(cond, text_tokens, params.cfg_weight)?;
    let text_slice_len = text_tokens.len();
    let eos_idx = usize::try_from(t3.cfg_ref().stop_speech_token)
        .map_err(|_| Error::validation("invalid eos idx"))?;
    let mut az = AlignmentStreamAnalyzer::new(text_slice_len, len_cond, eos_idx);

    let mut generated_ids: Vec<i64> = vec![t3.cfg_ref().start_speech_token];
    let mut predicted: Vec<i64> = Vec::new();
    let mut rng = StdRng::seed_from_u64(params.seed);

    progress.report(ProgressSnapshot::indeterminate(
        Stage::PlanningCodes,
        "T3 prefill conditioning",
    ));
    check_cancel(cancel)?;
    let mut step_out = t3.forward_embeds(&inputs_embeds, None, true)?;
    let max_u32 = params.max_new_tokens.to_u32().unwrap_or(u32::MAX);

    for i in 0..params.max_new_tokens {
        check_cancel(cancel)?;
        let step_u32 = (i + 1).to_u32().unwrap_or(max_u32).min(max_u32).max(1);
        progress.report(ProgressSnapshot::steps(
            Stage::PlanningCodes,
            step_u32,
            max_u32.max(1),
            "T3 token planning step",
        )?);
        check_cancel(cancel)?;

        let cond_logits = step_out
            .logits_last
            .first()
            .ok_or_else(|| Error::validation("missing cond logits row"))?;
        let uncond_logits = step_out
            .logits_last
            .get(1)
            .ok_or_else(|| Error::validation("missing uncond logits row"))?;
        let cfg_logits =
            sampling::combine_cfg_logits(cond_logits, uncond_logits, params.cfg_weight)?;
        let last_tok = generated_ids.last().copied();
        let (az_logits, _info) = az.step(
            &cfg_logits,
            last_tok,
            &step_out.tracked_mats,
            step_out.q_len,
            step_out.kv_len,
        )?;
        let next_usize = sample_next_token(&az_logits, &generated_ids, &params.sampling, &mut rng)?;
        let next_token = i64::try_from(next_usize)
            .map_err(|_| Error::validation("sampled token index overflow"))?;
        predicted.push(next_token);
        generated_ids.push(next_token);
        if next_token == t3.cfg_ref().stop_speech_token {
            break;
        }
        let pos_index = i.saturating_add(1);
        let next_emb = t3.speech_token_embeddings_at(next_token, pos_index, 2)?;
        let next_step = t3.forward_embeds(&next_emb, Some(&step_out.cache), true)?;
        step_out = next_step;
    }
    drop_invalid_speech_tokens(&predicted)
}
