//! Qwen3-TTS multi-codebook code predictor projection and per-frame generation.

use candle_core::Tensor;
use rand::{rngs::StdRng, SeedableRng};

use crate::error::{Error, Result};
use crate::nn::math::{linear, rms_norm, AttnGeom};
use crate::nn::Qwen3LayerWeights;

use super::sampling::{sample_or_argmax, SamplingParams};
use super::talker::forward_layers_cached;
use super::Qwen3TtsConfig;

/// Code predictor weights (input tables/heads include all `G-1` checkpoint tensors).
pub struct PredictorWeights {
    pub small_to_mtp_w: Option<Tensor>,
    pub small_to_mtp_b: Option<Tensor>,
    pub norm: Tensor,
    pub layers: Vec<Qwen3LayerWeights>,
    pub codec_embeddings: Vec<Tensor>,
    pub lm_heads: Vec<Tensor>,
}

/// Project predictor input rows via `small_to_mtp` (identity when weight absent).
pub fn project_code_predictor_input(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
) -> Result<Tensor> {
    match w {
        Some(wt) => linear(x, wt, b),
        None => {
            if b.is_some() {
                Err(Error::validation(
                    "predictor bias requires small_to_mtp weight",
                ))
            } else {
                Ok(x.clone())
            }
        }
    }
}

fn lookup_row(table: &Tensor, code: u32, width: usize) -> Result<Tensor> {
    if table.rank() != 2 || table.dims()[1] != width {
        return Err(Error::validation("predictor lookup table shape mismatch"));
    }
    let idx = usize::try_from(code).map_err(|_| Error::validation("lookup code index overflow"))?;
    if idx >= table.dims()[0] {
        return Err(Error::validation("lookup code out of table range"));
    }
    Ok(table.narrow(0, idx, 1)?)
}

fn sample_next(logits_t: &Tensor, params: &SamplingParams, rng: &mut StdRng) -> Result<u32> {
    let logits = logits_t.flatten_all()?.to_vec1::<f32>()?;
    let idx = sample_or_argmax(&logits, params, rng)?;
    u32::try_from(idx).map_err(|_| Error::validation("predictor code exceeds u32 range"))
}

/// Generate one `G`-code frame `[first_code, cb1, ...]` with fresh KV cache per frame.
#[expect(
    clippy::too_many_arguments,
    reason = "per-frame predictor keeps explicit weights, config, seed, tensors and cancel seam for per-frame API"
)]
pub fn generate_predictor_frame(
    pw: &PredictorWeights,
    cfg: &Qwen3TtsConfig,
    first_code: u32,
    talker_hidden_row: &Tensor,
    talker_codec_embedding: &Tensor,
    sub_params: &SamplingParams,
    seed: u64,
    cancel: &dyn Fn() -> Result<()>,
) -> Result<Vec<u32>> {
    let tc = &cfg.talker_config;
    let cp = &tc.code_predictor_config;
    let groups = tc.num_code_groups;
    let th = tc.hidden_size;
    if groups < 2 || th == 0 || cp.hidden_size == 0 {
        return Err(Error::validation("predictor dimensions must be positive"));
    }
    let group_tables = groups.saturating_sub(1);
    if pw.layers.is_empty()
        || pw.lm_heads.len() < group_tables
        || pw.codec_embeddings.len() < group_tables
    {
        return Err(Error::validation(
            "predictor weight counts below code groups",
        ));
    }
    if talker_hidden_row.elem_count() != th {
        return Err(Error::validation("talker hidden row length mismatch"));
    }
    let th_row = talker_hidden_row.reshape((1, th))?;
    let c0_row = lookup_row(talker_codec_embedding, first_code, th)?;

    cancel()?;
    let geom = AttnGeom {
        eps: f64::from(cp.rms_norm_eps),
        theta: f64::from(cp.rope_theta),
        heads: cp.num_attention_heads,
        kv_heads: cp.num_key_value_heads,
        head_dim: cp.head_dim,
    };
    let eps = f64::from(cp.rms_norm_eps);
    let p0 = project_code_predictor_input(
        &th_row,
        pw.small_to_mtp_w.as_ref(),
        pw.small_to_mtp_b.as_ref(),
    )?
    .reshape((1, 1, cp.hidden_size))?;
    let p1 = project_code_predictor_input(
        &c0_row,
        pw.small_to_mtp_w.as_ref(),
        pw.small_to_mtp_b.as_ref(),
    )?
    .reshape((1, 1, cp.hidden_size))?;
    let prefill_x = Tensor::cat(&[&p0, &p1], 1)?;
    let mut caches: Vec<Option<(Tensor, Tensor)>> = vec![None; pw.layers.len()];
    let mut rng = StdRng::seed_from_u64(seed);

    let pre_out = forward_layers_cached(&prefill_x, &pw.layers, &geom, &mut caches)?;
    let pre_last = pre_out.narrow(1, 1, 1)?;
    let pre_h = rms_norm(&pre_last, &pw.norm, eps)?;
    let pre_logits = linear(&pre_h, &pw.lm_heads[0], None)?;
    let mut code = sample_next(&pre_logits, sub_params, &mut rng)?;
    let mut out_codes = Vec::with_capacity(groups);
    out_codes.push(first_code);
    out_codes.push(code);

    for group in 1..group_tables {
        cancel()?;
        let row = lookup_row(&pw.codec_embeddings[group - 1], code, th)?;
        let proj = project_code_predictor_input(
            &row,
            pw.small_to_mtp_w.as_ref(),
            pw.small_to_mtp_b.as_ref(),
        )?;
        let step_x = proj.reshape((1, 1, cp.hidden_size))?;
        let step_out = forward_layers_cached(&step_x, &pw.layers, &geom, &mut caches)?;
        let h = rms_norm(&step_out, &pw.norm, eps)?;
        let logits = linear(&h, &pw.lm_heads[group], None)?;
        code = sample_next(&logits, sub_params, &mut rng)?;
        out_codes.push(code);
    }
    Ok(out_codes)
}
