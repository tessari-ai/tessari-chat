//! CFG combination, HF-style sampling warpers, seeded multinomial sampling and speech token cleanup.

use rand::{rngs::StdRng, Rng};

use crate::error::{Error, Result};

/// Sampling warper parameters used per T3 decoding step (in exact application order).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Temperature divisor applied when different from `1.0` (default `0.8`).
    pub temperature: f32,
    /// Repetition penalty factor (`2.0` default).
    pub repetition_penalty: f32,
    /// Minimum probability fraction of top token probability (`0.05` default).
    pub min_p: f32,
    /// Nucleus cumulative probability threshold (`1.0` default disables top-p removal).
    pub top_p: f32,
}

impl SamplingParams {
    /// Verified default sampling parameters for multilingual synthesis (`0.8, 2.0, 0.05, 1.0`).
    pub fn defaults_multilingual() -> Self {
        Self {
            temperature: 0.8,
            repetition_penalty: 2.0,
            min_p: 0.05,
            top_p: 1.0,
        }
    }

    /// Validates parameter ranges and finiteness, returning `ErrorCategory::Validation` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(Error::validation("temperature must be finite and > 0"));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(Error::validation(
                "repetition_penalty must be finite and > 0",
            ));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(Error::validation("min_p must be finite in [0, 1]"));
        }
        if !self.top_p.is_finite() || !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(Error::validation("top_p must be finite in (0, 1]"));
        }
        Ok(())
    }
}

/// Combines conditional and unconditional logits as `cond + cfg_weight * (cond - uncond)`.
pub fn combine_cfg_logits(cond: &[f32], uncond: &[f32], cfg_weight: f32) -> Result<Vec<f32>> {
    if cond.is_empty() || cond.len() != uncond.len() || !cfg_weight.is_finite() {
        return Err(Error::validation(
            "combine_cfg_logits invalid lengths or non-finite weight",
        ));
    }
    Ok(cond
        .iter()
        .zip(uncond.iter())
        .map(|(&c, &u)| c + cfg_weight * (c - u))
        .collect())
}

/// Applies repetition penalty to unique `input_ids`: negative scores multiplied, non-negative divided by `penalty`.
pub fn repetition_penalty(logits: &[f32], input_ids: &[i64], penalty: f32) -> Result<Vec<f32>> {
    if !penalty.is_finite() || penalty <= 0.0 {
        return Err(Error::validation(
            "repetition penalty must be finite and positive",
        ));
    }
    let mut out = logits.to_vec();
    for &id in input_ids {
        let idx = usize::try_from(id)
            .map_err(|_| Error::validation("negative token id in repetition penalty input"))?;
        if idx >= logits.len() {
            return Err(Error::validation(
                "token id outside logits vocabulary in repetition penalty",
            ));
        }
        let s = logits[idx];
        out[idx] = if s < 0.0 { s * penalty } else { s / penalty };
    }
    Ok(out)
}

/// Applies temperature scaling `logits / temperature`.
pub fn apply_temperature(logits: &[f32], temperature: f32) -> Result<Vec<f32>> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(Error::validation("temperature must be finite and positive"));
    }
    Ok(logits.iter().map(|&l| l / temperature).collect())
}

/// Min-p filtering: removes logits whose softmax probability is `< min_p * max_prob`, keeping top-`min_tokens_to_keep`.
pub fn min_p_filter(logits: &[f32], min_p: f32, min_tokens_to_keep: usize) -> Result<Vec<f32>> {
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(Error::validation("min_p must be in [0, 1]"));
    }
    let n = logits.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let probs = softmax_probs(logits)?;
    let top_prob = probs.iter().copied().fold(0.0f32, f32::max);
    let scaled_min_p = min_p * top_prob;
    let mut remove: Vec<bool> = probs.iter().map(|&p| p < scaled_min_p).collect();

    let k = min_tokens_to_keep.min(n);
    let mut by_prob: Vec<usize> = (0..n).collect();
    by_prob.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    for &idx in by_prob.iter().take(k) {
        remove[idx] = false;
    }

    let mut out = logits.to_vec();
    for (i, r) in remove.into_iter().enumerate() {
        if r {
            out[i] = f32::NEG_INFINITY;
        }
    }
    Ok(out)
}

/// Top-p filtering on ascending sorted logits: removes entries with ascending cumulative softmax `<= 1 - top_p`.
pub fn top_p_filter(logits: &[f32], top_p: f32, min_tokens_to_keep: usize) -> Result<Vec<f32>> {
    if !top_p.is_finite() || !(top_p > 0.0 && top_p <= 1.0) {
        return Err(Error::validation("top_p must be finite in (0, 1]"));
    }
    let n = logits.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut sorted_idx: Vec<usize> = (0..n).collect();
    sorted_idx.sort_by(|&a, &b| {
        logits[a]
            .partial_cmp(&logits[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });

    let probs = softmax_probs(logits)?;
    let mut cum = 0.0f32;
    let mut remove_sorted = vec![false; n];
    let thresh = 1.0f32 - top_p;
    for (pos, &idx) in sorted_idx.iter().enumerate() {
        cum += probs[idx];
        remove_sorted[pos] = cum <= thresh;
    }
    let k = min_tokens_to_keep.min(n);
    if k > 0 {
        for r in remove_sorted.iter_mut().skip(n - k) {
            *r = false;
        }
    }

    let mut out = logits.to_vec();
    for (pos, &orig_idx) in sorted_idx.iter().enumerate() {
        if remove_sorted[pos] {
            out[orig_idx] = f32::NEG_INFINITY;
        }
    }
    Ok(out)
}

/// Computes numerically stable softmax probabilities on a 1D logit slice.
pub fn softmax_probs(logits: &[f32]) -> Result<Vec<f32>> {
    if logits.is_empty() {
        return Ok(Vec::new());
    }
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() {
        return Err(Error::validation("all logits non-finite in softmax"));
    }
    let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::validation("softmax sum invalid"));
    }
    Ok(exps.iter().map(|&e| e / sum).collect())
}

/// Runs full sampling chain in reference order (rep penalty -> temperature -> min_p -> top_p -> softmax)
/// and draws one token index with the provided deterministic RNG.
pub fn sample_next_token(
    logits: &[f32],
    input_ids: &[i64],
    params: &SamplingParams,
    rng: &mut StdRng,
) -> Result<usize> {
    params.validate()?;
    let l1 = repetition_penalty(logits, input_ids, params.repetition_penalty)?;
    let l2 = if (params.temperature - 1.0).abs() < 1e-7 {
        l1
    } else {
        apply_temperature(&l1, params.temperature)?
    };
    let l3 = min_p_filter(&l2, params.min_p, 1)?;
    let l4 = top_p_filter(&l3, params.top_p, 1)?;
    let probs = softmax_probs(&l4)?;

    let u = rng.gen_range(0.0..1.0f64);
    let mut acc = 0.0f64;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
        }
        acc += f64::from(p);
        if u < acc {
            return Ok(i);
        }
    }
    Ok(last_nonzero)
}
