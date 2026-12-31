//! Qwen3-TTS logits processors, seeded sampling and cancellable code-step loop seam.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use rand::rngs::StdRng;
use rand::Rng;

use crate::error::{Error, Result};

/// Sampling options for talker first-code or code-predictor logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            do_sample: false,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
        }
    }
}

/// Select first maximal logit index (strict `>`, ties pick first index).
pub fn argmax(logits: &[f32]) -> Result<usize> {
    if logits.is_empty() {
        return Err(Error::validation("argmax requires non-empty logits"));
    }
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    Ok(best)
}

/// Divide logits by finite positive temperature (`1.0` no-op after validation).
pub fn apply_temperature(logits: &mut [f32], temperature: f32) -> Result<()> {
    if temperature <= 0.0 || !temperature.is_finite() {
        return Err(Error::validation("temperature must be finite and positive"));
    }
    if temperature != 1.0 {
        for s in logits.iter_mut() {
            *s /= temperature;
        }
    }
    Ok(())
}

/// Apply HF repetition penalty once per unique in-range history token.
pub fn apply_repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) -> Result<()> {
    if penalty == 1.0 || history.is_empty() {
        return Ok(());
    }
    if penalty <= 0.0 || !penalty.is_finite() {
        return Err(Error::validation(
            "repetition_penalty must be finite and positive",
        ));
    }
    let mut seen = BTreeSet::<u32>::new();
    for &token in history {
        if !seen.insert(token) {
            continue;
        }
        if let Ok(idx) = usize::try_from(token) {
            if idx < logits.len() {
                let s = &mut logits[idx];
                *s = if *s < 0.0 { *s * penalty } else { *s / penalty };
            }
        }
    }
    Ok(())
}

/// Apply HF top-k threshold suppression (`0` disables, ties at threshold kept, `min_keep=1`).
pub fn apply_top_k(logits: &mut [f32], top_k: usize) -> Result<()> {
    if top_k == 0 || logits.is_empty() {
        return Ok(());
    }
    let len = logits.len();
    let keep = top_k.max(1).min(len);
    if keep >= len {
        return Ok(());
    }
    let mut vals: Vec<f32> = logits.to_vec();
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
    let threshold = vals[keep.saturating_sub(1)];
    for s in logits.iter_mut() {
        if *s < threshold {
            *s = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

/// Apply HF nucleus top-p bottom-up cumulative cutoff (`min_tokens_to_keep = 1`).
pub fn apply_top_p(logits: &mut [f32], top_p: f32) -> Result<()> {
    if top_p >= 1.0 || top_p.is_nan() {
        return Ok(());
    }
    if top_p < 0.0 || !top_p.is_finite() {
        return Err(Error::validation("top_p must be finite in [0, 1]"));
    }
    if logits.is_empty() {
        return Ok(());
    }
    let mut sorted: Vec<usize> = logits
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_finite())
        .map(|(i, _)| i)
        .collect();
    if sorted.is_empty() {
        return Ok(());
    }
    sorted.sort_by(|&lhs, &rhs| {
        let a = logits[lhs];
        let b = logits[rhs];
        if a < b {
            Ordering::Less
        } else if a > b {
            Ordering::Greater
        } else {
            lhs.cmp(&rhs)
        }
    });
    let last_idx = sorted[sorted.len().saturating_sub(1)];
    let max_score = logits[last_idx];
    let mut weights: Vec<f64> = Vec::with_capacity(sorted.len());
    let mut total = 0.0f64;
    for &tok in &sorted {
        let w = f64::from(logits[tok] - max_score).exp();
        weights.push(w);
        total += w;
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(Error::validation("top_p probability mass is invalid"));
    }
    let remove_mass = 1.0 - f64::from(top_p);
    let min_keep = 1usize.min(sorted.len());
    let protected_from = sorted.len().saturating_sub(min_keep);
    let mut cumulative = 0.0f64;
    for (index, &tok) in sorted.iter().enumerate() {
        cumulative += weights[index] / total;
        if index < protected_from && cumulative <= remove_mass {
            logits[tok] = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

/// Apply main talker EOS, last-1024 suppression and repetition penalty processors.
pub fn apply_main_talker_processors(
    logits: &mut [f32],
    vocab_size: usize,
    codec_eos: usize,
    step: usize,
    repetition_penalty: f32,
    history: &[u32],
) -> Result<()> {
    if logits.len() != vocab_size {
        return Err(Error::validation("main talker logits size mismatch"));
    }
    if step < 2 && codec_eos < vocab_size {
        logits[codec_eos] = f32::NEG_INFINITY;
    }
    let suppress_start = vocab_size.saturating_sub(1024);
    for (token, val) in logits
        .iter_mut()
        .enumerate()
        .take(vocab_size)
        .skip(suppress_start)
    {
        if token != codec_eos {
            *val = f32::NEG_INFINITY;
        }
    }
    if repetition_penalty != 1.0 {
        if repetition_penalty <= 0.0 || !repetition_penalty.is_finite() {
            return Err(Error::validation(
                "repetition_penalty must be positive and finite",
            ));
        }
        apply_repetition_penalty(logits, history, repetition_penalty)?;
    }
    Ok(())
}

/// Greedy argmax (`do_sample=false`) or temperature/top-k/top-p seeded draw (`do_sample=true`).
pub fn sample_or_argmax(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut StdRng,
) -> Result<usize> {
    if logits.is_empty() {
        return Err(Error::validation("sampler cannot select from empty logits"));
    }
    if !params.do_sample {
        return argmax(logits);
    }
    let mut scores = logits.to_vec();
    apply_temperature(&mut scores, params.temperature)?;
    apply_top_k(&mut scores, params.top_k)?;
    let effective_top_p = if params.top_p > 0.0 {
        params.top_p
    } else {
        1.0
    };
    apply_top_p(&mut scores, effective_top_p)?;

    let mut idxs = Vec::<usize>::new();
    let mut raw_scores = Vec::<f32>::new();
    let mut max_s = f32::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        if s.is_finite() {
            if s > max_s {
                max_s = s;
            }
            idxs.push(i);
            raw_scores.push(s);
        }
    }
    if idxs.is_empty() {
        return Err(Error::validation("sampler has no finite logits"));
    }
    let mut total = 0.0f64;
    let mut weights = Vec::<f64>::with_capacity(idxs.len());
    for &s in &raw_scores {
        let w = f64::from(s - max_s).exp();
        weights.push(w);
        total += w;
    }
    let draw = rng.gen_range(0.0..1.0f64) * total;
    let mut cum = 0.0f64;
    let mut chosen = idxs[idxs.len().saturating_sub(1)];
    for (&idx, &w) in idxs.iter().zip(weights.iter()) {
        cum += w;
        if draw < cum {
            chosen = idx;
            break;
        }
    }
    Ok(chosen)
}

/// Run code steps checking cancellation before each step and stopping on EOS (`None`) or cap.
pub fn run_cancellable_code_loop<C, F>(
    max_new_tokens: usize,
    mut cancel: C,
    mut step_fn: F,
) -> Result<Vec<u32>>
where
    C: FnMut() -> Result<()>,
    F: FnMut(usize, &[u32]) -> Result<Option<u32>>,
{
    if max_new_tokens == 0 {
        return Err(Error::validation("max_new_tokens must be >= 1"));
    }
    let mut history = Vec::<u32>::new();
    for step in 0..max_new_tokens {
        cancel()?;
        match step_fn(step, &history)? {
            Some(code) => history.push(code),
            None => break,
        }
    }
    Ok(history)
}
