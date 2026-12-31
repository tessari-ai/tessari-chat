//! Planner CFG combination and reference-order sampling warpers with seeded CPU RNG.

use num_traits::ToPrimitive;
use rand::rngs::StdRng;
use rand::Rng;

use crate::error::{Error, Result};

/// Sampling hyperparameters for one planner token draw (`top_k=0` disables, `top_p>=1.0` disables).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannerSamplingParams {
    /// Planner CFG scale (`1.0` uses positive logits only).
    pub cfg_scale: f64,
    /// Sampling temperature (`<= 0.0` performs greedy argmax).
    pub temperature: f64,
    /// Nucleus cumulative probability threshold (`< 1.0` active).
    pub top_p: f64,
    /// Top-k count cutoff (`0` disables).
    pub top_k: usize,
    /// Minimum relative probability threshold (`> 0.0` active).
    pub min_p: f64,
}

impl Default for PlannerSamplingParams {
    fn default() -> Self {
        Self {
            cfg_scale: 1.5,
            temperature: 0.85,
            top_p: 0.9,
            top_k: 50,
            min_p: 0.0,
        }
    }
}

/// Token ID band boundaries of the audio code interval and end-of-sequence token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenIdBands {
    /// First audio code token ID (`151,669`).
    pub audio_start_id: u32,
    /// One-past-last audio code token ID (`215,669`).
    pub audio_end_id: u32,
    /// Planner end-of-sequence token ID (`151,645`).
    pub eos_token_id: u32,
}

impl Default for TokenIdBands {
    fn default() -> Self {
        Self {
            audio_start_id: 151_669,
            audio_end_id: 215_669,
            eos_token_id: 151_645,
        }
    }
}

fn softmax_f64(values: &[f32]) -> Vec<f64> {
    let mx = values
        .iter()
        .filter(|&&v| v != f32::MIN)
        .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    if !mx.is_finite() {
        return vec![0.0; values.len()];
    }
    let exps: Vec<f64> = values
        .iter()
        .map(|&v| {
            if v == f32::MIN {
                0.0
            } else {
                (f64::from(v) - f64::from(mx)).exp()
            }
        })
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![0.0; values.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

/// Computes planner CFG logits `uncond + scale*(cond - uncond)` (`cond` when `cfg_scale == 1.0` or uncond `None`).
pub fn planner_cfg_logits(
    cond: &[f32],
    uncond: Option<&[f32]>,
    cfg_scale: f64,
) -> Result<Vec<f32>> {
    if cond.is_empty() || !cfg_scale.is_finite() {
        return Err(Error::validation(
            "planner_cfg_logits empty cond or non-finite cfg_scale",
        ));
    }
    if cfg_scale == 1.0 || uncond.is_none() {
        return Ok(cond.to_vec());
    }
    let u = uncond.ok_or_else(|| Error::validation("uncond missing for CFG"))?;
    if u.len() != cond.len() {
        return Err(Error::validation("CFG cond and uncond lengths differ"));
    }
    let s = cfg_scale
        .to_f32()
        .ok_or_else(|| Error::validation("cfg_scale f64 to f32 conversion failed"))?;
    Ok(cond
        .iter()
        .zip(u.iter())
        .map(|(&c, &uu)| uu + s * (c - uu))
        .collect())
}

/// Applies reference warper order `top_k` then `min_p` then `top_p`, setting removed entries to `f32::MIN`.
pub fn apply_sampling_warpers(logits: &[f32], params: &PlannerSamplingParams) -> Result<Vec<f32>> {
    if logits.is_empty() {
        return Err(Error::validation("sampling logits must be non-empty"));
    }
    let mut cur = logits.to_vec();

    if params.top_k > 0 {
        let k = params.top_k.min(cur.len());
        let mut vals = cur.clone();
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let kth = vals[k - 1];
        for v in cur.iter_mut() {
            if *v < kth {
                *v = f32::MIN;
            }
        }
    }

    if params.min_p > 0.0 {
        let probs = softmax_f64(&cur);
        let p_max = probs.iter().copied().fold(0.0f64, f64::max);
        let thresh = params.min_p * p_max;
        for i in 0..cur.len() {
            if probs[i] < thresh {
                cur[i] = f32::MIN;
            }
        }
    }

    if params.top_p < 1.0 {
        let mut order: Vec<usize> = (0..cur.len()).collect();
        order.sort_by(|&a, &b| {
            cur[b]
                .partial_cmp(&cur[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let sorted_vals: Vec<f32> = order.iter().map(|&i| cur[i]).collect();
        let sorted_probs = softmax_f64(&sorted_vals);
        let mut cum = 0.0f64;
        let mut rem_sorted = vec![false; order.len()];
        for (j, p) in sorted_probs.iter().enumerate() {
            cum += *p;
            rem_sorted[j] = cum > params.top_p;
        }
        let mut shifted = vec![false; order.len()];
        if order.len() > 1 {
            shifted[1..order.len()].copy_from_slice(&rem_sorted[..(order.len() - 1)]);
        }
        for (j, &orig_idx) in order.iter().enumerate() {
            if shifted[j] {
                cur[orig_idx] = f32::MIN;
            }
        }
    }

    Ok(cur)
}

fn candidate_index_to_token(idx: usize, use_eos: bool, bands: &TokenIdBands) -> Result<u32> {
    if use_eos {
        if idx == 0 {
            return Ok(bands.eos_token_id);
        }
        let off =
            u32::try_from(idx - 1).map_err(|_| Error::validation("token offset u32 overflow"))?;
        off.checked_add(bands.audio_start_id)
            .ok_or_else(|| Error::validation("audio token id addition overflow"))
    } else {
        let off = u32::try_from(idx).map_err(|_| Error::validation("token offset u32 overflow"))?;
        off.checked_add(bands.audio_start_id)
            .ok_or_else(|| Error::validation("audio token id addition overflow"))
    }
}

/// Draws one vocabulary token ID from already-warped candidate vector (greedy when `temperature <= 0`).
pub fn pick_planner_token(
    warped_candidates: &[f32],
    use_eos: bool,
    temperature: f64,
    bands: &TokenIdBands,
    rng: &mut StdRng,
) -> Result<u32> {
    if warped_candidates.is_empty() || bands.audio_end_id <= bands.audio_start_id {
        return Err(Error::validation(
            "invalid candidates or audio token band bounds",
        ));
    }
    if temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = warped_candidates[0];
        for (i, &v) in warped_candidates.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return candidate_index_to_token(best_idx, use_eos, bands);
    }

    let t = temperature
        .to_f32()
        .ok_or_else(|| Error::validation("temperature conversion failed"))?;
    if t <= 0.0 || !t.is_finite() {
        return Err(Error::validation(
            "temperature must be finite positive when > 0",
        ));
    }
    let scaled: Vec<f32> = warped_candidates.iter().map(|&v| v / t).collect();
    let probs = softmax_f64(&scaled);
    let total: f64 = probs.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return Err(Error::validation(
            "sampling distribution has zero or invalid probability mass",
        ));
    }
    let draw: f64 = rng.gen::<f64>();
    let target = draw * total;
    let mut acc = 0.0f64;
    let mut chosen_idx = 0usize;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
        }
        acc += p;
        if acc > target {
            chosen_idx = i;
            break;
        }
        chosen_idx = last_nonzero;
    }
    candidate_index_to_token(chosen_idx, use_eos, bands)
}

/// Domain constant for planner sampling sub-stream (golden-ratio SplitMix64 constant).
pub(crate) const PLANNER_STREAM_DOMAIN: u64 = 0x9E37_79B9_7F4A_7C15;
/// Domain constant for initial diffusion noise sub-stream (SplitMix64 mixing constant).
pub(crate) const NOISE_STREAM_DOMAIN: u64 = 0xBF58_476D_1CE4_E5B9;

/// Derives an independent deterministic sub-stream seed from master seed and domain constant (SplitMix64 mixer).
pub(crate) fn substream_seed(master_seed: u64, domain: u64) -> u64 {
    let mut z = master_seed ^ domain;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
