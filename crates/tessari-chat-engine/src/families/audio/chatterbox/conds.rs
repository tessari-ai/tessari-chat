//! Typed speech and flow conditioning tensors loaded from local `.pt` archives.

use std::collections::BTreeSet;
use std::path::Path;

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::PtCheckpoint;

/// Talker conditioning tensors (speaker vector, prompt speech and emotion scale).
#[derive(Debug, Clone)]
pub struct T3Conditionals {
    /// Speaker embedding of shape `[1, 256]`.
    pub speaker_emb: Tensor,
    /// Optional audio encoder embedding (unused by text-only synthesis; expected `None`).
    pub clap_emb: Option<Tensor>,
    /// Prompt speech token IDs of shape `[1, L]`.
    pub cond_prompt_speech_tokens: Tensor,
    /// Optional precomputed prompt speech embeddings (computed lazily when `None`).
    pub cond_prompt_speech_emb: Option<Tensor>,
    /// Emotion exaggeration tensor of shape `[1, 1, 1]`.
    pub emotion_adv: Tensor,
}

/// Flow generator conditioning tensors extracted from a reference clip.
#[derive(Debug, Clone)]
pub struct GenConditionals {
    /// Prompt speech tokens of shape `[1, T_p]`.
    pub prompt_token: Tensor,
    /// Valid prompt token length tensor of shape `[1]`.
    pub prompt_token_len: Tensor,
    /// Prompt mel features of shape `[1, T_mel, 80]`.
    pub prompt_feat: Tensor,
    /// Optional prompt mel length tensor (`None` in default conditionals).
    pub prompt_feat_len: Option<Tensor>,
    /// Speaker x-vector embedding of shape `[1, 192]` for flow conditioning.
    pub embedding: Tensor,
}

/// Bundled default conditionals for talker (`t3`) and flow generator (`gen`).
#[derive(Debug, Clone)]
pub struct DefaultConditionals {
    /// Talker conditioning subset.
    pub t3: T3Conditionals,
    /// Flow generator conditioning subset.
    pub gen: GenConditionals,
}

fn load_req_tensor(
    pt: &PtCheckpoint,
    present: &BTreeSet<String>,
    dotted: &str,
    device: &Device,
) -> Result<Tensor> {
    if !present.contains(dotted) {
        return Err(Error::WeightsInvalid {
            detail: format!("conditionals archive missing tensor {dotted}"),
        });
    }
    pt.tensor(dotted, device)
}

fn load_opt_tensor(
    pt: &PtCheckpoint,
    present: &BTreeSet<String>,
    dotted: &str,
    device: &Device,
) -> Result<Option<Tensor>> {
    if present.contains(dotted) {
        Ok(Some(pt.tensor(dotted, device)?))
    } else {
        Ok(None)
    }
}

impl DefaultConditionals {
    /// Loads `conds.pt` tensors onto `device`, preserving explicit `None` fields.
    pub fn load_from_pt(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let pt = PtCheckpoint::open(path)?;
        let present: BTreeSet<String> = pt.tensor_paths().into_iter().collect();

        let speaker_emb = load_req_tensor(&pt, &present, "t3.speaker_emb", device)?;
        if speaker_emb.dims().len() != 2 || speaker_emb.dims().last().copied() != Some(256) {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "t3.speaker_emb expected [B, 256], got {:?}",
                    speaker_emb.dims()
                ),
            });
        }
        let emotion_adv = load_req_tensor(&pt, &present, "t3.emotion_adv", device)?;
        let prompt_token = load_req_tensor(&pt, &present, "gen.prompt_token", device)?;
        let prompt_feat = load_req_tensor(&pt, &present, "gen.prompt_feat", device)?;

        Ok(Self {
            t3: T3Conditionals {
                speaker_emb,
                clap_emb: load_opt_tensor(&pt, &present, "t3.clap_emb", device)?,
                cond_prompt_speech_tokens: load_req_tensor(
                    &pt,
                    &present,
                    "t3.cond_prompt_speech_tokens",
                    device,
                )?,
                cond_prompt_speech_emb: load_opt_tensor(
                    &pt,
                    &present,
                    "t3.cond_prompt_speech_emb",
                    device,
                )?,
                emotion_adv,
            },
            gen: GenConditionals {
                prompt_token,
                prompt_token_len: load_req_tensor(&pt, &present, "gen.prompt_token_len", device)?,
                prompt_feat,
                prompt_feat_len: load_opt_tensor(&pt, &present, "gen.prompt_feat_len", device)?,
                embedding: load_req_tensor(&pt, &present, "gen.embedding", device)?,
            },
        })
    }

    /// Rebuilds conditionals with `emotion_adv` filled with `exaggeration`, keeping speaker and flow fixed.
    pub fn with_exaggeration(&self, exaggeration: f32) -> Result<Self> {
        if !exaggeration.is_finite() {
            return Err(Error::validation("exaggeration must be finite"));
        }
        let emotion_adv = Tensor::full(exaggeration, (1, 1, 1), self.t3.emotion_adv.device())?;
        Ok(Self {
            t3: T3Conditionals {
                speaker_emb: self.t3.speaker_emb.clone(),
                clap_emb: self.t3.clap_emb.clone(),
                cond_prompt_speech_tokens: self.t3.cond_prompt_speech_tokens.clone(),
                cond_prompt_speech_emb: self.t3.cond_prompt_speech_emb.clone(),
                emotion_adv,
            },
            gen: self.gen.clone(),
        })
    }
}

/// Maximum decoder reference samples (`10 * 24000` = 10 seconds at 24 kHz).
pub const DEC_COND_LEN: usize = 240_000;
/// Maximum encoder/prompt reference samples (`6 * 16000` = 6 seconds at 16 kHz).
pub const ENC_COND_LEN: usize = 96_000;

/// Returns prefix slice of `samples` of length at most `DEC_COND_LEN` (never pads or reads past end).
pub fn dec_cond_prefix(samples: &[f32]) -> &[f32] {
    &samples[..samples.len().min(DEC_COND_LEN)]
}

/// Returns prefix slice of `samples` of length at most `ENC_COND_LEN` (never pads or reads past end).
pub fn enc_cond_prefix(samples: &[f32]) -> &[f32] {
    &samples[..samples.len().min(ENC_COND_LEN)]
}

/// Applies flow prompt-token crop rule: when mel length != 2 * token count, crops tokens to `prompt_feat_t / 2`.
///
/// Returns `(cropped_tokens, prompt_token_len)` with `prompt_token_len` equal to the cropped length.
pub fn slice_embed_ref_prompt_tokens(
    raw_tokens: &[i64],
    prompt_feat_t: usize,
) -> (Vec<i64>, usize) {
    let twice = raw_tokens.len().saturating_mul(2);
    if prompt_feat_t != twice {
        let target = (prompt_feat_t / 2).min(raw_tokens.len());
        (raw_tokens[..target].to_vec(), target)
    } else {
        (raw_tokens.to_vec(), raw_tokens.len())
    }
}
