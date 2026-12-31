//! Qwen3-TTS talker prefill embedding assembly from prompt tokens and conditioning.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

use super::condition::codec_condition;
use super::{Qwen3TtsConfig, TtsModelType};

/// Validated assistant token sequence and optional instruct token sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedPrompt {
    pub(crate) input_ids: Vec<u32>,
    pub(crate) instruct_ids: Vec<u32>,
}

impl TokenizedPrompt {
    /// Construct from token ID vectors enforcing minimum assistant prompt length (`>= 8`).
    pub fn from_validated_parts(input_ids: Vec<u32>, instruct_ids: Vec<u32>) -> Result<Self> {
        if input_ids.len() < 8 {
            return Err(Error::validation(
                "assistant input_ids must have at least 8 tokens",
            ));
        }
        Ok(Self {
            input_ids,
            instruct_ids,
        })
    }

    /// Full assistant sequence token IDs.
    pub fn input_ids(&self) -> &[u32] {
        &self.input_ids
    }

    /// Optional instruct token IDs.
    pub fn instruct_ids(&self) -> &[u32] {
        &self.instruct_ids
    }

    /// Role prefix IDs (`input_ids[0..3]`).
    pub fn role_ids(&self) -> &[u32] {
        &self.input_ids[..3]
    }

    /// Body text token IDs (`input_ids[3..len-5]`).
    pub fn text_ids(&self) -> &[u32] {
        &self.input_ids[3..self.input_ids.len().saturating_sub(5)]
    }
}

/// Talker prompt mode selecting speaker/instruct/clone prefill assembly branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptMode {
    CustomVoice,
    VoiceDesign,
    BaseXVector,
}

/// Text conditioning layout (`Prefill` default or `Incremental` trailing rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TextConditioningMode {
    #[default]
    Prefill,
    Incremental,
}

/// Inputs selecting the prompt prefill assembly branch and conditioning values.
#[derive(Clone, Copy)]
pub struct PrefillInputs<'a> {
    pub mode: PromptMode,
    pub prompt: &'a TokenizedPrompt,
    pub language: &'a str,
    pub speaker: Option<&'a str>,
    pub text_cond: TextConditioningMode,
    pub speaker_embedding: Option<&'a Tensor>,
}

/// Assembled prefill prompt matrix, trailing text rows and saved `tts_pad` vector.
#[derive(Debug)]
pub struct PromptEmbeddingState {
    pub prompt: Tensor,
    pub trailing_text: Tensor,
    pub tts_pad: Tensor,
}

fn row1(t: &Tensor, idx: usize) -> Result<Tensor> {
    Ok(t.narrow(0, idx, 1)?)
}

fn check_block(t: &Tensor, rows: usize, h: usize, ctx: &str) -> Result<()> {
    if t.dims() != [rows, h] {
        return Err(Error::validation(format!(
            "{ctx} tensor shape {:?} expected [{rows}, {h}]",
            t.dims()
        )));
    }
    Ok(())
}

fn speaker_row_from(input: Option<&Tensor>, h: usize) -> Result<Tensor> {
    let t = input
        .ok_or_else(|| Error::validation("Base x_vector prefill requires speaker_embedding"))?;
    let r2 = if t.dims() == [h] {
        t.unsqueeze(0)?
    } else {
        t.clone()
    };
    check_block(&r2, 1, h, "speaker_embedding")?;
    Ok(r2)
}

/// Build prompt prefill embeddings and trailing text from lookup/projection closures.
pub fn build_prefill_state(
    cfg: &Qwen3TtsConfig,
    inputs: &PrefillInputs<'_>,
    embed_text: &dyn Fn(&[u32]) -> Result<Tensor>,
    embed_codec: &dyn Fn(&[u32]) -> Result<Tensor>,
    text_project: &dyn Fn(&Tensor) -> Result<Tensor>,
) -> Result<PromptEmbeddingState> {
    let t = &cfg.talker_config;
    let h = t.hidden_size;
    let mode_ok = match inputs.mode {
        PromptMode::CustomVoice => {
            cfg.tts_model_type == TtsModelType::CustomVoice && inputs.speaker.is_some()
        }
        PromptMode::VoiceDesign => cfg.tts_model_type == TtsModelType::VoiceDesign,
        PromptMode::BaseXVector => cfg.tts_model_type == TtsModelType::Base,
    };
    if !mode_ok {
        return Err(Error::validation(
            "prompt mode incompatible with model variant or missing speaker",
        ));
    }

    let spk_hint: Option<&str> = if inputs.mode == PromptMode::CustomVoice {
        inputs.speaker
    } else {
        None
    };
    let cond = codec_condition(t, inputs.language, spk_hint)?;

    let raw_special = embed_text(&[
        cfg.tts_bos_token_id,
        cfg.tts_eos_token_id,
        cfg.tts_pad_token_id,
    ])?;
    let tts_proj = text_project(&raw_special)?;
    check_block(&tts_proj, 3, h, "tts_special")?;
    let tts_bos = row1(&tts_proj, 0)?;
    let tts_eos = row1(&tts_proj, 1)?;
    let tts_pad_row = row1(&tts_proj, 2)?;
    let tts_pad_1d = tts_pad_row.squeeze(0)?;

    let prefix_embed = embed_codec(&cond.prefix)?;
    let mut sp_row: Option<Tensor> = None;
    match inputs.mode {
        PromptMode::CustomVoice => {
            let sid = cond
                .speaker
                .ok_or_else(|| Error::validation("missing speaker id for CustomVoice"))?;
            let st = embed_codec(&[sid])?;
            check_block(&st, 1, h, "speaker codec embedding")?;
            sp_row = Some(st);
        }
        PromptMode::BaseXVector => sp_row = Some(speaker_row_from(inputs.speaker_embedding, h)?),
        PromptMode::VoiceDesign => {}
    }
    let tail_embed = embed_codec(&[t.codec_pad_id, t.codec_bos_id])?;
    check_block(&tail_embed, 2, h, "codec pad/bos")?;
    let mut cblocks: Vec<&Tensor> = vec![&prefix_embed];
    if let Some(sr) = sp_row.as_ref() {
        cblocks.push(sr);
    }
    cblocks.push(&tail_embed);
    let codec_embed = Tensor::cat(&cblocks, 0)?;
    if codec_embed.rank() != 2 || codec_embed.dims()[1] != h || codec_embed.dims()[0] < 3 {
        return Err(Error::validation("invalid codec_embed assembled shape"));
    }
    let c_len = codec_embed.dims()[0];
    let cm2 = c_len.saturating_sub(2);
    let c_m1 = c_len.saturating_sub(1);

    let mut pblocks: Vec<Tensor> = Vec::new();
    if matches!(
        inputs.mode,
        PromptMode::CustomVoice | PromptMode::VoiceDesign
    ) && !inputs.prompt.instruct_ids().is_empty()
    {
        let ins_ids = inputs.prompt.instruct_ids();
        let proj_ins = text_project(&embed_text(ins_ids)?)?;
        check_block(&proj_ins, ins_ids.len(), h, "instruct")?;
        pblocks.push(proj_ins);
    }
    let role_ids = inputs.prompt.role_ids();
    let proj_role = text_project(&embed_text(role_ids)?)?;
    check_block(&proj_role, 3, h, "role")?;
    pblocks.push(proj_role);

    let pad_sum = tts_pad_row.broadcast_add(&codec_embed.narrow(0, 0, cm2)?)?;
    pblocks.push(pad_sum);
    let c_pad_row = row1(&codec_embed, cm2)?;
    pblocks.push(tts_bos.broadcast_add(&c_pad_row)?);

    let text_ids = inputs.prompt.text_ids();
    let proj_text = text_project(&embed_text(text_ids)?)?;
    check_block(&proj_text, text_ids.len(), h, "text")?;
    let text_embed = if text_ids.is_empty() {
        tts_eos
    } else {
        Tensor::cat(&[&proj_text, &tts_eos], 0)?
    };
    check_block(
        &text_embed,
        text_ids.len().saturating_add(1),
        h,
        "text_embed",
    )?;

    let trailing_text = if inputs.mode == PromptMode::BaseXVector
        && inputs.text_cond == TextConditioningMode::Incremental
    {
        let first_t = row1(&text_embed, 0)?;
        pblocks.push(first_t.broadcast_add(&row1(&codec_embed, c_m1)?)?);
        let rem = text_embed.dims()[0].saturating_sub(1);
        if rem == 0 {
            Tensor::zeros(vec![0, h], DType::F32, text_embed.device())?
        } else {
            text_embed.narrow(0, 1, rem)?
        }
    } else {
        pblocks.push(text_embed.broadcast_add(&c_pad_row)?);
        pblocks.push(tts_pad_row.broadcast_add(&row1(&codec_embed, c_m1)?)?);
        tts_pad_row
    };

    let refs: Vec<&Tensor> = pblocks.iter().collect();
    let prompt = Tensor::cat(&refs, 0)?;
    if prompt.rank() != 2 || prompt.dims()[1] != h {
        return Err(Error::validation("assembled prompt has invalid shape"));
    }
    Ok(PromptEmbeddingState {
        prompt,
        trailing_text,
        tts_pad: tts_pad_1d,
    })
}
