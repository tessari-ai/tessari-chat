//! Prompt metadata assembly matching the four reference prompt templates and planner metadata.

use num_traits::ToPrimitive;

use crate::error::{Error, Result};

use super::request::MusicRequest;
use super::tokenize::PromptTokenizer;

const LM_TEMPLATE: &str = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n<|im_start|>user\n# Caption\n{caption}\n\n# Lyric\n{lyrics}\n<|im_end|>\n<|im_start|>assistant\n{cot}\n\n<|im_end|>\n";
const LYRICS_TEMPLATE: &str = "# Languages\n{lang}\n\n# Lyric\n{lyrics}<|endoftext|><|endoftext|>";
const QWEN06_TEMPLATE: &str = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{caption}\n\n# Metas\n{metas}\n<|endoftext|>\n<|endoftext|>";
const EMPTY_THINK: &str = "<think>\n\n</think>";

/// Planner metadata bundled alongside the four prompt strings.
#[derive(Clone, Debug, PartialEq)]
pub struct LmMetadata {
    /// Minimum planner codes target (`5 * ceil(duration_sec)` on default route).
    pub min_tokens: usize,
    /// Maximum planner codes target (equal to `min_tokens` on default node route).
    pub max_tokens: usize,
    /// Planner random seed.
    pub seed: u64,
    /// Whether planner code generation is enabled.
    pub generate_audio_codes: bool,
    /// Planner CFG scale.
    pub cfg_scale: f64,
    /// Planner temperature.
    pub temperature: f64,
    /// Planner `top_p`.
    pub top_p: f64,
    /// Planner `top_k` numeric value.
    pub top_k: f64,
    /// Planner `min_p`.
    pub min_p: f64,
}

/// Four formatted prompt strings for planner positive/negative, lyric encoder and text condition encoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptSet {
    /// Positive planner prompt (`lm_template` with think-CoT block).
    pub lm_prompt: String,
    /// Negative planner prompt (`lm_template` with empty think block).
    pub lm_prompt_negative: String,
    /// Lyric encoder prompt (`# Languages` + `# Lyric` + two end tokens).
    pub lyrics: String,
    /// Text condition prompt (`# Instruction` + `# Caption` + `# Metas` + two end tokens).
    pub qwen3_06b: String,
}

/// Token ID vectors for each of the four prompts (single sequence each, `disable_weights=True`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedPrompts {
    /// Token IDs of `lm_prompt`.
    pub lm_prompt_ids: Vec<u32>,
    /// Token IDs of `lm_prompt_negative`.
    pub lm_prompt_negative_ids: Vec<u32>,
    /// Token IDs of `lyrics`.
    pub lyrics_ids: Vec<u32>,
    /// Token IDs of `qwen3_06b`.
    pub qwen3_06b_ids: Vec<u32>,
}

fn timesig_clean(ts: &str) -> String {
    ts.strip_suffix("/4").unwrap_or(ts).to_string()
}

/// Builds planner metadata (`min_tokens == max_tokens == 5 * ceil(duration_sec)` on default route).
pub fn build_lm_metadata(req: &MusicRequest, resolved_seed: u64) -> Result<LmMetadata> {
    let ceil_d = req.duration_sec.ceil();
    let d_usize = ceil_d
        .to_usize()
        .ok_or_else(|| Error::validation("duration ceil to usize conversion failed"))?;
    let tokens_duration = d_usize
        .checked_mul(5)
        .ok_or_else(|| Error::validation("planner token count multiplication overflow"))?;
    let top_k_f = req
        .top_k
        .to_f64()
        .ok_or_else(|| Error::validation("top_k to f64 conversion failed"))?;
    Ok(LmMetadata {
        min_tokens: tokens_duration,
        max_tokens: tokens_duration,
        seed: resolved_seed,
        generate_audio_codes: req.generate_audio_codes,
        cfg_scale: req.cfg_scale,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: top_k_f,
        min_p: req.min_p,
    })
}

/// Builds the four reference prompt strings from a validated music request and explicit resolved seed.
pub fn build_prompts(req: &MusicRequest, resolved_seed: u64) -> Result<PromptSet> {
    req.validate()?;
    let meta = build_lm_metadata(req, resolved_seed)?;
    let text = req.tags.trim();
    let text_negative = text;
    let lyrics_raw = req.lyrics.as_str();
    let lyrics_trim = lyrics_raw.trim();
    let ceil_d = req.duration_sec.ceil();
    let dur_i = ceil_d
        .to_i64()
        .ok_or_else(|| Error::validation("duration ceil to i64 failed"))?;
    let ts_clean = timesig_clean(&req.timesignature);

    let mut cot_lines: Vec<String> = Vec::new();
    if let Some(bpm) = req.bpm {
        cot_lines.push(format!("bpm: {bpm}"));
    }
    cot_lines.push(format!("duration: {dur_i}"));
    if let Some(ks) = &req.keyscale {
        if ks.as_str() != "unspecified" {
            cot_lines.push(format!("keyscale: {}", ks.as_str()));
        }
    }
    if ts_clean != "unspecified" {
        cot_lines.push(format!("timesignature: {ts_clean}"));
    }
    let meta_yaml = cot_lines.join("\n");
    let cot_text = format!("<think>\n{meta_yaml}\n</think>");

    let bpm_cap = req.bpm.map_or_else(|| "N/A".to_string(), |b| b.to_string());
    let ks_cap = req
        .keyscale
        .as_ref()
        .map_or_else(|| "N/A".to_string(), |k| k.as_str().to_string());
    let meta_cap = format!(
        "- bpm: {bpm_cap}\n- timesignature: {ts_clean}\n- keyscale: {ks_cap}\n- duration: {dur_i} seconds"
    );

    let lm_prompt = LM_TEMPLATE
        .replace("{caption}", text)
        .replace("{lyrics}", lyrics_trim)
        .replace("{cot}", &cot_text);
    let lm_prompt_negative = LM_TEMPLATE
        .replace("{caption}", text_negative)
        .replace("{lyrics}", lyrics_trim)
        .replace("{cot}", EMPTY_THINK);
    let lyrics_prompt = LYRICS_TEMPLATE
        .replace("{lang}", &req.language)
        .replace("{lyrics}", lyrics_raw);
    let qwen_prompt = QWEN06_TEMPLATE
        .replace("{caption}", text)
        .replace("{metas}", &meta_cap);
    let _ = &meta;
    Ok(PromptSet {
        lm_prompt,
        lm_prompt_negative,
        lyrics: lyrics_prompt,
        qwen3_06b: qwen_prompt,
    })
}

/// Tokenizes each prompt string once without added special tokens or weight-parsing splits.
pub fn tokenize_prompt_set(
    tokenizer: &PromptTokenizer,
    set: &PromptSet,
) -> Result<TokenizedPrompts> {
    Ok(TokenizedPrompts {
        lm_prompt_ids: tokenizer.encode(&set.lm_prompt)?,
        lm_prompt_negative_ids: tokenizer.encode(&set.lm_prompt_negative)?,
        lyrics_ids: tokenizer.encode(&set.lyrics)?,
        qwen3_06b_ids: tokenizer.encode(&set.qwen3_06b)?,
    })
}
