//! `tokenizers` wrapper and exact Qwen-Image 2.1 prompt templates + placeholder expansion.

use std::path::Path;

use tokenizers::Tokenizer;

use super::config::{IMAGE_PAD_STR, IMAGE_TOKEN_ID, SYS_CHAT_SYSTEM_STR, SYS_PROMPT};
use crate::error::{Error, Result};

/// Loaded HuggingFace `tokenizers` tokenizer with dynamically derived `_drop_idx`.
pub struct TeTokenizer {
    inner: Tokenizer,
    drop_idx: usize,
}

impl TeTokenizer {
    /// Load `tokenizer.json` from a local path (read-only) and derive `drop_idx` from system template.
    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = Tokenizer::from_file(path).map_err(|e| Error::WeightsInvalid {
            detail: format!("failed to load tokenizer.json at {}: {e}", path.display()),
        })?;
        let enc = inner.encode(SYS_CHAT_SYSTEM_STR, true).map_err(|e| {
            Error::validation(format!("tokenizer encode failed on system prompt: {e}"))
        })?;
        let drop_idx = enc.get_ids().len();
        if drop_idx == 0 {
            return Err(Error::WeightsInvalid {
                detail: "tokenizer produced empty system chat template token sequence".to_string(),
            });
        }
        Ok(Self { inner, drop_idx })
    }

    /// Tokenize `text` (`add_special_tokens = true`; checkpoint post-processor adds no specials).
    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, true)
            .map_err(|e| Error::validation(format!("tokenizer encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Leading system-role token count to drop from hidden states (`_drop_idx`).
    pub fn drop_idx(&self) -> usize {
        self.drop_idx
    }
}

/// Encoded prompt pair (formatted template, expanded `<|image_pad|>` text, IDs and image-pad mask).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedPrompt {
    /// Template string before `<|image_pad|>` expansion.
    pub formatted_text: String,
    /// Template string with `<|image_pad|>` expanded to `t*h*w/4` copies per image.
    pub expanded_text: String,
    /// Token IDs of `expanded_text`.
    pub input_ids: Vec<u32>,
    /// Per-position boolean mask where token ID equals `IMAGE_TOKEN_ID` (`151655`).
    pub image_pad_mask: Vec<bool>,
}

/// T2I text prompt template (empty prompt replaced by single space `" "`).
pub fn build_t2i_text(prompt: &str) -> String {
    let p = if prompt.is_empty() { " " } else { prompt };
    format!(
        "<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
    )
}

/// TI2I text prompt template with `<image1>`, `<image2>`... marker sequence (`n_images >= 1`).
pub fn build_ti2i_text(prompt: &str, n_images: usize) -> Result<String> {
    if n_images == 0 {
        return Err(Error::validation(
            "build_ti2i_text requires at least 1 image",
        ));
    }
    let mut seq = format!("<image1><|vision_start|>{IMAGE_PAD_STR}<|vision_end|>");
    for i in 2..=n_images {
        seq.push_str(&format!(
            " <image{i}><|vision_start|>{IMAGE_PAD_STR}<|vision_end|>"
        ));
    }
    let p = if prompt.is_empty() { " " } else { prompt };
    Ok(format!(
        "<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{seq}{p}<|im_end|>\n<|im_start|>assistant\n"
    ))
}

/// Replace each `<|image_pad|>` occurrence left-to-right with `t*h*w/(merge^2)` copies (exact count match).
pub fn expand_image_placeholders(
    text: &str,
    grids: &[[u32; 3]],
    merge_size: usize,
) -> Result<String> {
    if merge_size == 0 {
        return Err(Error::validation(
            "expand_image_placeholders merge_size must be positive",
        ));
    }
    let merge_u64 = u64::try_from(merge_size).map_err(|_| Error::validation("merge_size u64"))?;
    let merge_sq = merge_u64
        .checked_mul(merge_u64)
        .ok_or_else(|| Error::validation("merge square overflow"))?;
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut idx = 0usize;
    loop {
        let slice = text
            .get(cursor..)
            .ok_or_else(|| Error::validation("cursor char boundary invalid"))?;
        let Some(rel) = slice.find(IMAGE_PAD_STR) else {
            out.push_str(slice);
            break;
        };
        let g = grids.get(idx).ok_or_else(|| {
            Error::validation(format!(
                "prompt has more than {} `<|image_pad|>` placeholder groups than supplied image grids",
                grids.len()
            ))
        })?;
        let [t, h, w] = *g;
        let area = u64::from(t)
            .checked_mul(u64::from(h))
            .and_then(|v| v.checked_mul(u64::from(w)))
            .ok_or_else(|| Error::validation("grid volume overflow"))?;
        if area == 0 || area % merge_sq != 0 {
            return Err(Error::validation(format!(
                "grid {g:?} volume {area} not divisible by merge^2 {merge_sq}"
            )));
        }
        let slots = usize::try_from(area / merge_sq)
            .map_err(|_| Error::validation("slot count usize overflow"))?;
        out.push_str(&slice[..rel]);
        for _ in 0..slots {
            out.push_str(IMAGE_PAD_STR);
        }
        cursor = cursor
            .checked_add(rel)
            .and_then(|v| v.checked_add(IMAGE_PAD_STR.len()))
            .ok_or_else(|| Error::validation("placeholder cursor overflow"))?;
        idx = idx
            .checked_add(1)
            .ok_or_else(|| Error::validation("grid index overflow"))?;
    }
    if idx != grids.len() {
        return Err(Error::validation(format!(
            "grids supplied ({}) != placeholder groups in prompt ({idx})",
            grids.len()
        )));
    }
    Ok(out)
}

/// Build templates, expand placeholders against `grids`, tokenize and derive `image_pad_mask`.
pub fn build_tokenized_prompt(
    tokenizer: &TeTokenizer,
    prompt: &str,
    grids: &[[u32; 3]],
    merge_size: usize,
) -> Result<TokenizedPrompt> {
    let formatted_text = if grids.is_empty() {
        build_t2i_text(prompt)
    } else {
        build_ti2i_text(prompt, grids.len())?
    };
    let expanded_text = expand_image_placeholders(&formatted_text, grids, merge_size)?;
    let input_ids = tokenizer.encode_ids(&expanded_text)?;
    let image_pad_mask = input_ids.iter().map(|&id| id == IMAGE_TOKEN_ID).collect();
    Ok(TokenizedPrompt {
        formatted_text,
        expanded_text,
        input_ids,
        image_pad_mask,
    })
}
