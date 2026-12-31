//! Explicit and root-derived local weight paths for Qwen-Image-2.1 loads.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::prompt::data;

/// Complete set of local weight/tokenizer paths for one Qwen-Image-2.1 load call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen21ModelPaths {
    /// DiT GGUF checkpoint path (any compatible quantization).
    pub dit_gguf: PathBuf,
    /// Text encoder safetensors path.
    pub te_safetensors: PathBuf,
    /// VAE safetensors path.
    pub vae_safetensors: PathBuf,
    /// Tokenizer JSON path for the text encoder.
    pub tokenizer_json: PathBuf,
    /// Optional directory hint where LoRA adapter files live.
    pub loras_dir_hint: Option<PathBuf>,
}

/// Default local `models/media/photo` root under user home (overridable by explicit roots).
pub fn default_media_photo_root() -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(".tessari.ai/tessari-chat/models/media/photo")
}

pub(crate) fn default_tokenizer_json(media_root: &Path) -> PathBuf {
    let local_tok = media_root.join("tokenizer/tokenizer.json");
    if local_tok.is_file() {
        return local_tok;
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let snaps = home.join(".cache/huggingface/hub/models--Qwen--Qwen-Image-2.1/snapshots");
        if let Ok(rd) = std::fs::read_dir(&snaps) {
            let mut dirs: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
            dirs.sort();
            for d in dirs {
                let cand = d.join("processor/tokenizer.json");
                if cand.is_file() {
                    return cand;
                }
            }
        }
    }
    local_tok
}

impl Qwen21ModelPaths {
    /// Build canonical component paths below `media_root` (pure path mapping, no tensor reads).
    pub fn from_media_root(media_root: &Path) -> Self {
        Self {
            dit_gguf: media_root.join("diffusion_models").join(data::OMNI_GGUF),
            te_safetensors: media_root.join("text_encoders").join(data::QWEN_CLIP),
            vae_safetensors: media_root.join("vae").join(data::QWEN_VAE),
            tokenizer_json: default_tokenizer_json(media_root),
            loras_dir_hint: Some(media_root.join("loras")),
        }
    }

    /// Build paths from caller-supplied explicit component paths (never hardcoded filenames).
    pub fn from_explicit(
        dit_gguf: PathBuf,
        te_safetensors: PathBuf,
        vae_safetensors: PathBuf,
        tokenizer_json: PathBuf,
    ) -> Self {
        Self {
            dit_gguf,
            te_safetensors,
            vae_safetensors,
            tokenizer_json,
            loras_dir_hint: None,
        }
    }
}
