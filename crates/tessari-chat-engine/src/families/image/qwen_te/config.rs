//! Typed Qwen3-VL text/vision configuration and Qwen-Image prompt constants.

use candle_core::Tensor;

/// Special token ID of `<|image_pad|>`.
pub const IMAGE_TOKEN_ID: u32 = 151_655;
/// Special token ID of `<|vision_start|>`.
pub const VISION_START_TOKEN_ID: u32 = 151_652;
/// Special token ID of `<|vision_end|>`.
pub const VISION_END_TOKEN_ID: u32 = 151_653;
/// Special token ID of `<|video_pad|>` (never used in W004 image prompts; guarded in position math).
pub const VIDEO_TOKEN_ID: u32 = 151_656;

/// System prompt string used for image prompt formatting.
pub const SYS_PROMPT: &str = "Comprehend and analyze the provided prompt.";

/// System chat block whose tokenized length gives `_drop_idx` dynamically.
pub const SYS_CHAT_SYSTEM_STR: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Placeholder string replaced per image by `t*h*w/4` copies.
pub const IMAGE_PAD_STR: &str = "<|image_pad|>";

/// Qwen3-VL language model architecture config (verified from local `text_encoder/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct TeTextConfig {
    /// Hidden size (`4096`).
    pub hidden_size: usize,
    /// Number of text decoder layers (`36`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`32`).
    pub num_attention_heads: usize,
    /// Number of KV attention heads (`8` — GQA ratio 4).
    pub num_key_value_heads: usize,
    /// Per-head channel dimension (`128`).
    pub head_dim: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f64,
    /// RoPE theta (`5_000_000`).
    pub rope_theta: f64,
    /// Interleaved mRoPE section counts (`[24, 20, 20]`).
    pub mrope_section: [usize; 3],
    /// MLP intermediate size (`12288`).
    pub intermediate_size: usize,
}

impl TeTextConfig {
    /// Local Qwen-Image-2.1 text encoder defaults.
    pub fn qwen21_default() -> Self {
        Self {
            hidden_size: 4096,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            mrope_section: [24, 20, 20],
            intermediate_size: 12288,
        }
    }
}

impl Default for TeTextConfig {
    fn default() -> Self {
        Self::qwen21_default()
    }
}

/// Qwen3-VL vision tower architecture config (verified from local `vision_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct TeVisionConfig {
    /// Number of vision transformer blocks (`27`).
    pub depth: usize,
    /// Vision hidden size (`1152`).
    pub hidden_size: usize,
    /// Vision MLP intermediate size (`4304`).
    pub intermediate_size: usize,
    /// Vision attention head count (`16`, `head_dim = 72`).
    pub num_heads: usize,
    /// Patch size (`16`).
    pub patch_size: usize,
    /// Temporal patch size (`2`).
    pub temporal_patch_size: usize,
    /// Spatial merge size (`2`).
    pub spatial_merge_size: usize,
    /// Input image channels (`3` RGB for vision tower).
    pub in_channels: usize,
    /// Position embedding table rows (`2304`, square side `48`).
    pub num_position_embeddings: usize,
    /// Projected output hidden size (`4096`).
    pub out_hidden_size: usize,
    /// Vision block indices after which deepstack mergers run (`[8, 16, 24]`, 0-based).
    pub deepstack_visual_indexes: Vec<usize>,
    /// Vision LayerNorm epsilon (`1e-6`).
    pub ln_eps: f64,
    /// Vision rotary theta (`10000`).
    pub rope_theta: f64,
}

impl TeVisionConfig {
    /// Local Qwen-Image-2.1 vision encoder defaults.
    pub fn qwen21_default() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            in_channels: 3,
            num_position_embeddings: 2304,
            out_hidden_size: 4096,
            deepstack_visual_indexes: vec![8, 16, 24],
            ln_eps: 1e-6,
            rope_theta: 10_000.0,
        }
    }

    /// Vision head dimension (`hidden_size / num_heads = 72`).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
}

impl Default for TeVisionConfig {
    fn default() -> Self {
        Self::qwen21_default()
    }
}

/// Lifecycle event emitted by the phase-separated streaming TE runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TeLoadEvent {
    /// Vision weights loaded and resident.
    VisionLoad,
    /// Vision weights dropped before text layers begin.
    VisionDrop,
    /// Text decoder layer `i` loaded (`0..35`).
    LayerLoad(usize),
    /// Text decoder layer `i` dropped after forward (`0..35`).
    LayerDrop(usize),
}

/// Result of prompt conditioning (layer-35 hidden states BEFORE `model.norm`, sliced `[drop_idx..]`).
#[derive(Clone, Debug)]
pub struct TextConditioning {
    /// Prompt embeddings of shape `[seq_out, hidden_size]` F32.
    pub embeds: Tensor,
    /// Boolean mask of length `seq_out` marking `<|image_pad|>` positions after slicing.
    pub image_pad_mask: Vec<bool>,
    /// Number of leading system tokens removed (`_drop_idx`).
    pub drop_idx: usize,
}
