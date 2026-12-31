//! Private serde wire structs for model_config.json.

use serde::Deserialize;

fn default_chunk_size() -> usize {
    32
}

fn default_sin_blocks() -> Vec<usize> {
    vec![0]
}

#[derive(Deserialize)]
pub(super) struct PatchRaw {
    pub(super) patch_size: usize,
    pub(super) channels: usize,
}

#[derive(Deserialize)]
pub(super) struct InnerPreRaw {
    pub(super) config: PatchRaw,
}

#[derive(Deserialize)]
pub(super) struct EncCfgRaw {
    pub(super) in_channels: usize,
    pub(super) channels: usize,
    pub(super) c_mults: Vec<usize>,
    pub(super) strides: Vec<usize>,
    pub(super) dim_heads: usize,
    #[serde(default = "default_chunk_size")]
    pub(super) chunk_size: usize,
    #[serde(default)]
    pub(super) chunk_midpoint_shift: bool,
}

#[derive(Deserialize)]
pub(super) struct DecCfgRaw {
    pub(super) out_channels: usize,
    pub(super) strides: Vec<usize>,
    pub(super) transformer_depths: Vec<usize>,
    #[serde(default = "default_sin_blocks")]
    pub(super) sinusoidal_blocks: Vec<usize>,
    #[serde(default = "default_chunk_size")]
    pub(super) chunk_size: usize,
    #[serde(default)]
    pub(super) conv_mapping: bool,
    #[serde(default)]
    pub(super) differential: bool,
    #[serde(default)]
    pub(super) chunk_midpoint_shift: bool,
    #[serde(default)]
    pub(super) variable_stride: bool,
    #[serde(default)]
    pub(super) mask_noise: f32,
}

#[derive(Deserialize)]
pub(super) struct WrapCfgRaw<T> {
    pub(super) config: T,
}

#[derive(Deserialize)]
pub(super) struct PreCfgRaw {
    pub(super) latent_dim: usize,
    pub(super) pretransform: InnerPreRaw,
    pub(super) encoder: WrapCfgRaw<EncCfgRaw>,
    pub(super) decoder: WrapCfgRaw<DecCfgRaw>,
}

#[derive(Deserialize)]
pub(super) struct PreRaw {
    pub(super) config: PreCfgRaw,
}

#[derive(Deserialize)]
pub(super) struct CondItemCfgRaw {
    pub(super) max_length: Option<usize>,
    pub(super) min_val: Option<f64>,
    pub(super) max_val: Option<f64>,
}

#[derive(Deserialize)]
pub(super) struct CondItemRaw {
    pub(super) id: String,
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) config: CondItemCfgRaw,
}

#[derive(Deserialize)]
pub(super) struct CondRaw {
    pub(super) cond_dim: usize,
    pub(super) configs: Vec<CondItemRaw>,
}

#[derive(Deserialize)]
pub(super) struct AttnKwRaw {
    #[serde(default)]
    pub(super) differential: bool,
}

#[derive(Deserialize)]
pub(super) struct DiffCfgRaw {
    pub(super) io_channels: usize,
    pub(super) embed_dim: usize,
    pub(super) depth: usize,
    pub(super) num_heads: usize,
    pub(super) cond_token_dim: usize,
    pub(super) global_cond_dim: usize,
    pub(super) local_add_cond_dim: usize,
    pub(super) num_memory_tokens: usize,
    #[serde(default)]
    pub(super) attn_kwargs: Option<AttnKwRaw>,
}

#[derive(Deserialize)]
pub(super) struct ShiftOptRaw {
    #[serde(rename = "type")]
    pub(super) kind: Option<String>,
    pub(super) base_shift: Option<f32>,
    pub(super) max_shift: Option<f32>,
    pub(super) min_length: Option<i64>,
    pub(super) max_length: Option<i64>,
    pub(super) use_sine: Option<bool>,
}

#[derive(Deserialize)]
pub(super) struct DiffRaw {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) diffusion_objective: String,
    pub(super) config: DiffCfgRaw,
    pub(super) sampling_distribution_shift_options: Option<ShiftOptRaw>,
}

#[derive(Deserialize)]
pub(super) struct ModelRaw {
    pub(super) io_channels: usize,
    pub(super) pretransform: PreRaw,
    pub(super) conditioning: CondRaw,
    pub(super) diffusion: DiffRaw,
}

#[derive(Deserialize)]
pub(super) struct RootRaw {
    pub(super) sample_size: usize,
    pub(super) sample_rate: u32,
    pub(super) audio_channels: usize,
    pub(super) model: ModelRaw,
}
