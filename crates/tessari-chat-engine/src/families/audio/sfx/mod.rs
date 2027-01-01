//! Stable Audio 3 Small native SFX family: T5Gemma conditioner, DiT sampler and SAME decoder.

mod autoencoder;
mod blocks;
mod conditioner;
mod config;
mod dit;
mod ditmath;
mod ditweights;
mod geometry;
mod guidance;
mod keymap;
mod rawcfg;
mod request;
mod sameweights;
mod sampler;
mod schedule;
mod solver;
mod stack;
mod t5config;
mod t5gemma;
mod t5weights;
mod tokenize;
mod units;

pub use autoencoder::{decode_sfx_latents, same_decode_chunk, same_transformer_stack};
pub use blocks::{dit_block_forward, dit_cross_attn, dit_self_attn, BlockAux, SfxDitLayerWeights};
pub use conditioner::{
    assemble_conditioned, normalized_seconds_value, seconds_embedding_from_fourier,
    seconds_fourier_features, ConditionedText, SfxConditioner, SfxConditionerParts,
};
pub use config::{StableAudioConfig, T5GemmaConfig};
pub use dit::{
    build_condition, default_rotary_dims, dit_forward, global_modulation_planes,
    DitConditioningTensors, SfxDitConfig, SfxDitTopWeights,
};
pub use ditmath::{
    adaln_plain_rmsnorm, gate_sigmoid_1_minus, mlp_two_silu, modulation_plane, packed_swiglu,
    partial_neox_rope, value_mask_attention, MOD_PLANES,
};
pub use ditweights::SfxDitWeights;
pub use geometry::{
    decode_starts, decoder_graph_latents, same_block_tokens, stitch_chunks, SfxSameConfig,
    SAME_CHUNK_LATENTS, SAME_CHUNK_OVERLAP,
};
pub use guidance::{apg_combine, apg_reference, linear_cfg, ApgConfig};
pub use keymap::{
    sfx_allow_unused_prefixes, sfx_allow_unused_prefixes_for, sfx_model_expected_keys,
    sfx_model_expected_keys_for, sfx_t5_expected_keys, sfx_t5_expected_keys_for, SfxKeyCounts,
};
pub use request::SfxRequest;
pub use sameweights::SfxSameDecoderWeights;
pub use sampler::{plan_latent_shape, postprocess_audio, LatentPlan};
pub use schedule::{make_schedule, shift_timestep, shifted_full_timestep, shifted_logsnr_timestep};
pub use solver::{draw_standard_normal, euler_step, pingpong_step, run_sampler, SamplerRunConfig};
pub use t5gemma::{
    gemma_rms_norm, key_padding_mask_2d, scaled_token_embedding, softcap_logits, t5_attention,
    t5_encode, t5_encode_with_mask_mode, t5_layer_forward, tanh_gelu_tensor, tanh_gelu_value,
};
pub use t5weights::{T5EncoderWeights, T5LayerWeights};
pub use tokenize::{SfxTokenizer, TokenizedPrompt, T5_TOKENIZER_SIDECAR};
pub use units::{
    dyt_norm, merge_weight_norm, same_feed_forward, same_rope_partial, same_self_attention,
    same_transformer_layer, split_same_qkv, SameFfWeights, SameQkvTensors, SfxSameLayerWeights,
    SfxSameNormWeights,
};

mod descriptor;
mod engine;
mod instance;
mod pipeline;
mod plugin;
mod runner;
mod sidecar;

pub use self::descriptor::{sfx_descriptor, SFX_FAMILY_ID};
pub use self::engine::{SfxBackend, SfxEngine};
pub use self::instance::{sfx_request_from_job, SfxInstance};
pub use self::pipeline::{run_sfx_phases, SfxPhaseHooks, SfxPhaseState};
pub use self::plugin::SfxFamilyPlugin;
pub use self::sidecar::{
    write_sfx_outputs_atomic, SfxSidecarRecord, SFX_ATTRIBUTION, SFX_LICENSE_NAME,
    SFX_LICENSE_NOTICE, SFX_LICENSE_URL,
};

#[cfg(test)]
mod accounting_tests;
#[cfg(test)]
mod decode_tests;
#[cfg(test)]
mod duration_tests;
#[cfg(test)]
mod embed_tests;
#[cfg(test)]
mod encoder_tests;
#[cfg(test)]
mod forward_tests;
#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod layer_tests;
#[cfg(test)]
mod loop_tests;
#[cfg(test)]
mod math_tests;
#[cfg(test)]
mod metal_tests;
#[cfg(test)]
mod parity_tests;
#[cfg(test)]
mod same_tests;
#[cfg(test)]
mod shape_tests;
#[cfg(test)]
mod smoke_helpers_tests;
#[cfg(test)]
mod smoke_tests;
#[cfg(test)]
mod strictness_tests;
#[cfg(test)]
mod t5golden;
#[cfg(test)]
mod testkit;

#[cfg(test)]
mod glue_tests;
#[cfg(test)]
mod handoff_tests;
#[cfg(test)]
mod jobs_tests;
#[cfg(test)]
mod pipe_tests;
#[cfg(test)]
mod reg_tests;
#[cfg(test)]
mod writer_tests;
