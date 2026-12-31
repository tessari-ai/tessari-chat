//! Wan 2.1 T2V diffusion transformer, FastWan LoRA, schedule and sequential pipeline (`feature = "video"`).

mod blocks;
mod config;
mod dit;
mod keymap;
mod loader;
mod lora_map;
mod patchify;
mod pipeline;
mod request;
mod rope;
mod schedule;
mod spec;
mod stage;
mod weights;

#[cfg(test)]
mod cancel_tests;
#[cfg(test)]
mod clip_tests;
#[cfg(test)]
mod forward_tests;
#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod math_tests;
#[cfg(test)]
mod smoke_tests;
#[cfg(test)]
mod support;
#[cfg(test)]
mod tests;

pub use self::config::WanDitConfig;
pub use self::dit::WanDit;
pub use self::pipeline::{
    PipelinePhase, WanT2VArtifact, WanT2VPipeline, WanT2VRequest, WanVideoFormat,
};
pub use self::schedule::wan_t2v_simple_sigmas;

pub(crate) use self::blocks::{block_forward, BlockContext, BlockWeights};
pub(crate) use self::keymap::expected_gguf_logical_shapes;
pub(crate) use self::loader::{load_block_strict, load_top_weights};
pub(crate) use self::pipeline::write_partials_then_commit;
pub(crate) use self::rope::rope_cos_sin;
pub(crate) use self::spec::{seeded_latent_noise, u8_from_unit_float};
