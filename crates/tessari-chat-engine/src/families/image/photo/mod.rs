//! Photo orchestration, multi-model discovery and accelerator profiles for Qwen-Image-2.1.

pub mod accelerator;
mod adapters;
pub mod catalog;
pub mod denoise;
mod job_map;
mod lifecycle;
mod metal_backend;
pub mod noise;
pub mod orchestrator;
pub mod paths;
pub mod pipeline;
pub mod pixels;
pub mod planning;
pub mod plugin;
pub mod recipe;
pub mod request;

pub use accelerator::{
    builtin_qwen21_accelerators, chatrlabs_turbo_8step_with_lora, AccelerationConfig,
    AccelerationMode, AcceleratorProfile, LoraFileSpec, ResolvedSampling, ShiftSpec,
    DEFAULT_BASE_SHIFT, DEFAULT_OFF_CFG, DEFAULT_OFF_STEPS, TURBO_PROFILE_ID,
};
pub use catalog::{
    discover_photo_models, DiscoveredModel, LoraCandidate, PhotoModelCatalog, QWEN21_FAMILY_ID,
};
pub use denoise::{flow_euler_velocity_step, run_velocity_denoise};
pub use noise::{flow_sigmas, initial_target_latents};
pub use orchestrator::{run_photo_series, PhotoRunner};
pub use paths::{default_media_photo_root, Qwen21ModelPaths};
pub use pipeline::{Qwen21EngineConfig, Qwen21PhotoEngine, Qwen21PhotoPipeline};
pub use pixels::{
    calculate_condition_dims, load_condition_rgb, pack_vae_latents_to_2d,
    prepare_condition_rgb_list, rgb_to_vae_rgba_tensor, unpack_target_2d_to_5d, vae_decoded_to_rgb,
};
pub use plugin::{model_paths_from_files, Qwen21FamilyPlugin, Qwen21Instance};
pub use recipe::{
    sha256_file_hex, EngineIdentity, ImageRecipe, LoraIdentity, ModelIdentity,
    RECIPE_SCHEMA_VERSION,
};
pub use request::{
    GeneratedImageMeta, PhotoFrameSpec, PhotoPlan, PhotoPlanMode, PhotoRequest, RenderedImage,
    SeriesOutcome, SeriesStatus,
};

#[cfg(test)]
pub(crate) use lifecycle::{
    render_frame_lifecycle, EncodedText, FrameBackend, FrameRunCtx, RefLatents,
};

#[cfg(test)]
mod smokekit;
#[cfg(test)]
mod test_accelerator;
#[cfg(test)]
mod test_anchor;
#[cfg(test)]
mod test_batch;
#[cfg(test)]
mod test_cancel;
#[cfg(test)]
mod test_catalog;
#[cfg(test)]
mod test_catalog_real;
#[cfg(test)]
mod test_denoise;
#[cfg(test)]
mod test_handoff;
#[cfg(test)]
mod test_lifecycle;
#[cfg(test)]
mod test_noise;
#[cfg(test)]
mod test_paths;
#[cfg(test)]
mod test_pixels;
#[cfg(test)]
mod test_plugin;
#[cfg(test)]
mod test_series;
#[cfg(test)]
mod test_smokes;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod test_variants;
#[cfg(test)]
mod testkit;
