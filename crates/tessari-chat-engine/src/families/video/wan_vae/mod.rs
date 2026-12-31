//! Wan 2.1 causal 3D VAE encoder/decoder (`feature = "video"`).

mod assembly;
mod attention;
mod blocks;
mod chunk;
mod config;
mod decoder;
mod encoder;
mod im2col_band;
mod model;
mod plan;
mod resample;
mod topology;
mod weights;

#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod inventory;
#[cfg(test)]
mod math_tests;
#[cfg(test)]
mod support;
#[cfg(test)]
mod tests;

pub use self::chunk::{decode_chunk_slices, encode_chunk_slices, MAX_CHUNK_LATENT_FRAMES};
pub use self::config::{
    latent_frames_for, latent_spatial_dim, pixel_frames_for_latent, validate_frames_4k_plus_1,
    WanVaeConfig, LATENTS_MEAN, LATENTS_STD,
};
pub use self::model::WanVae;
