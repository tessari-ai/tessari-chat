//! Qwen-Image-2.1 VAE (`AutoencoderKLQwenImage21`): 16x spatial, `z_dim = 64`, single-frame `T = 1` 2D math.

mod blocks;
mod config;
mod latents_const;
mod model;
mod norm;
mod stages;
mod weights;

pub use config::VaeConfig;
pub use latents_const::{LATENTS_MEAN, LATENTS_STD};
pub use model::Qwen21Vae;

#[cfg(test)]
mod ops_tests;

#[cfg(test)]
mod test_conv_band;
#[cfg(test)]
mod tests;
