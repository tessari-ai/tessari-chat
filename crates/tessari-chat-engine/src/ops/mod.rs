//! Shared tensor math primitives: linear layers, conv3d, area resize and RoPE.

pub mod attention;
pub mod conv3d;
pub mod linear;
pub mod resize;
pub mod rope;

pub use attention::chunked_sdpa;
pub use conv3d::{conv3d, Conv3dParams};
pub use linear::{LinearKind, LinearLayer, LinearWeightSource};
pub use resize::area_resize;
pub use rope::{apply_rope, sinusoidal_embedding, RopeLayout};

#[cfg(test)]
mod test_conv3d;
#[cfg(test)]
mod test_linear;
#[cfg(test)]
mod test_resize;
#[cfg(test)]
mod test_rope;
