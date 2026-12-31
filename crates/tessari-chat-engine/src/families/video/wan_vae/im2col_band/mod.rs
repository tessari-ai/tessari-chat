//! Im2col budget planning and budgeted 2D / causal 3D convolutions.

mod math;
mod plan;

#[cfg(test)]
mod tests;

pub(crate) use self::math::{conv2d_im2col_bounded, conv3d_budgeted};

pub(crate) const VAE_IM2COL_BUDGET_BYTES: usize = 512 * 1024 * 1024;
