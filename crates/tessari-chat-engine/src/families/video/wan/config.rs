//! Wan 2.1 14B DiT static configuration (14B production and small synthetic test sizes).

use crate::error::{Error, Result};

/// Static architecture parameters of the Wan T2V diffusion transformer.
#[derive(Clone, Debug, PartialEq)]
pub struct WanDitConfig {
    /// Value of `dim` (hidden dimension) for this type.
    pub dim: usize,
    /// Value of `ffn_dim` (ffn hidden dimension) for this type.
    pub ffn_dim: usize,
    /// Value of `num_heads` (num heads) for this type.
    pub num_heads: usize,
    /// Value of `num_layers` (num layers) for this type.
    pub num_layers: usize,
    /// Value of `in_dim` (in hidden dimension) for this type.
    pub in_dim: usize,
    /// Value of `out_dim` (out hidden dimension) for this type.
    pub out_dim: usize,
    /// Value of `text_dim` (text hidden dimension) for this type.
    pub text_dim: usize,
    /// Value of `freq_dim` (frequency hidden dimension) for this type.
    pub freq_dim: usize,
    /// Value of `patch_size` (patch size) for this type.
    pub patch_size: [usize; 3],
    /// Value of `eps` (numerical epsilon) for this type.
    pub eps: f64,
    /// Value of `cross_attn_norm` (cross attn norm) for this type.
    pub cross_attn_norm: bool,
    /// Value of `qk_norm` (qk norm) for this type.
    pub qk_norm: bool,
    /// Value of `theta` (theta) for this type.
    pub theta: f64,
}

impl WanDitConfig {
    /// Production Wan 2.1 14B T2V DiT parameters (40 blocks, hidden 5120, head dim 128).
    pub fn wan_2_1_14b() -> Self {
        Self {
            dim: 5120,
            ffn_dim: 13824,
            num_heads: 40,
            num_layers: 40,
            in_dim: 16,
            out_dim: 16,
            text_dim: 4096,
            freq_dim: 256,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            cross_attn_norm: true,
            qk_norm: true,
            theta: 10_000.0,
        }
    }

    /// Small two-block synthetic configuration for fast CPU tests.
    pub fn tiny() -> Self {
        Self {
            dim: 32,
            ffn_dim: 48,
            num_heads: 2,
            num_layers: 2,
            in_dim: 4,
            out_dim: 4,
            text_dim: 16,
            freq_dim: 16,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            cross_attn_norm: true,
            qk_norm: true,
            theta: 10_000.0,
        }
    }

    /// Per-head channel dimension `dim / num_heads`.
    pub fn head_dim(&self) -> Result<usize> {
        if self.num_heads == 0 || self.dim == 0 || !self.dim.is_multiple_of(self.num_heads) {
            return Err(Error::validation(
                "wan DiT dim must be positive and divisible by num_heads",
            ));
        }
        Ok(self.dim / self.num_heads)
    }

    /// 3D axial RoPE dimension split `(t_dim, h_dim, w_dim)` (`[44, 42, 42]` for head_dim 128).
    pub fn axes_dim(&self) -> Result<[usize; 3]> {
        let d = self.head_dim()?;
        if !d.is_multiple_of(2) {
            return Err(Error::validation("head_dim must be even for RoPE"));
        }
        let sixth = d / 6;
        let ax = [d - 4 * sixth, 2 * sixth, 2 * sixth];
        if ax.iter().sum::<usize>() != d {
            return Err(Error::validation("axis dims must sum to head_dim"));
        }
        Ok(ax)
    }
}
