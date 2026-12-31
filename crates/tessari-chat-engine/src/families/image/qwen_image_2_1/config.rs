//! Typed Qwen-Image-2.1 DiT architecture configuration and strict key plan.

use std::collections::BTreeSet;

use crate::error::{Error, Result};
use crate::weights::GgufDirectory;

/// Architecture hyperparameters of the single-stream Qwen-Image-2.1 DiT.
#[derive(Clone, Debug, PartialEq)]
pub struct DiTConfig {
    /// Spatial patch size in latent pixels (`1` — Qwen-Image 2.1 consumes unpatched latents).
    pub patch_size: usize,
    /// Input latent channels per token (`64`).
    pub in_channels: usize,
    /// Output velocity channels per token (`64`).
    pub out_channels: usize,
    /// Model hidden dimension (`heads * head_dim`).
    pub dim: usize,
    /// Number of attention heads.
    pub heads: usize,
    /// Per-head channel dimension (`128` real, `8` tiny test config).
    pub head_dim: usize,
    /// Number of transformer blocks.
    pub num_layers: usize,
    /// Input text/context embedding dimension (`4096`).
    pub context_in_dim: usize,
    /// SwiGLU intermediate size multiplier (`3`).
    pub mlp_ratio: usize,
    /// Three-axis RoPE dimension split summing to `head_dim` (`[16, 56, 56]` real, `[2, 4, 2]` tiny).
    pub axes_dims_rope: [usize; 3],
    /// Norm epsilon (`1e-6`).
    pub eps: f64,
    /// RoPE base theta (`10000`).
    pub rope_theta: f64,
    /// Whether text and condition-image prefix tokens modulate from `t = 0` (`true`).
    pub causal_condition: bool,
}

impl DiTConfig {
    /// Qwen-Image-2.1 DiT architecture defaults matching checkpoint tensor shapes.
    pub fn qwen21_default() -> Self {
        Self {
            patch_size: 1,
            in_channels: 64,
            out_channels: 64,
            dim: 4096,
            heads: 32,
            head_dim: 128,
            num_layers: 32,
            context_in_dim: 4096,
            mlp_ratio: 3,
            axes_dims_rope: [16, 56, 56],
            eps: 1e-6,
            rope_theta: 10_000.0,
            causal_condition: true,
        }
    }

    /// Derive and validate configuration from a GGUF directory's tensor shapes and block indices.
    pub fn from_gguf_directory(dir: &GgufDirectory) -> Result<Self> {
        let bad = |msg: &str| Error::WeightsInvalid {
            detail: msg.to_string(),
        };
        let shape2 = |name: &str| -> Result<Vec<usize>> {
            let info = dir.tensors.get(name).ok_or_else(|| Error::WeightsInvalid {
                detail: format!("DiT GGUF missing required tensor '{name}'"),
            })?;
            if info.shape.len() != 2 {
                return Err(bad("expected rank-2 linear weight tensor shape"));
            }
            Ok(info.shape.clone())
        };

        let s_img = shape2("img_in.weight")?;
        let dim = s_img[0];
        let in_channels = s_img[1];
        let s_out = shape2("proj_out.weight")?;
        if s_out[1] != dim {
            return Err(bad("proj_out input dim mismatches img_in output dim"));
        }
        let out_channels = s_out[0];
        let s_txt = shape2("txt_in.in_layer.weight")?;
        if s_txt[0] != dim {
            return Err(bad("txt_in.in_layer output dim mismatches model dim"));
        }
        let context_in_dim = s_txt[1];

        let s_nq = dir
            .tensors
            .get("transformer_blocks.0.attn.norm_q.weight")
            .map(|i| i.shape.clone())
            .ok_or_else(|| Error::WeightsInvalid {
                detail: "DiT GGUF missing transformer_blocks.0.attn.norm_q.weight".to_string(),
            })?;
        if s_nq.len() != 1 || s_nq[0] == 0 || !dim.is_multiple_of(s_nq[0]) {
            return Err(bad(
                "norm_q head_dim must be 1D positive and divide model dim",
            ));
        }
        let head_dim = s_nq[0];
        let heads = dim / head_dim;

        let s_gate = shape2("transformer_blocks.0.img_mlp.gate_layer.weight")?;
        if s_gate[1] != dim || !s_gate[0].is_multiple_of(dim) {
            return Err(bad("img_mlp.gate_layer shape incompatible with model dim"));
        }
        let mlp_ratio = s_gate[0] / dim;

        let prefix = "transformer_blocks.";
        let mut max_idx: Option<usize> = None;
        for name in dir.tensors.keys() {
            if let Some(rest) = name.strip_prefix(prefix) {
                let seg = rest.split('.').next().unwrap_or("");
                let idx: usize = seg
                    .parse()
                    .map_err(|_| bad("non-numeric transformer_blocks index in key"))?;
                max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
            }
        }
        let max_idx = max_idx.ok_or_else(|| bad("DiT GGUF has no transformer_blocks tensors"))?;
        let num_layers = max_idx
            .checked_add(1)
            .ok_or_else(|| bad("num_layers overflow"))?;
        for i in 0..num_layers {
            for suffix in ["attn.to_q.weight", "img_mlp.out.weight"] {
                let k = format!("transformer_blocks.{i}.{suffix}");
                if !dir.tensors.contains_key(&k) {
                    return Err(Error::WeightsInvalid {
                        detail: format!("DiT GGUF missing required block tensor '{k}'"),
                    });
                }
            }
        }

        let cfg = Self {
            patch_size: 1,
            in_channels,
            out_channels,
            dim,
            heads,
            head_dim,
            num_layers,
            context_in_dim,
            mlp_ratio,
            axes_dims_rope: Self::qwen21_default().axes_dims_rope,
            eps: 1e-6,
            rope_theta: 10_000.0,
            causal_condition: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate internal dimensional invariants (`dim == heads*head_dim`, axes sum, patch size 1).
    pub fn validate(&self) -> Result<()> {
        let bad = |msg: &str| Error::validation(msg.to_string());
        if self.patch_size != 1 {
            return Err(bad("Qwen-Image-2.1 DiT requires patch_size == 1"));
        }
        if self.heads == 0 || self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(bad("heads and even head_dim must be positive"));
        }
        let inner = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| bad("heads * head_dim overflow"))?;
        if inner != self.dim {
            return Err(bad("heads * head_dim must equal dim"));
        }
        let mut axis_sum = 0usize;
        for &a in &self.axes_dims_rope {
            if a == 0 || !a.is_multiple_of(2) {
                return Err(bad("axes_dims_rope entries must be positive and even"));
            }
            axis_sum = axis_sum
                .checked_add(a)
                .ok_or_else(|| bad("axes_dims_rope sum overflow"))?;
        }
        if axis_sum != self.head_dim {
            return Err(bad("sum(axes_dims_rope) must equal head_dim"));
        }
        if self.in_channels == 0
            || self.out_channels == 0
            || self.context_in_dim == 0
            || self.num_layers == 0
            || self.mlp_ratio == 0
        {
            return Err(bad(
                "channel, context, layer and mlp dimensions must be positive",
            ));
        }
        if !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 1.0
        {
            return Err(bad("eps and rope_theta out of valid range"));
        }
        Ok(())
    }

    /// Exact expected GGUF/weight tensor key set (`9 + 9 * num_layers`, zero biases).
    pub fn expected_weight_keys(&self) -> BTreeSet<String> {
        let mut keys = [
            "img_in.weight",
            "modulation.1.weight",
            "norm_out.linear.weight",
            "proj_out.weight",
            "time_text_embed.timestep_embedder.linear_1.weight",
            "time_text_embed.timestep_embedder.linear_2.weight",
            "txt_in.in_layer.weight",
            "txt_in.out_layer.weight",
            "txt_in.text_norm.weight",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<BTreeSet<String>>();
        for i in 0..self.num_layers {
            let b = format!("transformer_blocks.{i}");
            for suffix in [
                "attn.to_q.weight",
                "attn.to_k.weight",
                "attn.to_v.weight",
                "attn.to_out.0.weight",
                "attn.norm_q.weight",
                "attn.norm_k.weight",
                "img_mlp.gate_layer.weight",
                "img_mlp.proj.weight",
                "img_mlp.out.weight",
            ] {
                keys.insert(format!("{b}.{suffix}"));
            }
        }
        keys
    }
}

impl Default for DiTConfig {
    fn default() -> Self {
        Self::qwen21_default()
    }
}
