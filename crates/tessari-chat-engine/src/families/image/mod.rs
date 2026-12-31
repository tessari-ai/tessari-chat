//! Image model families (`feature = "image"`).

/// Photo pipeline, accelerator profiles and multi-model catalog for Qwen-Image-2.1.
pub mod photo;
/// Qwen-Image-2.1 single-stream DiT (3D mRoPE, block-causal attention, prefix KV cache, LoRA).
pub mod qwen_image_2_1;
/// Qwen3-VL text and vision encoder modules for Qwen-Image-2.1.
pub mod qwen_te;
/// Qwen-Image-2.1 16x spatial / 64-channel latent variational autoencoder.
pub mod qwen_vae;
