//! Tests for explicit and root-derived Qwen-Image-2.1 weight paths.

use std::path::{Path, PathBuf};

use super::paths::{default_media_photo_root, Qwen21ModelPaths};
use crate::error::Result;

#[test]
fn photo_paths_from_media_root_and_default_root_are_canonical() -> Result<()> {
    let root = PathBuf::from("/custom/media-root");
    let p = Qwen21ModelPaths::from_media_root(&root);
    assert_eq!(
        p.dit_gguf,
        root.join("diffusion_models/qwen-image-2.1-step90000-Q5_K_M.gguf")
    );
    assert_eq!(
        p.te_safetensors,
        root.join("text_encoders/qwen3vl_8b_int8_convrot.safetensors")
    );
    assert_eq!(
        p.vae_safetensors,
        root.join("vae/qwen_image_2.1_vae_bf16.safetensors")
    );
    assert_eq!(p.loras_dir_hint, Some(root.join("loras")));
    assert!(p
        .tokenizer_json
        .to_string_lossy()
        .contains("tokenizer.json"));

    let dr = default_media_photo_root();
    assert!(
        dr.ends_with(Path::new("models/media/photo")),
        "default root {dr:?}"
    );
    Ok(())
}

#[test]
fn photo_paths_from_explicit_accepts_non_canonical_custom_paths() -> Result<()> {
    let dit = PathBuf::from("/models/custom/alt-checkpoint-Q4_K_M.gguf");
    let te = PathBuf::from("/models/custom/encoder-8b.safetensors");
    let vae = PathBuf::from("/models/custom/latent-vae.safetensors");
    let tok = PathBuf::from("/models/custom/vocab/tokenizer.json");
    let p = Qwen21ModelPaths::from_explicit(dit.clone(), te.clone(), vae.clone(), tok.clone());
    assert_eq!(p.dit_gguf, dit);
    assert_eq!(p.te_safetensors, te);
    assert_eq!(p.vae_safetensors, vae);
    assert_eq!(p.tokenizer_json, tok);
    assert_eq!(p.loras_dir_hint, None);
    assert_ne!(
        p,
        Qwen21ModelPaths::from_media_root(Path::new("/elsewhere"))
    );
    Ok(())
}
