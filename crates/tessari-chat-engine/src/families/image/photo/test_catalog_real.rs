//! Explicit `real_` header-only discovery checks against local canonical weight directories.

use std::path::PathBuf;

use super::discover_photo_models;
use crate::error::{Error, Result};

fn photo_root() -> Result<PathBuf> {
    let home = std::env::var("HOME").map_err(|_| Error::validation("HOME env not set"))?;
    Ok(PathBuf::from(home).join(".tessari.ai/tessari-chat/models/media/photo"))
}

#[test]
#[ignore = "reads real local weight headers; run explicitly with --ignored --exact"]
fn real_qwen21_photo_catalog_canonical_dirs() -> Result<()> {
    let root = photo_root()?;
    let dirs = vec![
        root.join("diffusion_models"),
        root.join("loras"),
        root.join("text_encoders"),
        root.join("vae"),
    ];
    let cat = discover_photo_models(&dirs)?;
    assert!(
        cat.failures.is_empty(),
        "real weight headers must parse cleanly: {:?}",
        cat.failures
    );

    let dit_names: Vec<String> = cat
        .dit_models
        .iter()
        .filter_map(|m| m.path.file_name()?.to_str().map(str::to_string))
        .collect();
    assert!(
        dit_names
            .iter()
            .any(|n| n == "qwen-image-2.1-step90000-Q5_K_M.gguf"),
        "Q5_K_M checkpoint must be discovered, got {dit_names:?}"
    );
    assert!(
        dit_names
            .iter()
            .any(|n| n == "qwen-image-2.1-UC-Q4_K_M.gguf"),
        "UC-Q4_K_M checkpoint must be discovered, got {dit_names:?}"
    );
    assert!(cat
        .dit_models
        .iter()
        .all(|m| m.family_id == "qwen-image-2.1"));
    assert!(cat.dit_models.iter().all(|m| m.size_bytes > 1_000_000_000));

    assert_eq!(
        cat.text_encoders.len(),
        1,
        "expected 1 real Qwen3-VL TE header"
    );
    assert_eq!(cat.text_encoders[0].quant_label, "int8_convrot");
    assert_eq!(cat.vaes.len(), 1, "expected 1 real Qwen VAE header");
    let turbo_lora = cat
        .loras
        .iter()
        .find(|l| {
            l.path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains("chatrlabs-omni-turbo-8step"))
        })
        .ok_or_else(|| Error::conflict("chatrlabs turbo LoRA not found in real catalog"))?;
    assert_eq!(
        turbo_lora.tensor_count, 224,
        "224 LoRA A/B pairs in turbo file"
    );

    // Control arms: changing the input directory subset must change which roles are non-empty.
    let only_dit = discover_photo_models(&[root.join("diffusion_models")])?;
    assert!(
        only_dit.loras.is_empty(),
        "loras dir was not queried -> 0 loras"
    );
    assert_eq!(only_dit.dit_models.len(), cat.dit_models.len());
    let only_vae = discover_photo_models(&[root.join("vae")])?;
    assert!(only_vae.dit_models.is_empty() && only_vae.text_encoders.is_empty());
    assert_eq!(only_vae.vaes.len(), 1);
    Ok(())
}
