//! Tests for cross-modality `ImageRecipe` identity, `parameters` text and streaming SHA-256.

use std::io::Write;

use serde_json::Value;

use super::{
    now_unix_ms, sha256_file_hex, EngineIdentity, ImageRecipe, LoraIdentity, ModelIdentity,
    RECIPE_SCHEMA_VERSION,
};
use crate::error::{Error, Result};

pub(crate) fn sample_recipe(prompt: &str, job_id: &str) -> ImageRecipe {
    ImageRecipe {
        schema_version: RECIPE_SCHEMA_VERSION,
        id: job_id.to_string(),
        job_id: job_id.to_string(),
        index_in_batch: 1,
        batch_seed: 12345,
        seed: 12346,
        width: 1024,
        height: 1280,
        steps: 8,
        cfg: 1.0,
        negative_prompt: "шум, размытие".to_string(),
        full_prompt: prompt.to_string(),
        style: "Фотореализм".to_string(),
        mode: "series".to_string(),
        series_mode: "Серия сцен".to_string(),
        anchor_mode: "full_frame".to_string(),
        anchor_source_job_id: Some("job-0".to_string()),
        anchor_source_id: Some("job-0".to_string()),
        model: ModelIdentity {
            path_or_id: "/models/qwen-image-2.1.gguf".to_string(),
            sha256: "ab".repeat(32),
            quant_label: "Q5_K".to_string(),
            family: "qwen-image-2.1".to_string(),
        },
        loras: vec![LoraIdentity {
            path: "turbo-8step.safetensors".into(),
            strength: 1.0,
            sha256: "cd".repeat(32),
        }],
        acceleration_mode: "profile".to_string(),
        accelerator_profile_id: Some("chatrlabs-turbo-8step".to_string()),
        engine: EngineIdentity::new("metal"),
        created_at_ms: 1_800_000_000_000,
        duration_ms: 4321,
        offload_policy: "sequential".to_string(),
        acceleration_steps_source: "profile".to_string(),
    }
}

#[test]
fn recipe_engine_identity_a1111_text_and_backwards_compatible_defaults() -> Result<()> {
    let eng = EngineIdentity::new("metal");
    assert_eq!(eng.crate_name, "tessari-chat-engine");
    assert_eq!(eng.version, env!("CARGO_PKG_VERSION"));
    assert_eq!(eng.device_backend, "metal");
    assert!(eng.synthetic_media);

    let r = sample_recipe("Красный автомобиль у моря, закат", "job-42");
    assert_eq!(r.schema_version, 1);
    let a = r.a1111_parameters();
    assert!(a.starts_with("Красный автомобиль у моря, закат\n"), "{a}");
    assert!(a.contains("\nNegative prompt: шум, размытие\n"), "{a}");
    assert!(a.contains("Steps: 8"), "{a}");
    assert!(a.contains("CFG scale: 1"), "{a}");
    assert!(a.contains("Seed: 12346"), "{a}");
    assert!(a.contains("Size: 1024x1280"), "{a}");

    let mut val: Value =
        serde_json::to_value(&r).map_err(|e| Error::validation(format!("json: {e}")))?;
    if let Some(obj) = val.as_object_mut() {
        for k in [
            "id",
            "anchor_source_id",
            "anchor_source_job_id",
            "acceleration_mode",
            "accelerator_profile_id",
        ] {
            obj.remove(k);
        }
    }
    let stripped =
        serde_json::to_string(&val).map_err(|e| Error::validation(format!("json: {e}")))?;
    let parsed: ImageRecipe =
        serde_json::from_str(&stripped).map_err(|e| Error::validation(format!("json: {e}")))?;
    assert_eq!(parsed.full_prompt, r.full_prompt);
    assert_eq!(parsed.batch_seed, 12345);
    assert_eq!(parsed.seed, 12346);
    assert!(parsed.accelerator_profile_id.is_none());
    Ok(())
}

#[test]
fn sha256_file_hex_streaming_and_now_ms_clock() -> Result<()> {
    let tmp_dir = std::env::temp_dir().join(format!("tessari-sha-test-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir)?;
    let small = tmp_dir.join("abc.bin");
    std::fs::write(&small, b"abc")?;
    let h_small = sha256_file_hex(&small)?;
    assert_eq!(
        h_small, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "NIST SHA-256('abc') vector mismatch"
    );

    // Multi-buffer payload (>2 MiB) checked for deterministic identical re-hash.
    let large = tmp_dir.join("large.bin");
    let mut f = std::fs::File::create(&large)?;
    let chunk = vec![0x5Au8; 262_144];
    for _ in 0..9u32 {
        f.write_all(&chunk)?;
    }
    drop(f);
    let h1 = sha256_file_hex(&large)?;
    let h2 = sha256_file_hex(&large)?;
    assert_eq!(h1.len(), 64);
    assert_eq!(h1, h2);
    assert_ne!(h1, h_small);

    assert!(
        now_unix_ms() > 1_700_000_000_000,
        "now_unix_ms must be current epoch ms"
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
    Ok(())
}
