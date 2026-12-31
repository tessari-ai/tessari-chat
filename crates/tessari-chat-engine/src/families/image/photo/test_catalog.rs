//! Unit tests for multi-model header discovery and real GGUF header cross-check.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::quantized::GgmlDType;
use serde::Serialize;

use super::catalog::{discover_photo_models, PhotoModelCatalog};
use super::test_support::{
    qwen_dit_tensors, wan_dit_tensors, write_test_gguf, write_test_safetensors, TempDir,
};
use crate::error::{Error, Result};
use crate::weights::gguf::GgufSource;

fn map_je(e: serde_json::Error) -> Error {
    Error::validation(format!("serde_json error: {e}"))
}

#[test]
fn catalog_discovers_qwen_checkpoints_roles_and_rejects_wan() -> Result<()> {
    let tmp = TempDir::new()?;
    write_test_gguf(
        &tmp.path.join("qwen-image-2.1-step90000-Q5_K_M.gguf"),
        &qwen_dit_tensors(GgmlDType::Q5K),
    )?;
    write_test_gguf(
        &tmp.path.join("qwen-image-2.1-UC-Q4_K_M.gguf"),
        &qwen_dit_tensors(GgmlDType::Q4K),
    )?;
    write_test_gguf(&tmp.path.join("wan2.1-t2v-Q5_K_M.gguf"), &wan_dit_tensors())?;
    write_test_safetensors(
        &tmp.path.join("qwen3vl_te.safetensors"),
        &[
            ("model.visual.patch_embed.proj.weight", vec![4, 4]),
            ("model.embed_tokens.weight", vec![4, 4]),
        ],
    )?;
    write_test_safetensors(
        &tmp.path.join("qwen_vae.safetensors"),
        &[
            ("conv1.weight", vec![4, 4]),
            ("encoder.conv1.weight", vec![4, 4]),
            ("decoder.conv1.weight", vec![4, 4]),
            ("decoder.head.2.weight", vec![4, 4]),
        ],
    )?;
    write_test_safetensors(
        &tmp.path.join("turbo_lora.safetensors"),
        &[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                vec![4, 4],
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                vec![4, 4],
            ),
        ],
    )?;
    fs::write(
        tmp.path.join("broken.safetensors"),
        b"not a safetensors file",
    )?;
    fs::write(tmp.path.join("notes.txt"), b"ignore me")?;

    let dirs = vec![tmp.path.clone()];
    let cat: PhotoModelCatalog = discover_photo_models(&dirs)?;
    assert_eq!(
        cat.dit_models.len(),
        2,
        "expected exactly 2 Qwen DiT checkpoints (Wan must be excluded), got full catalog: {cat:#?}"
    );
    let names: Vec<String> = cat
        .dit_models
        .iter()
        .filter_map(|m| {
            m.path
                .file_name()
                .and_then(|s| s.to_str())
                .map(str::to_string)
        })
        .collect();
    assert!(names
        .iter()
        .any(|n| n == "qwen-image-2.1-step90000-Q5_K_M.gguf"));
    assert!(names.iter().any(|n| n == "qwen-image-2.1-UC-Q4_K_M.gguf"));
    assert!(cat
        .dit_models
        .iter()
        .all(|m| m.family_id == "qwen-image-2.1"));
    assert!(cat.dit_models.iter().any(|m| m.quant_label == "Q5_K"));
    assert!(cat.dit_models.iter().any(|m| m.quant_label == "Q4_K"));
    assert!(cat.dit_models.iter().all(|m| m.compatible_slots_ready));
    assert_eq!(cat.text_encoders.len(), 1, "expected 1 Qwen3-VL TE");
    assert_eq!(cat.vaes.len(), 1, "expected 1 Qwen VAE");
    assert_eq!(cat.loras.len(), 1, "expected 1 LoRA candidate");
    assert_eq!(cat.loras[0].tensor_count, 1, "one A/B module pair");
    assert_eq!(
        cat.failures.len(),
        1,
        "only corrupt .safetensors belongs in failures (Wan DiT and notes.txt excluded): {:?}",
        cat.failures
    );
    assert!(
        cat.failures[0].message.contains("broken.safetensors"),
        "failure message must name the corrupt file path: {}",
        cat.failures[0].message
    );

    let cat_second = discover_photo_models(&dirs)?;
    assert_eq!(
        cat, cat_second,
        "catalog output must be deterministic across scans"
    );
    Ok(())
}

#[test]
fn catalog_missing_input_dir_returns_weights_not_found() -> Result<()> {
    let missing = PathBuf::from(format!(
        "/nonexistent/tessari-w004-dir-{}",
        uuid::Uuid::new_v4()
    ));
    let res = discover_photo_models(&[missing]);
    assert!(
        matches!(res, Err(Error::WeightsNotFound { .. })),
        "missing directory must fail with Error::WeightsNotFound, got {res:?}"
    );
    Ok(())
}

#[test]
#[ignore = "real local GGUF headers; run explicitly with --ignored --exact"]
fn real_qwen21_dump_gguf_key_inventory() -> Result<()> {
    let home = std::env::var("HOME").map_err(|_| Error::validation("HOME env not set"))?;
    let dir = Path::new(&home).join(".tessari.ai/tessari-chat/models/media/photo/diffusion_models");
    let q5_path = dir.join("qwen-image-2.1-step90000-Q5_K_M.gguf");
    let q4_path = dir.join("qwen-image-2.1-UC-Q4_K_M.gguf");
    let q5 = GgufSource::open(&q5_path)?;
    let q4 = GgufSource::open(&q4_path)?;

    let q5_shapes: BTreeMap<String, Vec<usize>> = q5
        .directory()
        .tensors
        .iter()
        .map(|(k, info)| (k.clone(), info.shape.clone()))
        .collect();
    let q4_shapes: BTreeMap<String, Vec<usize>> = q4
        .directory()
        .tensors
        .iter()
        .map(|(k, info)| (k.clone(), info.shape.clone()))
        .collect();
    assert_eq!(q5_shapes.len(), 297, "Q5_K_M GGUF tensor count");
    assert_eq!(q4_shapes.len(), 297, "UC-Q4_K_M GGUF tensor count");
    assert_eq!(
        q5_shapes, q4_shapes,
        "both checkpoints must share identical tensor names and shapes"
    );

    let q5_dtypes: BTreeMap<String, String> = q5
        .directory()
        .tensors
        .iter()
        .map(|(k, info)| (k.clone(), format!("{:?}", info.dtype)))
        .collect();
    let q4_dtypes: BTreeMap<String, String> = q4
        .directory()
        .tensors
        .iter()
        .map(|(k, info)| (k.clone(), format!("{:?}", info.dtype)))
        .collect();
    #[derive(Serialize)]
    struct CrossCheck {
        q5_k_m_path: String,
        uc_q4_k_m_path: String,
        tensor_count_q5: usize,
        tensor_count_q4: usize,
        name_and_shape_sets_equal: bool,
        block_indices_distinct: usize,
        q5_dtypes: BTreeMap<String, String>,
        q4_dtypes: BTreeMap<String, String>,
    }
    let block_indices: std::collections::BTreeSet<usize> = q5_shapes
        .keys()
        .filter_map(|k| {
            k.strip_prefix("transformer_blocks.")?
                .split('.')
                .next()?
                .parse()
                .ok()
        })
        .collect();
    assert_eq!(block_indices.len(), 32, "32 distinct block indices");
    let report = CrossCheck {
        q5_k_m_path: q5_path.display().to_string(),
        uc_q4_k_m_path: q4_path.display().to_string(),
        tensor_count_q5: q5_shapes.len(),
        tensor_count_q4: q4_shapes.len(),
        name_and_shape_sets_equal: q5_shapes == q4_shapes,
        block_indices_distinct: block_indices.len(),
        q5_dtypes,
        q4_dtypes,
    };
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .ok_or_else(|| Error::validation("cannot locate repo root from CARGO_MANIFEST_DIR"))?;
    let out_path = repo_root.join(
        ".bgv/projects/tessari-chat/reports/goal-021-evidence/qwen21_rust_key_crosscheck.json",
    );
    fs::write(
        &out_path,
        serde_json::to_vec_pretty(&report).map_err(map_je)?,
    )?;
    assert!(fs::metadata(&out_path)?.len() > 10_000);
    Ok(())
}
