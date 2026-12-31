//! Header-only discovery of local Qwen-Image-2.1 compatible weights (never reads tensor payloads).

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use candle_core::quantized::GgmlDType;
use safetensors::Dtype;
use serde::{Deserialize, Serialize};

use crate::contract::ItemFailure;
use crate::error::{Error, Result};
use crate::weights::gguf::{GgufDirectory, GgufSource};
use crate::weights::safetensors::SafetensorsSource;

/// Family identifier string used for Qwen-Image 2.1 components in catalog entries.
pub const QWEN21_FAMILY_ID: &str = "qwen-image-2.1";

/// One discovered model component (DiT checkpoint, text encoder or VAE) found by header probe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    /// Local filesystem path of the weight file.
    pub path: PathBuf,
    /// Model family identifier (e.g. `"qwen-image-2.1"`).
    pub family_id: String,
    /// Human-readable label for model pickers.
    pub label: String,
    /// File size in bytes from filesystem metadata.
    pub size_bytes: u64,
    /// Quantization label (e.g. `"Q5_K"`, `"Q4_K"`, `"int8_convrot"` or `"bf16"`).
    pub quant_label: String,
    /// True when the component header has all required signature tensors for this role.
    pub compatible_slots_ready: bool,
}

/// A LoRA adapter safetensors file discovered by header key suffixes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraCandidate {
    /// Local filesystem path of the LoRA file.
    pub path: PathBuf,
    /// Adapter format kind label (e.g. `"lora"`).
    pub lora_type_kind: String,
    /// Number of LoRA module pairs (count of `.lora_A.weight` or `.lora_down.weight` tensors).
    pub tensor_count: u64,
}

/// Read-only catalog of discovered photo model components across requested directories.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhotoModelCatalog {
    /// DiT checkpoints positively identified as Qwen-Image-2.1 (foreign DiT families excluded).
    pub dit_models: Vec<DiscoveredModel>,
    /// Text encoders positively identified as Qwen3-VL vision-language encoders.
    pub text_encoders: Vec<DiscoveredModel>,
    /// VAE checkpoints positively identified as Qwen-Image 64-channel VAE.
    pub vaes: Vec<DiscoveredModel>,
    /// LoRA adapter files found in the scanned directories.
    pub loras: Vec<LoraCandidate>,
    /// Non-fatal per-file errors for unreadable or corrupt weight files.
    pub failures: Vec<ItemFailure>,
}

#[derive(Default)]
struct FileProbe {
    dit: Option<DiscoveredModel>,
    te: Option<DiscoveredModel>,
    vae: Option<DiscoveredModel>,
    lora: Option<LoraCandidate>,
}

fn to_u64(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| Error::validation("catalog count to u64 overflow"))
}

fn to_u32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::validation("catalog failure index to u32 overflow"))
}

fn ggml_quant_label(d: GgmlDType) -> String {
    match d {
        GgmlDType::Q2K => "Q2_K",
        GgmlDType::Q3K => "Q3_K",
        GgmlDType::Q4K => "Q4_K",
        GgmlDType::Q5K => "Q5_K",
        GgmlDType::Q6K => "Q6_K",
        GgmlDType::Q8K => "Q8_K",
        GgmlDType::Q4_0 => "Q4_0",
        GgmlDType::Q4_1 => "Q4_1",
        GgmlDType::Q5_0 => "Q5_0",
        GgmlDType::Q5_1 => "Q5_1",
        GgmlDType::Q8_0 => "Q8_0",
        GgmlDType::Q8_1 => "Q8_1",
        GgmlDType::BF16 => "BF16",
        GgmlDType::F16 => "F16",
        GgmlDType::F32 => "F32",
    }
    .to_string()
}

fn is_qwen_dit_header(dir: &GgufDirectory) -> bool {
    if !dir.tensors.contains_key("img_in.weight")
        || !dir.tensors.contains_key("txt_in.in_layer.weight")
        || !dir.tensors.contains_key("proj_out.weight")
    {
        return false;
    }
    let blocks: BTreeSet<usize> = dir
        .tensors
        .keys()
        .filter_map(|k| {
            k.strip_prefix("transformer_blocks.")?
                .strip_suffix(".attn.to_q.weight")?
                .parse::<usize>()
                .ok()
        })
        .collect();
    blocks.len() == 32 && blocks.first() == Some(&0) && blocks.last() == Some(&31)
}

fn classify_gguf(dir: &GgufDirectory, path: &Path, size_bytes: u64) -> FileProbe {
    if !is_qwen_dit_header(dir) {
        return FileProbe::default();
    }
    let quant = dir
        .tensors
        .get("transformer_blocks.0.attn.to_q.weight")
        .map(|t| ggml_quant_label(t.dtype))
        .unwrap_or_else(|| "unknown".to_string());
    FileProbe {
        dit: Some(DiscoveredModel {
            path: path.to_path_buf(),
            family_id: QWEN21_FAMILY_ID.to_string(),
            label: format!("Qwen-Image 2.1 DiT ({quant})"),
            size_bytes,
            quant_label: quant,
            compatible_slots_ready: true,
        }),
        ..FileProbe::default()
    }
}

fn classify_safetensors(src: &SafetensorsSource, path: &Path, size_bytes: u64) -> FileProbe {
    if src.contains("model.visual.patch_embed.proj.weight")
        && src.contains("model.embed_tokens.weight")
    {
        let quant = match src.dtype("model.embed_tokens.weight") {
            Ok(Dtype::I8) => "int8_convrot",
            _ => "bf16",
        };
        return FileProbe {
            te: Some(DiscoveredModel {
                path: path.to_path_buf(),
                family_id: QWEN21_FAMILY_ID.to_string(),
                label: "Qwen3-VL 8B Text + Vision Encoder".to_string(),
                size_bytes,
                quant_label: quant.to_string(),
                compatible_slots_ready: true,
            }),
            ..FileProbe::default()
        };
    }
    if src.contains("conv1.weight")
        && src.contains("encoder.conv1.weight")
        && src.contains("decoder.conv1.weight")
        && src.contains("decoder.head.2.weight")
    {
        let quant = src
            .dtype("decoder.conv1.weight")
            .ok()
            .map(|d| format!("{d:?}").to_ascii_lowercase())
            .unwrap_or_else(|| "bf16".to_string());
        return FileProbe {
            vae: Some(DiscoveredModel {
                path: path.to_path_buf(),
                family_id: QWEN21_FAMILY_ID.to_string(),
                label: "Qwen-Image 2.1 VAE (64-channel latent)".to_string(),
                size_bytes,
                quant_label: quant,
                compatible_slots_ready: true,
            }),
            ..FileProbe::default()
        };
    }
    let a_count = src
        .keys()
        .iter()
        .filter(|k| k.ends_with(".lora_A.weight") || k.ends_with(".lora_down.weight"))
        .count();
    if a_count > 0 {
        return FileProbe {
            lora: Some(LoraCandidate {
                path: path.to_path_buf(),
                lora_type_kind: "lora".to_string(),
                tensor_count: to_u64(a_count).unwrap_or(0),
            }),
            ..FileProbe::default()
        };
    }
    FileProbe::default()
}

fn probe_single_file(path: &Path) -> Result<FileProbe> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if ext != "gguf" && ext != "safetensors" {
        return Ok(FileProbe::default());
    }
    if !path.is_file() {
        return Ok(FileProbe::default());
    }
    let size_bytes = fs::metadata(path)?.len();
    if ext == "gguf" {
        let src = GgufSource::open(path)?;
        Ok(classify_gguf(src.directory(), path, size_bytes))
    } else {
        let src = SafetensorsSource::open(path)?;
        Ok(classify_safetensors(&src, path, size_bytes))
    }
}

/// Scan supplied directories non-recursively using header-only probes.
///
/// Foreign model families (e.g. Wan DiT) are excluded from `dit_models`; corrupt weight files
/// are recorded in `failures` without aborting the rest of the scan. A missing input directory
/// returns `Error::WeightsNotFound`. Output vectors are sorted deterministically by path.
pub fn discover_photo_models(dirs: &[PathBuf]) -> Result<PhotoModelCatalog> {
    let mut paths: BTreeSet<PathBuf> = BTreeSet::new();
    for dir in dirs {
        let entries = fs::read_dir(dir).map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                Error::WeightsNotFound {
                    name: format!("catalog directory {}", dir.display()),
                }
            } else {
                Error::Io(e)
            }
        })?;
        for entry in entries {
            paths.insert(entry?.path());
        }
    }

    let mut out = PhotoModelCatalog::default();
    for path in paths {
        match probe_single_file(&path) {
            Ok(p) => {
                if let Some(m) = p.dit {
                    out.dit_models.push(m);
                }
                if let Some(m) = p.te {
                    out.text_encoders.push(m);
                }
                if let Some(m) = p.vae {
                    out.vaes.push(m);
                }
                if let Some(l) = p.lora {
                    out.loras.push(l);
                }
            }
            Err(e) => {
                let idx = to_u32(out.failures.len())?;
                out.failures.push(ItemFailure {
                    item_index: idx,
                    code: e.code().to_string(),
                    message: format!("{}: {e}", path.display()),
                });
            }
        }
    }
    Ok(out)
}
