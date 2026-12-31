//! Synthetic 412-key safetensors streaming and exact byte-range gather tests.

use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};

use super::config::Umt5Config;
use super::encoder::Umt5Encoder;
use super::weights::{
    classify_umt5_key, dequantize_fp8_scaled_vec, gather_shared_embedding_rows, linear_2d,
    umt5_expected_and_source_keys, umt5_synthetic_412_keys, Umt5KeyClass,
};
use crate::error::Result;
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::test_support::write_safetensors_raw;
use crate::weights::tracker::StrictLoadTracker;

pub(super) struct TempDir(pub(super) PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect()
}

fn tiny_full_cfg() -> Umt5Config {
    let mut c = Umt5Config::tiny();
    c.vocab_size = 64;
    c.d_model = 16;
    c.d_kv = 4;
    c.num_heads = 4;
    c.d_ff = 32;
    c.num_layers = 24;
    c.min_length_pad = 8;
    c
}

fn f32_scalar_bytes(v: f32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

pub(super) fn write_tiny_umt5_safetensors(dir: &Path, spiece_payload: Vec<u8>) -> Result<PathBuf> {
    let cfg = tiny_full_cfg();
    let keys = umt5_synthetic_412_keys();
    let mut entries: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::with_capacity(keys.len());
    for k in keys {
        let cls = classify_umt5_key(&k);
        match cls {
            Some(Umt5KeyClass::Fp8LinearWeight) => {
                let shape = if k.ends_with("wi_0.weight") || k.ends_with("wi_1.weight") {
                    vec![cfg.d_ff, cfg.d_model]
                } else if k.ends_with("wo.weight") {
                    vec![cfg.d_model, cfg.d_ff]
                } else {
                    vec![cfg.inner_dim()?, cfg.d_model]
                };
                let n: usize = shape.iter().product();
                let bytes: Vec<u8> = (0..n)
                    .map(|i| (0x30u32.wrapping_add((i * 7 % 16) as u32)) as u8)
                    .collect();
                entries.push((k, "F8_E4M3", shape, bytes));
            }
            Some(Umt5KeyClass::Fp8ScaleWeight) => {
                entries.push((k, "F32", Vec::new(), f32_scalar_bytes(0.05)));
            }
            Some(Umt5KeyClass::RelativeBias) => {
                let shape = vec![32usize, cfg.num_heads];
                entries.push((
                    k,
                    "F16",
                    shape,
                    f16_bytes(&vec![0.02f32; 32 * cfg.num_heads]),
                ));
            }
            Some(Umt5KeyClass::LayerNormWeight) => {
                entries.push((
                    k,
                    "F16",
                    vec![cfg.d_model],
                    f16_bytes(&vec![1.0f32; cfg.d_model]),
                ));
            }
            Some(Umt5KeyClass::SharedEmbedding) => {
                let shape = vec![cfg.vocab_size, cfg.d_model];
                let vals: Vec<f32> = (0..cfg.vocab_size)
                    .flat_map(|r| vec![(r % 7) as f32 * 0.25; cfg.d_model])
                    .collect();
                entries.push((k, "F16", shape, f16_bytes(&vals)));
            }
            Some(Umt5KeyClass::TokenizerSpieceBlob) => {
                entries.push((k, "U8", vec![spiece_payload.len()], spiece_payload.clone()));
            }
            Some(Umt5KeyClass::ScaledFp8Marker) => {
                entries.push((k, "F8_E4M3", vec![0], Vec::new()));
            }
            None => panic!("unclassified key {k} in synthetic builder"),
        }
    }
    let path = dir.join("tiny_umt5_412.safetensors");
    write_safetensors_raw(&path, &entries, None, None);
    Ok(path)
}

#[test]
fn wan_umt5_streaming_tiny_412_file_encoder_and_strict_tracker() -> Result<()> {
    let tmp_dir = std::env::temp_dir().join(format!("tessari-umt5-tiny-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&tmp_dir)?;
    let tmp = TempDir(tmp_dir);
    let st_path = write_tiny_umt5_safetensors(&tmp.0, b"synthetic spiece stub".to_vec())?;
    let source = SafetensorsSource::open(&st_path)?;
    assert_eq!(source.keys().len(), 412);
    let (expected, src_set) = umt5_expected_and_source_keys(&source.keys());
    let cfg = tiny_full_cfg();
    let enc_cfg = Umt5Encoder::new(cfg.clone(), Device::Cpu)?;
    let enc = super::tokenizer::EncodedPrompt {
        token_ids: vec![3, 5, 7, 1, 0, 0, 0, 0],
        attention_mask: vec![1, 1, 1, 1, 0, 0, 0, 0],
        weights: vec![1.0; 8],
        raw_token_count: 4,
        has_non_unit_weights: false,
    };

    let mut tracker = StrictLoadTracker::new(expected.clone(), src_set.clone());
    tracker.record_loaded("spiece_model")?;
    let z = enc_cfg.encode_prompt(&source, &enc, &mut tracker)?;
    assert_eq!(z.dims(), &[1, 8, cfg.d_model]);
    assert_eq!(
        tracker.loaded_count(),
        411,
        "410 encoder params + 1 spiece_model must be loaded"
    );
    tracker.finish(&["scaled_fp8"])?;
    let zv = z.flatten_all()?.to_vec1::<f32>()?;
    assert!(zv.iter().all(|v| v.is_finite()));
    let last_rows = &zv[4 * cfg.d_model..];
    assert!(
        last_rows.iter().all(|&v| v == 0.0),
        "zero_out_masked positions must be zero"
    );

    // Negative arm: omitting spiece_model from tracking must fail finish (not silently allowlisted)
    let mut missing_sp = StrictLoadTracker::new(expected, src_set);
    let _ = enc_cfg.encode_prompt(&source, &enc, &mut missing_sp)?;
    assert_eq!(missing_sp.loaded_count(), 410);
    assert!(
        missing_sp.finish(&["scaled_fp8"]).is_err(),
        "encoder alone must not mark spiece_model loaded"
    );

    // Weighted lerp branch runs cleanly with fresh tracker
    let mut weighted = enc.clone();
    weighted.weights[0] = 1.3;
    weighted.weights[1] = 0.8;
    weighted.has_non_unit_weights = true;
    let mut t2 = StrictLoadTracker::new(
        umt5_expected_and_source_keys(&source.keys()).0,
        source.keys().into_iter().collect(),
    );
    t2.record_loaded("spiece_model")?;
    let zw = enc_cfg.encode_prompt(&source, &weighted, &mut t2)?;
    t2.finish(&["scaled_fp8"])?;
    assert!(zw
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|v| v.is_finite()));
    drop(tmp);
    Ok(())
}

#[test]
fn umt5_row_gather_exact_offsets_and_linear_2d_literal() -> Result<()> {
    let tmp_dir = std::env::temp_dir().join(format!("tessari-umt5-gath-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&tmp_dir)?;
    let tmp = TempDir(tmp_dir);
    let rows: Vec<f32> = (0..4)
        .flat_map(|r| vec![(r as f32 + 1.0) * 10.0; 8])
        .collect();
    let entries = vec![(
        "shared.weight".to_string(),
        "F16",
        vec![4usize, 8usize],
        f16_bytes(&rows),
    )];
    let p = tmp.0.join("emb.safetensors");
    write_safetensors_raw(&p, &entries, None, None);
    let src = SafetensorsSource::open(&p)?;
    let t = gather_shared_embedding_rows(&src, &[3, 1], 8, &Device::Cpu)?;
    assert_eq!(t.dims(), &[1, 2, 8]);
    let flat = t.flatten_all()?.to_vec1::<f32>()?;
    assert!(flat[..8].iter().all(|&v| (v - 40.0).abs() < 1e-6));
    assert!(flat[8..].iter().all(|&v| (v - 20.0).abs() < 1e-6));
    assert!(
        gather_shared_embedding_rows(&src, &[99], 8, &Device::Cpu).is_err(),
        "out-of-range token id refused"
    );

    let x = Tensor::from_vec(vec![1.0f32, 2.0], (1usize, 2usize), &Device::Cpu)?;
    let w = Tensor::from_vec(vec![3.0f32, 4.0, 5.0, 6.0], (2usize, 2usize), &Device::Cpu)?;
    let y = linear_2d(&x, &w)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(y, vec![11.0, 17.0], "linear_2d x @ w^T literal");
    let _ = dequantize_fp8_scaled_vec(&[0x38], 1.0);
    Ok(())
}
