//! Real UMT5 header/SHA checks and `#[ignore]` real-weight hidden-state golden.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use candle_core::Device;

use super::config::Umt5Config;
use super::encoder::Umt5Encoder;
use super::stream_tests::{write_tiny_umt5_safetensors, TempDir};
use super::tests::{CANON_TOKENIZER_JSON, REAL_UMT5_ST};
use super::tokenizer::{Umt5Tokenizer, SPICE_MODEL_SHA256};
use super::weights::{
    classify_umt5_key, umt5_expected_and_source_keys, umt5_synthetic_412_keys, Umt5KeyClass,
};
use crate::error::{ErrorCategory, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

#[test]
fn wan_umt5_real_header_412_keys_and_spiece_sha_verified() -> Result<()> {
    assert!(
        Path::new(REAL_UMT5_ST).is_file(),
        "local UMT5 safetensors must exist"
    );
    assert!(
        Path::new(CANON_TOKENIZER_JSON).is_file(),
        "canonical tokenizer.json must exist"
    );
    let source = SafetensorsSource::open(REAL_UMT5_ST)?;
    let keys = source.keys();
    assert_eq!(keys.len(), 412, "real UMT5 header must have 412 keys");
    let synth: BTreeSet<String> = umt5_synthetic_412_keys().into_iter().collect();
    let real: BTreeSet<String> = keys.iter().cloned().collect();
    assert_eq!(
        synth, real,
        "synthetic 412 keys must equal real header keys exactly"
    );

    let mut hist = BTreeMap::new();
    for k in &keys {
        *hist.entry(classify_umt5_key(k)).or_insert(0usize) += 1;
    }
    assert_eq!(
        hist.get(&Some(Umt5KeyClass::Fp8LinearWeight)).copied(),
        Some(168)
    );
    assert_eq!(
        hist.get(&Some(Umt5KeyClass::Fp8ScaleWeight)).copied(),
        Some(168)
    );
    assert_eq!(
        hist.get(&Some(Umt5KeyClass::LayerNormWeight)).copied(),
        Some(49)
    );

    let tok = Umt5Tokenizer::from_safetensors_source(&source, CANON_TOKENIZER_JSON)?;
    let (expected, src_set) = umt5_expected_and_source_keys(&keys);
    let mut tracker = StrictLoadTracker::new(expected, src_set);
    tok.mark_spiece_loaded(&source, &mut tracker)?;
    assert_eq!(
        tracker.loaded_count(),
        1,
        "only spiece_model marked by tokenizer loader"
    );
    assert!(tracker.record_loaded("not.a.real.key").is_err());
    assert_ne!(SPICE_MODEL_SHA256.len(), 0);
    Ok(())
}

#[test]
fn umt5_streaming_wrong_spiece_bytes_rejected_by_loader() -> Result<()> {
    let tmp_dir = std::env::temp_dir().join(format!("tessari-umt5-sp-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&tmp_dir)?;
    let tmp = TempDir(tmp_dir);
    let bad_path = write_tiny_umt5_safetensors(&tmp.0, vec![0xAAu8; 64])?;
    let src = SafetensorsSource::open(&bad_path)?;
    match Umt5Tokenizer::from_safetensors_source(&src, CANON_TOKENIZER_JSON) {
        Ok(_) => panic!("wrong spiece bytes must be rejected"),
        Err(err) => assert_eq!(err.category(), ErrorCategory::Validation),
    }
    drop(tmp);
    Ok(())
}

#[test]
#[ignore = "R-016 owner=user tracking=GOAL-021/W007 T-023: heavy full 24-block UMT5 real-weight golden; run: cargo test -p tessari-chat-engine --offline wan_umt5_golden_hidden -- --ignored --exact --nocapture"]
fn wan_umt5_golden_hidden() -> Result<()> {
    let t0 = std::time::Instant::now();
    let source = SafetensorsSource::open(REAL_UMT5_ST)?;
    let tok = Umt5Tokenizer::from_safetensors_source(&source, CANON_TOKENIZER_JSON)?;
    let encoder = Umt5Encoder::new(Umt5Config::umt5_xxl(), Device::new_metal(0)?)?;

    let gdoc: serde_json::Value =
        serde_json::from_str::<serde_json::Value>(include_str!("fixtures/token_ids_golden.json"))
            .map_err(|e| crate::error::Error::validation(format!("fixture json: {e}")))?;
    let g3_text = gdoc["goldens"][2]["text"].as_str().expect("g3 text");
    let expected_text = g3_text;

    let man: serde_json::Value =
        serde_json::from_str::<serde_json::Value>(include_str!("fixtures/umt5_hidden_ref.json"))
            .map_err(|e| crate::error::Error::validation(format!("fixture json: {e}")))?;
    let raw_bin: &[u8] = include_bytes!("fixtures/umt5_hidden_ref.bin");
    let entry = &man["tensors"]["expected_z_slice_32x4096"];
    let off = usize::try_from(entry["byte_offset"].as_u64().expect("byte_offset")).expect("off");
    let len = usize::try_from(entry["byte_length"].as_u64().expect("byte_length")).expect("len");
    let ref_vals: Vec<f32> = raw_bin[off..off + len]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(ref_vals.len(), 32 * 4096);

    let z = encoder.encode_text(&source, &tok, expected_text)?;
    assert_eq!(z.dims(), &[1, 512, 4096]);
    let z_cpu = z.to_device(&Device::Cpu)?;
    let z3 = z_cpu.to_vec3::<f32>()?;
    let mut z_slice = Vec::with_capacity(32 * 4096);
    for row in z3[0].iter().take(32) {
        z_slice.extend_from_slice(row);
    }

    let mut dot = 0.0f64;
    let mut zn2 = 0.0f64;
    let mut rn2 = 0.0f64;
    let mut diff2 = 0.0f64;
    for (&a, &b) in z_slice.iter().zip(ref_vals.iter()) {
        let (af, bf) = (f64::from(a), f64::from(b));
        dot += af * bf;
        zn2 += af * af;
        rn2 += bf * bf;
        diff2 += (af - bf) * (af - bf);
    }
    let cos = dot / (zn2.sqrt() * rn2.sqrt());
    let rel_l2 = diff2.sqrt() / rn2.sqrt();
    let mut masked_max = 0.0f32;
    for row in z3[0].iter().take(32).skip(29) {
        for &val in row.iter().take(4096) {
            masked_max = masked_max.max(val.abs());
        }
    }
    println!(
        "UMT5_GOLDEN_METRICS cos={cos:.8} rel_l2={rel_l2:.8} masked_max={masked_max:.8} wall_sec={:.2}",
        t0.elapsed().as_secs_f64()
    );
    assert!(
        cos >= 0.999,
        "UMT5 golden cosine {cos} < 0.999 pre-registered threshold"
    );
    assert!(rel_l2 <= 0.05, "UMT5 golden rel_l2 {rel_l2} > 0.05");
    assert!(masked_max < 1e-5, "masked positions not zero: {masked_max}");
    Ok(())
}
