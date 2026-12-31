//! Pure UMT5 math, FP8 table, tracker accounting and tokenizer golden parity tests.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use candle_core::{Device, Tensor};

use super::tokenizer::{parse_token_weights, Umt5Tokenizer};
use super::weights::{
    classify_umt5_key, dequantize_fp8_scaled_vec, e4m3fn_to_f32, umt5_expected_and_source_keys,
    umt5_synthetic_412_keys, Umt5KeyClass,
};
use crate::error::Result;
use crate::weights::tracker::StrictLoadTracker;

pub(super) const CANON_TOKENIZER_JSON: &str = "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence/w007_umt5_tokenizer.json";
pub(super) const REAL_UMT5_ST: &str = "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors";

pub(super) fn shared_tok() -> Umt5Tokenizer {
    static TOK: OnceLock<Arc<Umt5Tokenizer>> = OnceLock::new();
    TOK.get_or_init(|| {
        Arc::new(Umt5Tokenizer::from_file(CANON_TOKENIZER_JSON).expect("load canonical tokenizer"))
    })
    .as_ref()
    .clone()
}

fn u32_vec(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .expect("json array")
        .iter()
        .map(|x| u32::try_from(x.as_u64().expect("u64")).expect("u32"))
        .collect()
}

fn f32_vec(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .expect("json array")
        .iter()
        .map(|x| x.as_f64().expect("f64") as f32)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn umt5_fp8_e4m3_all_256_bytes_bit_exact() -> Result<()> {
    let doc: serde_json::Value =
        serde_json::from_str::<serde_json::Value>(include_str!("fixtures/fp8_e4m3_table.json"))
            .map_err(|e| crate::error::Error::validation(format!("fixture json: {e}")))?;
    let entries = doc["entries"].as_array().expect("entries array");
    assert_eq!(entries.len(), 256);
    let mut nan_count = 0usize;
    for e in entries {
        let b = u8::try_from(e["byte"].as_u64().expect("byte")).expect("u8");
        let got = e4m3fn_to_f32(b);
        let want_nan = e["is_nan"].as_bool().expect("bool");
        if want_nan {
            assert!(got.is_nan(), "byte {b} must decode to NaN");
            nan_count += 1;
        } else {
            assert!(!got.is_nan(), "byte {b} must not decode to NaN");
            let hex = e["bits_hex"]
                .as_str()
                .expect("bits hex")
                .trim_start_matches("0x");
            let want_bits = u32::from_str_radix(hex, 16).expect("parse hex bits");
            assert_eq!(got.to_bits(), want_bits, "byte {b:#04x} bits mismatch");
        }
    }
    assert_eq!(nan_count, 2, "E4M3FN NaN only at 0x7F and 0xFF");
    assert_eq!(e4m3fn_to_f32(0x38).to_bits(), 1.0f32.to_bits());
    assert_eq!(e4m3fn_to_f32(0xB8).to_bits(), (-1.0f32).to_bits());
    assert_eq!(e4m3fn_to_f32(0x7E), 448.0);
    assert_eq!(e4m3fn_to_f32(0x01), 1.0 / 512.0);
    Ok(())
}

#[test]
fn wan_umt5_fp8_scalar_scale_synthetic_mini_tensor() -> Result<()> {
    let bytes = [0x38u8, 0xB8, 0x01, 0x00];
    let got = dequantize_fp8_scaled_vec(&bytes, 2.5);
    let want = [2.5f32, -2.5, 2.5 / 512.0, 0.0];
    assert_eq!(got, want.to_vec());

    let dt = crate::weights::fp8::dequantize_fp8(
        &[0x38, 0x40, 0x42, 0x44],
        &[2, 2],
        &Tensor::from_vec(vec![3.0f32], (), &Device::Cpu)?,
        candle_core::DType::F32,
        &Device::Cpu,
    )?;
    let vals = dt.flatten_all()?.to_vec1::<f32>()?;
    let expected: Vec<f32> = [0x38u8, 0x40, 0x42, 0x44]
        .iter()
        .map(|&b| e4m3fn_to_f32(b) * 3.0)
        .collect();
    assert_eq!(vals, expected);
    Ok(())
}

#[test]
fn umt5_keymap_412_classification_and_strict_tracker_accounting() -> Result<()> {
    let keys = umt5_synthetic_412_keys();
    assert_eq!(keys.len(), 412, "synthetic key count");
    let uniq: BTreeSet<String> = keys.iter().cloned().collect();
    assert_eq!(uniq.len(), 412, "synthetic keys unique");
    let mut hist = BTreeMap::new();
    for k in &keys {
        *hist.entry(classify_umt5_key(k)).or_insert(0usize) += 1;
    }
    let want_hist = BTreeMap::from([
        (Some(Umt5KeyClass::Fp8LinearWeight), 168usize),
        (Some(Umt5KeyClass::Fp8ScaleWeight), 168),
        (Some(Umt5KeyClass::RelativeBias), 24),
        (Some(Umt5KeyClass::LayerNormWeight), 49),
        (Some(Umt5KeyClass::SharedEmbedding), 1),
        (Some(Umt5KeyClass::TokenizerSpieceBlob), 1),
        (Some(Umt5KeyClass::ScaledFp8Marker), 1),
    ]);
    assert_eq!(hist, want_hist, "412-key class histogram mismatch");
    let (expected, source) = umt5_expected_and_source_keys(&keys);
    assert_eq!(expected.len(), 411);
    assert_eq!(source.len(), 412);
    assert_eq!(
        source
            .iter()
            .filter(|k| k.starts_with("scaled_fp8"))
            .count(),
        1
    );

    let mut ok_t = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in &expected {
        ok_t.record_loaded(k)?;
    }
    ok_t.finish(&["scaled_fp8"])?;

    let mut miss_t = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in expected
        .iter()
        .filter(|k| k.as_str() != "encoder.final_layer_norm.weight")
    {
        miss_t.record_loaded(k)?;
    }
    assert!(
        miss_t.finish(&["scaled_fp8"]).is_err(),
        "missing final_layer_norm must fail finish"
    );

    let mut no_sp = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in expected.iter().filter(|k| k.as_str() != "spiece_model") {
        no_sp.record_loaded(k)?;
    }
    assert!(
        no_sp.finish(&["scaled_fp8"]).is_err(),
        "missing spiece_model must NOT be allowlisted"
    );

    let mut ext_src = source.clone();
    ext_src.insert("encoder.block.0.extra_rogue.weight".to_string());
    let rogue_t = StrictLoadTracker::new(expected, ext_src);
    assert!(
        rogue_t.finish(&["scaled_fp8"]).is_err(),
        "unexpected source tensor must fail"
    );
    assert_eq!(classify_umt5_key("unknown.tensor.key"), None);
    Ok(())
}

#[test]
fn umt5_tokenizer_6_golden_token_ids_masks_exact() -> Result<()> {
    let tok = shared_tok();
    let doc: serde_json::Value =
        serde_json::from_str::<serde_json::Value>(include_str!("fixtures/token_ids_golden.json"))
            .map_err(|e| crate::error::Error::validation(format!("fixture json: {e}")))?;
    let goldens = doc["goldens"].as_array().expect("goldens");
    assert_eq!(goldens.len(), 6);
    let mut exact = 0usize;
    for (idx, g) in goldens.iter().enumerate() {
        let text = g["text"].as_str().expect("text");
        let got = tok.tokenize_padded(text)?;
        assert_eq!(
            got.token_ids,
            u32_vec(&g["padded_token_ids"]),
            "golden {idx} token_ids mismatch"
        );
        assert_eq!(
            got.attention_mask,
            u32_vec(&g["attention_mask"]),
            "golden {idx} mask mismatch"
        );
        assert_eq!(
            got.raw_token_count,
            g["raw_token_ids"].as_array().expect("arr").len()
        );
        assert_eq!(
            got.token_ids.len(),
            usize::try_from(g["expected_seq_len"].as_u64().expect("len")).unwrap_or(0)
        );
        exact += 1;
    }
    assert_eq!(exact, 6);
    let g6 = tok.tokenize_padded(goldens[5]["text"].as_str().expect("g6 text"))?;
    assert!(
        g6.raw_token_count > 512,
        "G6 must exceed 512 without truncation"
    );
    let g1 = tok.tokenize_padded(goldens[0]["text"].as_str().expect("g1 text"))?;
    assert_eq!(g1.token_ids.len(), 512);
    Ok(())
}

#[test]
fn wan_umt5_tokenizer_reference_sample_ids_and_empty_mask() -> Result<()> {
    let tok = shared_tok();
    assert_eq!(tok.encode_ids("")?, vec![1u32]);
    assert_eq!(tok.encode_ids("</s>")?, vec![15501, 281, 926, 1]);
    assert_eq!(tok.encode_ids("Hello world")?, vec![23231, 3914, 1]);
    assert_eq!(tok.encode_ids("Привет мир")?, vec![201698, 13337, 1]);
    let empty = tok.tokenize_padded("")?;
    assert_eq!(empty.token_ids.len(), 512);
    assert_eq!(empty.token_ids[0], 1);
    assert!(empty.token_ids[1..].iter().all(|&t| t == 0));
    assert_eq!(empty.attention_mask.iter().sum::<u32>(), 1);
    assert_eq!(empty.attention_mask[0], 1);
    Ok(())
}

#[test]
fn umt5_parenthesis_weights_parse_and_tokenization_parity() -> Result<()> {
    let tok = shared_tok();
    let doc: serde_json::Value = serde_json::from_str::<serde_json::Value>(include_str!(
        "fixtures/token_weights_examples.json"
    ))
    .map_err(|e| crate::error::Error::validation(format!("fixture json: {e}")))?;
    for ex in doc["examples"].as_array().expect("examples") {
        let text = ex["input_text"].as_str().expect("text");
        let segs = parse_token_weights(text);
        let ref_segs = ex["parsed_weight_segments"].as_array().expect("segs");
        assert_eq!(
            segs.len(),
            ref_segs.len(),
            "segment count mismatch for {text}"
        );
        for (got, want) in segs.iter().zip(ref_segs.iter()) {
            assert_eq!(
                &got.0,
                want["segment"].as_str().expect("seg"),
                "segment text for {text}"
            );
            assert!(
                (got.1 - want["weight"].as_f64().expect("w") as f32).abs() < 1e-6,
                "weight mismatch"
            );
        }
        let enc = tok.tokenize_padded(text)?;
        assert_eq!(
            enc.token_ids,
            u32_vec(&ex["token_ids"]),
            "weighted token_ids mismatch for {text}"
        );
        assert_eq!(enc.attention_mask, u32_vec(&ex["attention_mask"]));
        assert_eq!(
            enc.has_non_unit_weights,
            ex["has_non_unit_weights"].as_bool().expect("hw")
        );
        let rw = f32_vec(&ex["weights"]);
        assert_eq!(enc.weights.len(), rw.len());
        assert!(
            max_abs_diff(&enc.weights, &rw) < 1e-6,
            "weights vector mismatch for {text}"
        );
    }
    Ok(())
}
