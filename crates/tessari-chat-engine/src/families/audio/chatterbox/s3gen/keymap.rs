//! Strict key accounting and bijective `s3gen.pt` bucket coverage across all 2490 tensors.

use std::collections::BTreeSet;

use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Deserialize)]
struct KeyMapDoc {
    s3tok: BTreeSet<String>,
    flow: BTreeSet<String>,
    camp_params: BTreeSet<String>,
    camp_nbt: BTreeSet<String>,
    vocoder: BTreeSet<String>,
}

fn load_doc() -> Result<KeyMapDoc> {
    serde_json::from_str(include_str!("../fixtures/chatterbox_key_map.json")).map_err(|e| {
        Error::WeightsInvalid {
            detail: format!("chatterbox_key_map.json parse failed: {e}"),
        }
    })
}

/// Exact per-owner tensor counts after bijective `s3gen.pt` key verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyCoverageSummary {
    /// Total unique checkpoint keys covered (`2490`).
    pub total_keys: usize,
    /// Keys owned by speech tokenizer (`tokenizer.*`).
    pub s3tok_keys: usize,
    /// Keys owned by CFM flow module (`flow.*`).
    pub flow_keys: usize,
    /// Parameter/statistics keys loaded into CAMPPlus speaker encoder.
    pub camp_loaded_keys: usize,
    /// Non-parameter BatchNorm `num_batches_tracked` buffers explicitly allowlisted and accounted.
    pub camp_allowlisted_buffer_keys: usize,
    /// Keys owned by HiFT vocoder (`mel2wav.*`, including weight-norm pairs).
    pub vocoder_keys: usize,
    /// Missing expected keys (always `0` when `Ok` is returned).
    pub missing_count: usize,
    /// Unmapped checkpoint keys (always `0` when `Ok` is returned).
    pub unmapped_count: usize,
}

/// Returns exact set of 1121 `flow.*` checkpoint keys expected by the CFM flow module.
pub fn expected_flow_keys() -> BTreeSet<String> {
    load_doc().map(|d| d.flow).unwrap_or_default()
}

pub(crate) fn expected_vocoder_keys() -> BTreeSet<String> {
    load_doc().map(|d| d.vocoder).unwrap_or_default()
}

pub(crate) fn expected_camp_sets() -> (BTreeSet<String>, BTreeSet<String>) {
    load_doc()
        .map(|d| (d.camp_params, d.camp_nbt))
        .unwrap_or_default()
}

pub(crate) fn all_five_sets() -> Result<Vec<BTreeSet<String>>> {
    let d = load_doc()?;
    Ok(vec![d.s3tok, d.flow, d.camp_params, d.camp_nbt, d.vocoder])
}

fn key_mismatch_err(kind: &str, missing: usize, extra: usize) -> Error {
    Error::WeightsInvalid {
        detail: format!("{kind} key set mismatch: missing={missing} extra={extra}"),
    }
}

/// Validates flow key set equality against expected 1121 `flow.*` keys.
pub(crate) fn validate_flow_key_set(source: &BTreeSet<String>) -> Result<()> {
    let exp = expected_flow_keys();
    let missing = exp.difference(source).count();
    let extra = source.difference(&exp).count();
    if missing > 0 || extra > 0 {
        return Err(key_mismatch_err("flow", missing, extra));
    }
    Ok(())
}

pub(crate) fn validate_keys_exact(
    source: &BTreeSet<String>,
    exp: &BTreeSet<String>,
    label: &str,
) -> Result<()> {
    let missing = exp.difference(source).count();
    let extra = source.difference(exp).count();
    if missing > 0 || extra > 0 {
        return Err(key_mismatch_err(label, missing, extra));
    }
    Ok(())
}

/// Verifies full bijective coverage of all 2490 `s3gen.pt` keys with explicit non-param buffer allowlist.
pub fn verify_s3gen_key_coverage(source_keys: &BTreeSet<String>) -> Result<KeyCoverageSummary> {
    let d = load_doc()?;
    let sets = [&d.s3tok, &d.flow, &d.camp_params, &d.camp_nbt, &d.vocoder];
    let mut union = BTreeSet::new();
    for s in sets {
        for k in s {
            if !union.insert(k.clone()) {
                return Err(key_mismatch_err("overlapping bucket key", 0, 1));
            }
        }
    }
    if union.len() != 2_490 {
        return Err(key_mismatch_err(
            "bucket table total != 2490",
            union.len(),
            2_490,
        ));
    }
    let missing = union.difference(source_keys).count();
    let unmapped = source_keys.difference(&union).count();
    if missing > 0 || unmapped > 0 {
        return Err(key_mismatch_err(
            "s3gen.pt 2490 coverage",
            missing,
            unmapped,
        ));
    }
    Ok(KeyCoverageSummary {
        total_keys: source_keys.len(),
        s3tok_keys: d.s3tok.len(),
        flow_keys: d.flow.len(),
        camp_loaded_keys: d.camp_params.len(),
        camp_allowlisted_buffer_keys: d.camp_nbt.len(),
        vocoder_keys: d.vocoder.len(),
        missing_count: 0,
        unmapped_count: 0,
    })
}
