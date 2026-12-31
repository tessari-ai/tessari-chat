//! Bijective AIO checkpoint key-to-bucket mapping and strict load plan over all 1,664 source tensors.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

/// Named parameter buckets partitioning the AIO checkpoint (8 loaded buckets plus VAE encoder allowlist).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AioBucket {
    /// `qwen3_06b` text condition model (`311` raw keys).
    Qwen06b,
    /// `qwen3_2b` planner model (`311` raw keys).
    Qwen2b,
    /// DiT `decoder` blocks and embeddings (`476` raw keys).
    DitDecoder,
    /// DiT `encoder` condition encoder (`140` raw keys).
    DitConditionEncoder,
    /// DiT `tokenizer` audio quantizer (`32` raw keys).
    DitAudioTokenizer,
    /// DiT `detokenizer` 25 Hz feature decoder (`28` raw keys).
    DitAudioDetokenizer,
    /// DiT `null_condition_emb` parameter (`1` key).
    DitNullCondition,
    /// VAE `decoder` weight-norm conv stack (`182` raw keys).
    VaeDecoder,
    /// VAE `encoder` stack (`183` raw keys, explicitly unused in text-to-music route).
    VaeEncoderAllowlist,
}

/// Expected key counts for each bucket in canonical order (sum `1,664`).
pub fn bucket_expected_counts() -> [(AioBucket, usize); 9] {
    [
        (AioBucket::Qwen06b, 311),
        (AioBucket::Qwen2b, 311),
        (AioBucket::DitDecoder, 476),
        (AioBucket::DitConditionEncoder, 140),
        (AioBucket::DitAudioTokenizer, 32),
        (AioBucket::DitAudioDetokenizer, 28),
        (AioBucket::DitNullCondition, 1),
        (AioBucket::VaeDecoder, 182),
        (AioBucket::VaeEncoderAllowlist, 183),
    ]
}

/// Returns the target bucket for an exact AIO tensor name, or `None` if unmapped/unknown.
pub fn bucket_for_key(aio_key: &str) -> Option<AioBucket> {
    if aio_key == "model.diffusion_model.null_condition_emb" {
        return Some(AioBucket::DitNullCondition);
    }
    if aio_key.starts_with("model.diffusion_model.decoder.") {
        Some(AioBucket::DitDecoder)
    } else if aio_key.starts_with("model.diffusion_model.encoder.") {
        Some(AioBucket::DitConditionEncoder)
    } else if aio_key.starts_with("model.diffusion_model.tokenizer.") {
        Some(AioBucket::DitAudioTokenizer)
    } else if aio_key.starts_with("model.diffusion_model.detokenizer.") {
        Some(AioBucket::DitAudioDetokenizer)
    } else if aio_key.starts_with("text_encoders.qwen3_06b.") {
        Some(AioBucket::Qwen06b)
    } else if aio_key.starts_with("text_encoders.qwen3_2b.") {
        Some(AioBucket::Qwen2b)
    } else if aio_key.starts_with("vae.decoder.") {
        Some(AioBucket::VaeDecoder)
    } else if aio_key.starts_with("vae.encoder.") {
        Some(AioBucket::VaeEncoderAllowlist)
    } else {
        None
    }
}

/// Maps a complete source key list into buckets, refusing duplicates, unknown keys or count mismatches.
pub fn assign_aio_buckets(keys: &[String]) -> Result<BTreeMap<String, AioBucket>> {
    let mut out: BTreeMap<String, AioBucket> = BTreeMap::new();
    let mut counts: BTreeMap<AioBucket, usize> = BTreeMap::new();
    for k in keys {
        if out.contains_key(k) {
            return Err(Error::WeightsInvalid {
                detail: format!("duplicate source key in header list: {k}"),
            });
        }
        let b = bucket_for_key(k).ok_or_else(|| Error::WeightsInvalid {
            detail: format!("unmapped AIO checkpoint key: {k}"),
        })?;
        *counts.entry(b).or_insert(0) += 1;
        out.insert(k.clone(), b);
    }
    for (b, exp_n) in bucket_expected_counts() {
        let got = counts.get(&b).copied().unwrap_or(0);
        if got != exp_n {
            return Err(Error::WeightsInvalid {
                detail: format!("bucket {b:?} expected {exp_n} keys but source has {got}"),
            });
        }
    }
    Ok(out)
}

/// Reads the embedded exact list of 183 `vae.encoder.*` allowlist AIO key names.
pub fn vae_encoder_allowlist_fixture() -> Result<Vec<String>> {
    serde_json::from_str(include_str!("fixtures/vae_encoder_allowlist.json")).map_err(|e| {
        Error::WeightsInvalid {
            detail: format!("invalid embedded VAE encoder allowlist fixture: {e}"),
        }
    })
}

/// Strict load plan holding expected loaded AIO keys, allowlisted encoder keys and all source keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AioStrictPlan {
    /// Exact `1,481` loaded raw AIO key names expected to be marked loaded.
    pub expected_loaded: BTreeSet<String>,
    /// Exact `183` `vae.encoder.*` AIO key names allowed unused by the text-to-music route.
    pub allowlist_vae_encoder: BTreeSet<String>,
    /// All `1,664` AIO key names present in source header.
    pub source_keys: BTreeSet<String>,
}

impl AioStrictPlan {
    /// Creates a fresh crate `StrictLoadTracker` pre-populated with expected/source sets.
    pub fn new_tracker(&self) -> StrictLoadTracker {
        StrictLoadTracker::new(self.expected_loaded.clone(), self.source_keys.clone())
    }
}

/// Builds a verified strict load plan from source header keys (`1,664` partition and allowlist equality).
pub fn plan_strict_load(source_keys: &[String]) -> Result<AioStrictPlan> {
    let map = assign_aio_buckets(source_keys)?;
    let expected_loaded: BTreeSet<String> = map
        .iter()
        .filter(|(_, b)| **b != AioBucket::VaeEncoderAllowlist)
        .map(|(k, _)| k.clone())
        .collect();
    let allowlist: BTreeSet<String> = map
        .iter()
        .filter(|(_, b)| **b == AioBucket::VaeEncoderAllowlist)
        .map(|(k, _)| k.clone())
        .collect();
    let fixture_set: BTreeSet<String> = vae_encoder_allowlist_fixture()?.into_iter().collect();
    if allowlist != fixture_set {
        return Err(Error::WeightsInvalid {
            detail: "source VAE encoder allowlist keys differ from exact 183-key fixture"
                .to_string(),
        });
    }
    if expected_loaded.len() != 1481 || allowlist.len() != 183 {
        return Err(Error::WeightsInvalid {
            detail: "loaded/allowlist partition sizes do not match 1481/183".to_string(),
        });
    }
    Ok(AioStrictPlan {
        expected_loaded,
        allowlist_vae_encoder: allowlist,
        source_keys: source_keys.iter().cloned().collect(),
    })
}

/// Finishes strict tracker verification via crate `StrictLoadTracker::finish` with given allow prefixes.
pub fn finish_strict_tracker(
    plan: &AioStrictPlan,
    tracker: &StrictLoadTracker,
    allow_unused_prefixes: &[&str],
) -> Result<()> {
    if tracker.loaded_count() == 0 && !plan.expected_loaded.is_empty() {
        return Err(Error::WeightsInvalid {
            detail: "strict tracker has zero recorded loads".to_string(),
        });
    }
    tracker.finish(allow_unused_prefixes)
}

/// Builds a zero-allowlist per-bucket tracker (`expected == source` = exact keys of `bucket`).
pub(crate) fn bucket_tracker_from_source(
    source: &SafetensorsSource,
    bucket: AioBucket,
) -> Result<StrictLoadTracker> {
    let keys: BTreeSet<String> = source
        .keys()
        .into_iter()
        .filter(|k| bucket_for_key(k) == Some(bucket))
        .collect();
    let (_, exp_n) = bucket_expected_counts()
        .into_iter()
        .find(|(b, _)| *b == bucket)
        .ok_or_else(|| Error::WeightsInvalid {
            detail: "unknown bucket".to_string(),
        })?;
    if keys.len() != exp_n {
        return Err(Error::WeightsInvalid {
            detail: format!("bucket {bucket:?} header count {} != {exp_n}", keys.len()),
        });
    }
    Ok(StrictLoadTracker::new(keys.clone(), keys))
}

/// Builds a zero-allowlist tracker over the union of exact AIO keys of `buckets` (verifying expected counts).
pub(crate) fn multi_bucket_tracker(
    source: &SafetensorsSource,
    buckets: &[AioBucket],
) -> Result<StrictLoadTracker> {
    let mut expected_n = 0usize;
    for &b in buckets {
        let (_, exp) = bucket_expected_counts()
            .into_iter()
            .find(|(bb, _)| *bb == b)
            .ok_or_else(|| Error::WeightsInvalid {
                detail: "unknown bucket in multi_bucket_tracker".to_string(),
            })?;
        expected_n = expected_n
            .checked_add(exp)
            .ok_or_else(|| Error::WeightsInvalid {
                detail: "bucket expected count sum overflow".to_string(),
            })?;
    }
    let keys: BTreeSet<String> = source
        .keys()
        .into_iter()
        .filter(|k| bucket_for_key(k).is_some_and(|b| buckets.contains(&b)))
        .collect();
    if keys.len() != expected_n {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "multi-bucket header key count {} != expected {expected_n}",
                keys.len()
            ),
        });
    }
    Ok(StrictLoadTracker::new(keys.clone(), keys))
}
