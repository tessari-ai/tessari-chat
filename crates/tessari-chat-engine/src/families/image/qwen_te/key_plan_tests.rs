//! Strict TE 1254 loaded + 4 allowlist key accounting tests against real header key list.

use std::collections::BTreeSet;

use serde::Deserialize;

use super::key_plan::{te_expected_loaded_keys, te_unused_exact_keys, TE_UNUSED_ALLOW_PREFIXES};
use crate::error::{Error, Result};
use crate::weights::StrictLoadTracker;

#[derive(Debug, Deserialize)]
struct TeKeysFile {
    total_keys: usize,
    keys: Vec<String>,
}

#[test]
fn te_key_plan_exact_1254_loaded_and_4_allowlisted() -> Result<()> {
    let fx: TeKeysFile = serde_json::from_str(include_str!("fixtures/te_keys_fixture.json"))
        .map_err(|e| Error::validation(format!("parse te_keys_fixture: {e}")))?;
    assert_eq!(fx.total_keys, 1258);
    let all: BTreeSet<String> = fx.keys.into_iter().collect();
    assert_eq!(all.len(), 1258);

    let expected = te_expected_loaded_keys(&all)?;
    assert_eq!(expected.len(), 1254);
    let exact4 = te_unused_exact_keys();
    assert_eq!(exact4.len(), 4);
    let diff: BTreeSet<String> = all.difference(&expected).cloned().collect();
    assert_eq!(
        diff, exact4,
        "all_keys - expected must be exactly the 4 unused keys"
    );

    let allow_matched: BTreeSet<String> = all
        .iter()
        .filter(|k| TE_UNUSED_ALLOW_PREFIXES.iter().any(|p| k.starts_with(p)))
        .cloned()
        .collect();
    assert_eq!(
        allow_matched, exact4,
        "allowlist prefixes must match ONLY the 4 unused keys in the real 1258 file"
    );

    // StrictLoadTracker accounting with explicit allowlist passes only when all 1254 loaded.
    let mut tracker = StrictLoadTracker::new(expected.clone(), all.clone());
    for k in &expected {
        tracker.record_loaded(k)?;
    }
    tracker.finish(TE_UNUSED_ALLOW_PREFIXES)?;

    // Without allowlist those exact 4 become unused -> refusal (proves we do NOT load them).
    match tracker.finish(&[]) {
        Err(e) => assert!(
            e.to_string().contains("lm_head.") && e.to_string().contains("model.norm.weight")
        ),
        Ok(()) => {
            return Err(Error::conflict(
                "tracker passed without allowlist unexpectedly",
            ))
        }
    }

    // Missing one of 1254 -> refusal naming missing key.
    let mut missing_tracker = StrictLoadTracker::new(expected.clone(), all.clone());
    let mut skipped: Option<&String> = None;
    for k in &expected {
        if k == "model.embed_tokens.weight" {
            skipped = Some(k);
            continue;
        }
        missing_tracker.record_loaded(k)?;
    }
    assert!(skipped.is_some());
    match missing_tracker.finish(TE_UNUSED_ALLOW_PREFIXES) {
        Err(e) => assert!(e.to_string().contains("model.embed_tokens.weight")),
        Ok(()) => return Err(Error::conflict("tracker passed with missing embed_tokens")),
    }

    // Refusal from key planner itself when a required source key (one of exact 4) is absent.
    let mut incomplete = all.clone();
    incomplete.remove("lm_head.weight");
    match te_expected_loaded_keys(&incomplete) {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(
                detail.contains("lm_head.weight"),
                "planner refusal must name missing lm_head.weight: {detail}"
            );
        }
        other => {
            return Err(Error::conflict(format!(
                "expected WeightsInvalid on incomplete key set, got {other:?}"
            )))
        }
    }
    Ok(())
}
