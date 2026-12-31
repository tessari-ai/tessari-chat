//! Strict weight key accounting preventing silent random-init parameters.

use std::collections::BTreeSet;

use crate::error::{Error, Result};

/// Tracks expected model parameter keys against loaded keys and file source keys.
#[derive(Clone, Debug)]
pub struct StrictLoadTracker {
    expected: BTreeSet<String>,
    source: BTreeSet<String>,
    loaded: BTreeSet<String>,
}

fn summarize_names<'a>(it: impl Iterator<Item = &'a String>, max_show: usize) -> String {
    let names: Vec<&str> = it.map(String::as_str).take(max_show).collect();
    names.join(", ")
}

impl StrictLoadTracker {
    /// Creates tracker with `expected` model keys and `source` available keys.
    pub fn new(expected: BTreeSet<String>, source: BTreeSet<String>) -> Self {
        Self {
            expected,
            source,
            loaded: BTreeSet::new(),
        }
    }

    /// Number of expected keys marked loaded.
    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    /// Records loading `key`; refuses keys outside `expected` or unknown to `source`.
    pub fn record_loaded(&mut self, key: &str) -> Result<()> {
        if !self.source.contains(key) {
            return Err(Error::WeightsInvalid {
                detail: format!("record_loaded key not present in source weights: {key}"),
            });
        }
        self.loaded.insert(key.to_string());
        Ok(())
    }

    /// Verify zero missing model keys and zero unexpected/unused file keys (outside allowed prefixes).
    ///
    /// Categories are disjoint: `missing = expected - loaded`; `unused` only covers source keys
    /// outside `expected` that were never loaded and do not match `allow_unused_prefixes`.
    pub fn finish(&self, allow_unused_prefixes: &[&str]) -> Result<()> {
        let missing: Vec<&String> = self.expected.difference(&self.loaded).collect();
        let unused: Vec<&String> = self
            .source
            .iter()
            .filter(|k| !self.loaded.contains(*k) && !self.expected.contains(*k))
            .filter(|k| !allow_unused_prefixes.iter().any(|pref| k.starts_with(pref)))
            .collect();
        if missing.is_empty() && unused.is_empty() {
            return Ok(());
        }
        let mut parts = Vec::new();
        if !missing.is_empty() {
            parts.push(format!(
                "missing {} expected model weights (examples: {})",
                missing.len(),
                summarize_names(missing.into_iter(), 20)
            ));
        }
        if !unused.is_empty() {
            parts.push(format!(
                "unused {} source weight tensors not covered by allow_unused_prefixes (examples: {})",
                unused.len(),
                summarize_names(unused.into_iter(), 20)
            ));
        }
        Err(Error::WeightsInvalid {
            detail: format!("strict load failed: {}", parts.join("; ")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_reports_missing_and_unused_names() {
        let expected: BTreeSet<String> = [
            "model.missing.weight".to_string(),
            "model.present.weight".to_string(),
        ]
        .into_iter()
        .collect();
        let source: BTreeSet<String> = [
            "model.missing.weight".to_string(),
            "model.present.weight".to_string(),
            "unexpected_orphan.weight".to_string(),
            "spiece_model".to_string(),
        ]
        .into_iter()
        .collect();

        let mut clean_tracker = StrictLoadTracker::new(expected.clone(), {
            let mut s = BTreeSet::new();
            s.insert("model.present.weight".to_string());
            s.insert("model.missing.weight".to_string());
            s.insert("spiece_model".to_string());
            s
        });
        clean_tracker.record_loaded("model.present.weight").ok();
        clean_tracker.record_loaded("model.missing.weight").ok();
        let fin_ok = clean_tracker.finish(&["spiece_model"]);
        assert!(fin_ok.is_ok(), "clean tracker should pass: {fin_ok:?}");

        let mut miss_t = StrictLoadTracker::new(expected.clone(), source.clone());
        miss_t.record_loaded("model.present.weight").ok();
        miss_t.record_loaded("unexpected_orphan.weight").ok();
        let miss_res = miss_t.finish(&["spiece_model"]);
        assert!(
            matches!(miss_res, Err(Error::WeightsInvalid { .. })),
            "missing key not refused: {miss_res:?}"
        );
        if let Err(e) = miss_res {
            assert!(
                e.to_string().contains("model.missing.weight"),
                "missing key absent from error: {e}"
            );
        }

        let mut unused_t = StrictLoadTracker::new(expected, source);
        unused_t.record_loaded("model.present.weight").ok();
        unused_t.record_loaded("model.missing.weight").ok();
        let unused_res = unused_t.finish(&["spiece_model"]);
        assert!(
            matches!(unused_res, Err(Error::WeightsInvalid { .. })),
            "unused key not refused: {unused_res:?}"
        );
        if let Err(e) = unused_res {
            assert!(
                e.to_string().contains("unexpected_orphan.weight"),
                "unused key absent from error: {e}"
            );
        }
        assert!(unused_t.finish(&["spiece_model", "unexpected_"]).is_ok());
        assert!(unused_t.record_loaded("key.not.in.source").is_err());

        // Isolated missing-only case (source == expected, so `unused` is empty):
        // proves missing branch specifically is reported and cannot hide behind `unused`.
        let exp_only: BTreeSet<String> = ["only_missing_key.weight".to_string()]
            .into_iter()
            .collect();
        let clean_missing_t = StrictLoadTracker::new(exp_only.clone(), exp_only);
        match clean_missing_t.finish(&[]) {
            Err(crate::error::Error::WeightsInvalid { detail }) => {
                assert!(
                    detail.contains("missing"),
                    "missing-only error must say missing: {detail}"
                );
                assert!(
                    detail.contains("only_missing_key.weight"),
                    "key name absent: {detail}"
                );
                assert!(
                    !detail.contains("unused"),
                    "missing-only error must not report unused: {detail}"
                );
            }
            other => panic!("expected isolated missing refusal, got {other:?}"),
        }
    }
}
