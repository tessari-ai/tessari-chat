//! SFX key-set formula tests and real-GGUF StrictLoadTracker header accounting test.

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::error::Error;
use crate::weights::gguf::PackedGguf;
use crate::weights::StrictLoadTracker;

use super::{sfx_allow_unused_prefixes, sfx_model_expected_keys, sfx_t5_expected_keys};

type TestRes<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn models_cache_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence/models_cache")
}

fn allow_refs(allow: &[String]) -> Vec<&str> {
    allow.iter().map(String::as_str).collect()
}

#[test]
fn sfx_keymap_formulas_557_134_691_and_allowlists() {
    let mw = sfx_model_expected_keys();
    let t5 = sfx_t5_expected_keys();
    assert_eq!(mw.len(), 557);
    assert_eq!(t5.len(), 134);
    assert!(mw.is_disjoint(&t5));

    let mut all = mw.clone();
    all.extend(t5.iter().cloned());
    assert_eq!(all.len(), 691);
    assert!(mw.contains("model_weights/model.model.transformer.project_in.weight"));
    assert!(mw.contains(
        "model_weights/conditioner.conditioners.seconds_total.embedder.embedding.1.bias"
    ));
    assert!(mw.contains("model_weights/model.model.transformer.layers.19.ff.ff.2.weight"));
    assert!(!mw.contains("model_weights/model.model.transformer.layers.20.ff.ff.2.weight"));
    assert!(mw.contains("model_weights/model.model.transformer.layers.19.to_local_embed.2.bias"));
    assert!(mw.contains(
        "model_weights/pretransform.model.decoder.layers.3.transformers.5.self_attn.k_norm.alpha"
    ));
    assert!(!mw.contains(
        "model_weights/pretransform.model.decoder.layers.3.transformers.6.self_attn.k_norm.alpha"
    ));
    assert!(t5.contains("t5_weights/model.encoder.embed_tokens.weight"));
    assert!(t5.contains("t5_weights/model.encoder.layers.11.mlp.up_proj.weight"));
    assert!(!t5.contains("t5_weights/model.encoder.layers.12.mlp.up_proj.weight"));

    let allow = sfx_allow_unused_prefixes();
    assert_eq!(
        allow.len(),
        9,
        "7 exact inv_freq strings + 2 prefix strings"
    );
    assert!(allow
        .iter()
        .any(|p| p == "model_weights/pretransform.model.encoder."));
    assert!(allow.iter().any(|p| p == "t5_weights/model.decoder."));
    for p in &allow {
        assert!(
            !all.iter().any(|e| e.starts_with(p)),
            "SFX allow string must not mask expected key {p}"
        );
    }
}

#[test]
#[ignore = "read-only SFX real GGUF header strict accounting (GOAL-021 C08)"]
fn header_accounting_sfx_gguf() -> TestRes<()> {
    let path = models_cache_dir().join("stable-audio-3-small-sfx-q8_0.gguf");
    let packed = PackedGguf::open(&path)?;
    let mut expected = sfx_model_expected_keys();
    expected.extend(sfx_t5_expected_keys());
    let source: BTreeSet<String> = packed.directory().keys().into_iter().collect();
    let allow = sfx_allow_unused_prefixes();
    assert_eq!(expected.len(), 691);
    assert_eq!(source.len(), 1024);
    assert_eq!(source.difference(&expected).count(), 333);
    for k in source.difference(&expected) {
        assert!(
            allow.iter().any(|p| k.starts_with(p)),
            "unloaded SFX key {k} outside allowlist"
        );
    }
    for p in &allow {
        assert!(
            !expected.iter().any(|e| e.starts_with(p)),
            "SFX allow masks expected: {p}"
        );
    }

    let arefs = allow_refs(&allow);
    let mut ok = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in &expected {
        ok.record_loaded(k)?;
    }
    ok.finish(&arefs)?;

    let omit = expected.iter().next().ok_or("expected non-empty")?;
    let mut miss = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in &expected {
        if k != omit {
            miss.record_loaded(k)?;
        }
    }
    assert!(matches!(
        miss.finish(&arefs),
        Err(Error::WeightsInvalid { .. })
    ));

    let mut bad_src = source.clone();
    bad_src.insert("__sfx_injected_orphan__/weight".to_string());
    let mut orph = StrictLoadTracker::new(expected.clone(), bad_src);
    for k in &expected {
        orph.record_loaded(k)?;
    }
    assert!(matches!(
        orph.finish(&arefs),
        Err(Error::WeightsInvalid { .. })
    ));
    Ok(())
}
