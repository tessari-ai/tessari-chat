//! Cluster SFX-C tests: parameterized key-set builders, allowlist non-masking and strict tracker.

use std::collections::BTreeSet;

use crate::error::Error;
use crate::weights::StrictLoadTracker;

use super::config::{StableAudioConfig, T5GemmaConfig};
use super::keymap::{
    sfx_allow_unused_prefixes_for, sfx_model_expected_keys, sfx_model_expected_keys_for,
    sfx_t5_expected_keys, sfx_t5_expected_keys_for, SfxKeyCounts,
};

type TestRes<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn is_weights_invalid<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::WeightsInvalid { .. }))
}

fn allow_refs(allow: &[String]) -> Vec<&str> {
    allow.iter().map(String::as_str).collect()
}

#[test]
fn parameterized_real_counts_match_557_134_and_allowlist_9() -> TestRes<()> {
    let counts = SfxKeyCounts {
        dit_depth: 20,
        t5_layers: 12,
        same_dec_depth: 6,
    };
    let mw = sfx_model_expected_keys_for(&counts);
    let t5 = sfx_t5_expected_keys_for(&counts);
    let allow = sfx_allow_unused_prefixes_for(&counts);
    assert_eq!(mw.len(), 557);
    assert_eq!(t5.len(), 134);
    assert_eq!(allow.len(), 9);

    assert_eq!(mw, sfx_model_expected_keys());
    assert_eq!(t5, sfx_t5_expected_keys());
    assert!(mw.is_disjoint(&t5));
    let mut all = mw.clone();
    all.extend(t5.iter().cloned());
    assert_eq!(all.len(), 691);
    assert!(allow
        .iter()
        .any(|p| p == "model_weights/pretransform.model.encoder."));
    assert!(allow.iter().any(|p| p == "t5_weights/model.decoder."));
    assert!(allow
        .iter()
        .any(|p| p == "model_weights/model.model.transformer.rotary_pos_emb.inv_freq"));
    Ok(())
}

#[test]
fn parameterized_counts_scale_linearly_with_depths() {
    let counts = SfxKeyCounts {
        dit_depth: 3,
        t5_layers: 2,
        same_dec_depth: 4,
    };
    let mw = sfx_model_expected_keys_for(&counts);
    let t5 = sfx_t5_expected_keys_for(&counts);
    let allow = sfx_allow_unused_prefixes_for(&counts);
    assert_eq!(mw.len(), 164);
    assert_eq!(t5.len(), 24);
    assert_eq!(allow.len(), 7);

    assert!(mw.contains("model_weights/model.model.transformer.layers.2.ff.ff.2.bias"));
    assert!(!mw.contains("model_weights/model.model.transformer.layers.3.ff.ff.2.bias"));
    assert!(mw.contains(
        "model_weights/pretransform.model.decoder.layers.3.transformers.3.self_attn.k_norm.alpha"
    ));
    assert!(!mw.contains(
        "model_weights/pretransform.model.decoder.layers.3.transformers.4.self_attn.k_norm.alpha"
    ));
    assert!(t5.contains("t5_weights/model.encoder.layers.1.mlp.down_proj.weight"));
    assert!(!t5.contains("t5_weights/model.encoder.layers.2.mlp.down_proj.weight"));

    let zero = SfxKeyCounts {
        dit_depth: 0,
        t5_layers: 0,
        same_dec_depth: 0,
    };
    assert_eq!(sfx_model_expected_keys_for(&zero).len(), 29);
    assert_eq!(sfx_t5_expected_keys_for(&zero).len(), 2);
    assert_eq!(sfx_allow_unused_prefixes_for(&zero).len(), 3);
}

#[test]
fn key_counts_from_configs_maps_real_and_custom_dimensions() -> TestRes<()> {
    let sa = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    let mut t5 = T5GemmaConfig::from_json_bytes(include_bytes!("fixtures/t5_config.json"))?;
    assert_eq!(t5.num_hidden_layers, 12);

    t5.num_hidden_layers = 7;
    let mut sa_custom = sa.clone();
    sa_custom.depth = 9;
    sa_custom.same_decoder_transformer_depths = vec![4];
    let custom = SfxKeyCounts::from_configs(&sa_custom, &t5)?;
    assert_eq!(
        custom,
        SfxKeyCounts {
            dit_depth: 9,
            t5_layers: 7,
            same_dec_depth: 4,
        }
    );

    let real = SfxKeyCounts::from_configs(
        &sa,
        &T5GemmaConfig {
            num_hidden_layers: 12,
            ..t5.clone()
        },
    )?;
    assert_eq!(real, SfxKeyCounts::default());
    assert_eq!(sfx_model_expected_keys_for(&real).len(), 557);

    let mut bad_sa = sa;
    bad_sa.same_decoder_transformer_depths = Vec::new();
    assert!(SfxKeyCounts::from_configs(&bad_sa, &t5).is_err());
    Ok(())
}

#[test]
fn allowlist_entries_never_mask_expected_and_unique() {
    for counts in [
        SfxKeyCounts::default(),
        SfxKeyCounts {
            dit_depth: 3,
            t5_layers: 2,
            same_dec_depth: 4,
        },
        SfxKeyCounts {
            dit_depth: 1,
            t5_layers: 1,
            same_dec_depth: 1,
        },
    ] {
        let mw = sfx_model_expected_keys_for(&counts);
        let t5 = sfx_t5_expected_keys_for(&counts);
        let allow = sfx_allow_unused_prefixes_for(&counts);
        assert_eq!(allow.len(), counts.same_dec_depth.saturating_add(3));
        assert!(!mw.is_empty() && !t5.is_empty());
        let mut expected = mw;
        expected.extend(t5);

        assert!(allow
            .iter()
            .all(|p| expected.iter().all(|e| !e.starts_with(p))));
        let broad = [
            "model_weights/pretransform.model.encoder.",
            "t5_weights/model.decoder.",
        ];
        for bp in broad {
            assert!(allow.iter().any(|p| p == bp));
            assert!(!expected.iter().any(|e| e.starts_with(bp)));
        }
        let exact_count = allow
            .iter()
            .filter(|p| !broad.contains(&p.as_str()))
            .count();
        assert_eq!(exact_count, counts.same_dec_depth.saturating_add(1));
        let unique: BTreeSet<&String> = allow.iter().collect();
        assert_eq!(unique.len(), allow.len());
    }
}

#[test]
fn strict_tracker_clean_missing_orphan_and_allowed_unused_with_parameterized_sets() -> TestRes<()> {
    let counts = SfxKeyCounts::default();
    let mut expected = sfx_model_expected_keys_for(&counts);
    expected.extend(sfx_t5_expected_keys_for(&counts));
    let allow = sfx_allow_unused_prefixes_for(&counts);
    assert_eq!(expected.len(), 691);
    assert_eq!(allow.len(), 9);

    let mut source = expected.clone();
    let allowed_unused = [
        "model_weights/pretransform.model.encoder.block0.q_proj.weight",
        "t5_weights/model.decoder.block0.ffn.wi_0.weight",
        "model_weights/model.model.transformer.rotary_pos_emb.inv_freq",
        "model_weights/pretransform.model.decoder.layers.3.transformers.0.rope.inv_freq",
    ];
    for k in allowed_unused {
        assert!(source.insert(k.to_string()));
    }
    let arefs = allow_refs(&allow);

    let mut ok_tr = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in &expected {
        ok_tr.record_loaded(k)?;
    }
    assert_eq!(ok_tr.loaded_count(), 691);
    ok_tr.finish(&arefs)?;

    let omit = expected.iter().next().ok_or("expected set non-empty")?;
    let mut miss_tr = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in &expected {
        if k != omit {
            miss_tr.record_loaded(k)?;
        }
    }
    assert!(is_weights_invalid(miss_tr.finish(&arefs)));

    let mut bad_src = source.clone();
    bad_src.insert("model_weights/unlisted_extra.weight".to_string());
    let mut extra_tr = StrictLoadTracker::new(expected.clone(), bad_src);
    for k in &expected {
        extra_tr.record_loaded(k)?;
    }
    assert!(is_weights_invalid(extra_tr.finish(&arefs)));

    Ok(())
}

#[test]
fn sfx_loader_top_and_aux_keys_match_strict_expected_names(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use super::ditweights::top_model_key;
    use super::keymap::{sfx_allow_unused_prefixes_for, sfx_model_expected_keys_for, SfxKeyCounts};
    let counts = SfxKeyCounts::default();
    let expected = sfx_model_expected_keys_for(&counts);
    let allow = sfx_allow_unused_prefixes_for(&counts);
    assert_eq!(
        top_model_key("preprocess_conv.weight"),
        "model_weights/model.model.preprocess_conv.weight"
    );
    assert_eq!(
        top_model_key("transformer.project_in.weight"),
        "model_weights/model.model.transformer.project_in.weight"
    );
    for suffix in [
        "preprocess_conv.weight",
        "postprocess_conv.weight",
        "transformer.project_in.weight",
        "transformer.project_out.weight",
        "transformer.memory_tokens",
        "to_timestep_embed.0.weight",
        "to_cond_embed.0.weight",
        "to_global_embed.2.weight",
        "transformer.global_cond_embedder.0.weight",
    ] {
        let k = top_model_key(suffix);
        assert!(
            !k.contains("model.model/"),
            "slash after model.model in {k}"
        );
        assert!(
            expected.contains(&k),
            "top key {k} not in strict expected set"
        );
    }
    for k in super::sameweights::same_bottleneck_encoder_keys() {
        assert!(
            expected.contains(k),
            "aux key {k} must be in strict expected"
        );
        assert!(
            !allow.iter().any(|p| k.starts_with(p.as_str())),
            "aux key {k} must not be covered by allow_unused"
        );
    }
    Ok(())
}
