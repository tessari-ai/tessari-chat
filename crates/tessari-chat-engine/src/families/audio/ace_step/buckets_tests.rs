//! Strict 1,664-key AIO bucket mapping, allowlist and weight-norm tracker loader tests.

use std::collections::{BTreeMap, BTreeSet};

use super::keymap::{
    assign_aio_buckets, bucket_expected_counts, bucket_for_key, finish_strict_tracker,
    plan_strict_load, AioBucket,
};
use crate::error::ErrorCategory;
use crate::weights::StrictLoadTracker;

fn enc_layer_suffixes() -> Vec<&'static str> {
    let mut v = vec![
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.down_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
    ];
    for sub in [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    ] {
        v.push(sub);
    }
    assert_eq!(v.len(), 11);
    v
}

pub(crate) fn synthetic_loaded_keys() -> Vec<String> {
    let mut keys = Vec::new();
    for (prefix, _) in [
        ("text_encoders.qwen3_06b.", 0),
        ("text_encoders.qwen3_2b.", 1),
    ] {
        keys.push(format!("{prefix}logit_scale"));
        keys.push(format!("{prefix}transformer.model.embed_tokens.weight"));
        keys.push(format!("{prefix}transformer.model.norm.weight"));
        for l in 0..28 {
            for s in enc_layer_suffixes() {
                keys.push(format!("{prefix}transformer.model.layers.{l}.{s}"));
            }
        }
    }
    keys.push("model.diffusion_model.null_condition_emb".to_string());
    let d = "model.diffusion_model.decoder.";
    for k in [
        "condition_embedder.weight",
        "condition_embedder.bias",
        "norm_out.weight",
        "proj_in.1.weight",
        "proj_in.1.bias",
        "proj_out.1.weight",
        "proj_out.1.bias",
        "scale_shift_table",
    ] {
        keys.push(format!("{d}{k}"));
    }
    for te in ["time_embed", "time_embed_r"] {
        for lin in ["linear_1", "linear_2", "time_proj"] {
            keys.push(format!("{d}{te}.{lin}.weight"));
            keys.push(format!("{d}{te}.{lin}.bias"));
        }
    }
    for l in 0..24 {
        let p = format!("{d}layers.{l}");
        for w in ["self_attn", "cross_attn"] {
            for s in [
                "q_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "o_proj.weight",
                "q_norm.weight",
                "k_norm.weight",
            ] {
                keys.push(format!("{p}.{w}.{s}"));
            }
        }
        for s in [
            "self_attn_norm.weight",
            "cross_attn_norm.weight",
            "mlp_norm.weight",
            "scale_shift_table",
            "mlp.down_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
        ] {
            keys.push(format!("{p}.{s}"));
        }
    }
    let e = "model.diffusion_model.encoder.";
    keys.push(format!("{e}text_projector.weight"));
    for (sub, n_layers) in [("lyric_encoder", 8), ("timbre_encoder", 4)] {
        let p = format!("{e}{sub}");
        keys.push(format!("{p}.embed_tokens.weight"));
        keys.push(format!("{p}.embed_tokens.bias"));
        keys.push(format!("{p}.norm.weight"));
        if sub == "timbre_encoder" {
            keys.push(format!("{p}.special_token"));
        }
        for l in 0..n_layers {
            for s in enc_layer_suffixes() {
                keys.push(format!("{p}.layers.{l}.{s}"));
            }
        }
    }
    let t = "model.diffusion_model.tokenizer.";
    keys.push(format!("{t}audio_acoustic_proj.weight"));
    keys.push(format!("{t}audio_acoustic_proj.bias"));
    keys.push(format!("{t}attention_pooler.embed_tokens.weight"));
    keys.push(format!("{t}attention_pooler.embed_tokens.bias"));
    keys.push(format!("{t}attention_pooler.norm.weight"));
    keys.push(format!("{t}attention_pooler.special_token"));
    for l in 0..2 {
        for s in enc_layer_suffixes() {
            keys.push(format!("{t}attention_pooler.layers.{l}.{s}"));
        }
    }
    for q in ["project_in", "project_out"] {
        keys.push(format!("{t}quantizer.{q}.weight"));
        keys.push(format!("{t}quantizer.{q}.bias"));
    }
    let det = "model.diffusion_model.detokenizer.";
    for k in [
        "embed_tokens.weight",
        "embed_tokens.bias",
        "special_tokens",
        "norm.weight",
        "proj_out.weight",
        "proj_out.bias",
    ] {
        keys.push(format!("{det}{k}"));
    }
    for l in 0..2 {
        for s in enc_layer_suffixes() {
            keys.push(format!("{det}layers.{l}.{s}"));
        }
    }
    keys.push("vae.decoder.layers.0.parametrizations.weight.original0".to_string());
    keys.push("vae.decoder.layers.0.parametrizations.weight.original1".to_string());
    keys.push("vae.decoder.layers.0.bias".to_string());
    for b in 1..=5 {
        keys.push(format!("vae.decoder.layers.{b}.layers.0.alpha"));
        keys.push(format!("vae.decoder.layers.{b}.layers.0.beta"));
        for sub in [
            "parametrizations.weight.original0",
            "parametrizations.weight.original1",
            "bias",
        ] {
            keys.push(format!("vae.decoder.layers.{b}.layers.1.{sub}"));
        }
        for r in 0..3 {
            let base = format!("vae.decoder.layers.{b}.layers.{}", 2 + r);
            keys.push(format!("{base}.layers.0.alpha"));
            keys.push(format!("{base}.layers.0.beta"));
            keys.push(format!("{base}.layers.2.alpha"));
            keys.push(format!("{base}.layers.2.beta"));
            for li in [1, 3] {
                for sub in [
                    "parametrizations.weight.original0",
                    "parametrizations.weight.original1",
                    "bias",
                ] {
                    keys.push(format!("{base}.layers.{li}.{sub}"));
                }
            }
        }
    }
    keys.push("vae.decoder.layers.6.alpha".to_string());
    keys.push("vae.decoder.layers.6.beta".to_string());
    keys.push("vae.decoder.layers.7.parametrizations.weight.original0".to_string());
    keys.push("vae.decoder.layers.7.parametrizations.weight.original1".to_string());
    assert_eq!(
        keys.len(),
        1481,
        "independent synthetic generator must enumerate 1,481 loaded keys"
    );
    keys
}

pub(crate) fn full_synthetic_source() -> Vec<String> {
    let mut all = synthetic_loaded_keys();
    all.extend(vae_encoder_allowlist_fixture_expected());
    all.sort();
    assert_eq!(all.len(), 1664);
    let set: BTreeSet<String> = all.iter().cloned().collect();
    assert_eq!(set.len(), 1664, "no duplicate names in synthetic source");
    all
}

fn vae_encoder_allowlist_fixture_expected() -> Vec<String> {
    serde_json::from_str(include_str!("fixtures/vae_encoder_allowlist.json")).unwrap()
}

fn tracker_for_plan(plan: &super::keymap::AioStrictPlan, omit: Option<&str>) -> StrictLoadTracker {
    let mut tr = plan.new_tracker();
    for k in &plan.expected_loaded {
        if Some(k.as_str()) != omit {
            tr.record_loaded(k).unwrap();
        }
    }
    tr
}

#[test]
fn ace_step_keymap_synthetic_1664_partition_and_bucket_counts() {
    let keys = full_synthetic_source();
    let map = assign_aio_buckets(&keys).unwrap();
    assert_eq!(map.len(), 1664);
    let mut counts: BTreeMap<AioBucket, usize> = BTreeMap::new();
    for (k, b) in &map {
        *counts.entry(*b).or_insert(0) += 1;
        assert_eq!(bucket_for_key(k), Some(*b));
    }
    for (b, n) in bucket_expected_counts() {
        assert_eq!(
            counts.get(&b).copied(),
            Some(n),
            "bucket {b:?} count mismatch"
        );
    }
}

#[test]
fn ace_step_keymap_strict_plan_tracker_and_allowlist_exact() {
    let keys = full_synthetic_source();
    let plan = plan_strict_load(&keys).unwrap();
    assert_eq!(plan.expected_loaded.len(), 1481);
    assert_eq!(plan.allowlist_vae_encoder.len(), 183);
    assert_eq!(plan.source_keys.len(), 1664);
    let tr = tracker_for_plan(&plan, None);
    assert_eq!(tr.loaded_count(), 1481);
    finish_strict_tracker(&plan, &tr, &["vae.encoder."]).unwrap();
}

#[test]
fn ace_step_keymap_missing_one_loaded_key_refused() {
    let keys = full_synthetic_source();
    let plan = plan_strict_load(&keys).unwrap();
    let ok_tr = tracker_for_plan(&plan, None);
    finish_strict_tracker(&plan, &ok_tr, &["vae.encoder."]).unwrap();
    let omit = "model.diffusion_model.null_condition_emb";
    let bad_tr = tracker_for_plan(&plan, Some(omit));
    let err = finish_strict_tracker(&plan, &bad_tr, &["vae.encoder."]).unwrap_err();
    assert_eq!(err.code(), "weights_invalid");
    assert!(err.to_string().contains("missing"));
}

#[test]
fn ace_step_keymap_orphan_and_unallowlisted_encoder_refused() {
    let keys = full_synthetic_source();
    let plan = plan_strict_load(&keys).unwrap();
    let tr = tracker_for_plan(&plan, None);
    finish_strict_tracker(&plan, &tr, &["vae.encoder."]).unwrap();
    let err_no_allow = finish_strict_tracker(&plan, &tr, &[]).unwrap_err();
    assert_eq!(err_no_allow.code(), "weights_invalid");
    let mut orphan_src = keys.clone();
    orphan_src.push("orphan.unknown.tensor".to_string());
    let err_orphan = plan_strict_load(&orphan_src).unwrap_err();
    assert_eq!(err_orphan.category(), ErrorCategory::Validation);
}
