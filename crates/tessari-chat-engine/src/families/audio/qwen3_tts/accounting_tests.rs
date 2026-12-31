//! Key-set formula tests and real-GGUF StrictLoadTracker accounting tests (header only).

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::error::Error;
use crate::weights::gguf::PackedGguf;
use crate::weights::StrictLoadTracker;

use super::{
    codec_decoder_expected_keys, codec_decoder_for_config, ecapa_expected_keys,
    qwen_allow_unused_prefixes, talker_predictor_expected_keys, talker_predictor_for_config,
    Qwen3TtsConfig, SpeechTokenizerConfig,
};

type TestRes<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn models_cache_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence/models_cache")
}

fn allow_refs(allow: &[String]) -> Vec<&str> {
    allow.iter().map(String::as_str).collect()
}

fn verify_strict_and_injections(
    expected: &BTreeSet<String>,
    source: &BTreeSet<String>,
    allow: &[String],
) -> TestRes<()> {
    let mut ok = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in expected {
        ok.record_loaded(k)?;
    }
    ok.finish(&allow_refs(allow))?;

    let omit_key = expected.iter().next().ok_or("expected must not be empty")?;
    let mut miss = StrictLoadTracker::new(expected.clone(), source.clone());
    for k in expected {
        if k != omit_key {
            miss.record_loaded(k)?;
        }
    }
    match miss.finish(&allow_refs(allow)) {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(
                detail.contains("missing"),
                "expected missing detail, got {detail}"
            );
        }
        other => return Err(format!("expected missing-key WeightsInvalid, got {other:?}").into()),
    }

    let mut bad_source = source.clone();
    bad_source.insert("__injected_orphan_outside_allow__/w".to_string());
    let mut orph = StrictLoadTracker::new(expected.clone(), bad_source);
    for k in expected {
        orph.record_loaded(k)?;
    }
    match orph.finish(&allow_refs(allow)) {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(
                detail.contains("unused"),
                "expected unused detail, got {detail}"
            );
        }
        other => return Err(format!("expected unused-key WeightsInvalid, got {other:?}").into()),
    }
    Ok(())
}

#[test]
fn keymap_talker_predictor_404_base_480_and_spot_indices() {
    let cv = talker_predictor_expected_keys(28, 5, 16, false, true);
    let base = talker_predictor_expected_keys(28, 5, 16, true, true);
    assert_eq!(cv.len(), 404);
    assert_eq!(base.len(), 480);
    assert_eq!(ecapa_expected_keys().len(), 76);
    assert_eq!(base.difference(&cv).count(), 76);
    assert!(base
        .difference(&cv)
        .all(|k| k.starts_with("model_weights/speaker_encoder.")));

    assert!(cv.contains("model_weights/talker.model.codec_embedding.weight"));
    assert!(cv.contains("model_weights/talker.model.layers.27.mlp.down_proj.weight"));
    assert!(!cv.contains("model_weights/talker.model.layers.28.mlp.down_proj.weight"));
    assert!(
        cv.contains("model_weights/talker.code_predictor.model.layers.4.self_attn.q_norm.weight")
    );
    assert!(
        !cv.contains("model_weights/talker.code_predictor.model.layers.5.self_attn.q_norm.weight")
    );
    assert!(cv.contains("model_weights/talker.code_predictor.model.codec_embedding.14.weight"));
    assert!(!cv.contains("model_weights/talker.code_predictor.model.codec_embedding.15.weight"));
    assert!(cv.contains("model_weights/talker.code_predictor.lm_head.14.weight"));
    assert!(!cv.contains("model_weights/talker.code_predictor.lm_head.15.weight"));
}

#[test]
fn keymap_tiny_dims_48_and_non_masking_allowlists() {
    let tiny = talker_predictor_expected_keys(2, 1, 3, false, true);
    assert_eq!(
        tiny.len(),
        48,
        "11 base (with proj) + 4 group tables + 22 talker + 11 cp = 48"
    );
    let no_proj = talker_predictor_expected_keys(2, 1, 3, false, false);
    assert_eq!(no_proj.len(), 46);
    assert!(!no_proj.contains("model_weights/talker.code_predictor.small_to_mtp_projection.weight"));
    assert!(!no_proj.contains("model_weights/talker.code_predictor.small_to_mtp_projection.bias"));

    let cv_al = qwen_allow_unused_prefixes(false);
    let b_al = qwen_allow_unused_prefixes(true);
    assert_eq!(cv_al.len(), 4);
    assert_eq!(b_al.len(), 3);
    assert!(!b_al.iter().any(|p| p == "model_weights/speaker_encoder."));
    assert!(cv_al.iter().any(|p| p == "model_weights/speaker_encoder."));

    let cv_full = talker_predictor_expected_keys(28, 5, 16, false, true);
    for p in &cv_al {
        assert!(
            !cv_full.iter().any(|e| e.starts_with(p)),
            "allow prefix {p} must not mask expected key"
        );
    }
}

#[test]
fn keymap_ecapa_and_codec_269_exact_formulas() {
    let ec = ecapa_expected_keys();
    assert_eq!(ec.len(), 76);
    assert!(ec.contains("model_weights/speaker_encoder.blocks.3.res2net_block.blocks.6.conv.bias"));
    assert!(
        !ec.contains("model_weights/speaker_encoder.blocks.3.res2net_block.blocks.7.conv.weight")
    );
    assert!(ec.contains("model_weights/speaker_encoder.asp.tdnn.conv.bias"));

    let cd = codec_decoder_expected_keys(2, 4, 1, 16, 8);
    assert_eq!(cd.len(), 269);
    let st = "speech_tokenizer_weights";
    assert!(cd.contains(&format!(
        "{st}/decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"
    )));
    assert!(cd.contains(&format!(
        "{st}/decoder.quantizer.rvq_rest.vq.layers.14._codebook.cluster_usage"
    )));
    assert!(!cd.contains(&format!(
        "{st}/decoder.quantizer.rvq_rest.vq.layers.15._codebook.cluster_usage"
    )));
    assert!(cd.contains(&format!(
        "{st}/decoder.pre_transformer.layers.7.self_attn_layer_scale.scale"
    )));
    assert!(!cd.contains(&format!(
        "{st}/decoder.pre_transformer.layers.8.self_attn_layer_scale.scale"
    )));
    assert!(cd.contains(&format!("{st}/decoder.upsample.1.1.gamma")));
    assert!(!cd.contains(&format!("{st}/decoder.upsample.2.1.gamma")));
    assert!(cd.contains(&format!("{st}/decoder.decoder.4.block.4.conv2.conv.bias")));
    assert!(!cd.contains(&format!("{st}/decoder.decoder.4.block.5.conv1.conv.weight")));
    assert!(cd.contains(&format!("{st}/decoder.decoder.5.alpha")));
    assert!(cd.contains(&format!("{st}/decoder.decoder.6.conv.bias")));
    assert!(!cd.contains(&format!("{st}/decoder.decoder.7.conv.weight")));
}

#[test]
fn strict_load_tracker_fault_injection_with_qwen_keymap_sets() {
    let expected = talker_predictor_expected_keys(2, 1, 3, false, true);
    assert_eq!(
        expected.len(),
        48,
        "builder must produce non-empty exact expected set"
    );
    let allow = qwen_allow_unused_prefixes(false);
    let mut source = expected.clone();
    for p in &allow {
        source.insert(format!("{p}__synthetic_unused"));
    }
    assert!(verify_strict_and_injections(&expected, &source, &allow).is_ok());
}

#[test]
#[ignore = "read-only CustomVoice real GGUF header strict accounting (GOAL-021 C08)"]
fn header_accounting_customvoice_gguf() -> TestRes<()> {
    let path = models_cache_dir().join("qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf");
    let packed = PackedGguf::open(&path)?;
    let cfg = Qwen3TtsConfig::from_json_bytes(packed.sidecar("config.json")?)?;
    let st =
        SpeechTokenizerConfig::from_json_bytes(packed.sidecar("speech_tokenizer/config.json")?)?;
    let mut expected = talker_predictor_for_config(&cfg);
    expected.extend(codec_decoder_for_config(&st));
    let source: BTreeSet<String> = packed.directory().keys().into_iter().collect();
    let allow = qwen_allow_unused_prefixes(false);
    assert_eq!(expected.len(), 673);
    assert_eq!(source.len(), 900);
    assert_eq!(source.difference(&expected).count(), 227);
    for k in source.difference(&expected) {
        assert!(
            allow.iter().any(|p| k.starts_with(p)),
            "unloaded key {k} outside allowlist"
        );
    }
    for p in &allow {
        assert!(
            !expected.iter().any(|e| e.starts_with(p)),
            "allow prefix masks expected: {p}"
        );
    }
    verify_strict_and_injections(&expected, &source, &allow)
}

#[test]
#[ignore = "read-only Base real GGUF header strict accounting (GOAL-021 C08)"]
fn header_accounting_base_gguf() -> TestRes<()> {
    let path = models_cache_dir().join("qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf");
    let packed = PackedGguf::open(&path)?;
    let cfg = Qwen3TtsConfig::from_json_bytes(packed.sidecar("config.json")?)?;
    let st =
        SpeechTokenizerConfig::from_json_bytes(packed.sidecar("speech_tokenizer/config.json")?)?;
    let mut expected = talker_predictor_for_config(&cfg);
    expected.extend(codec_decoder_for_config(&st));
    let source: BTreeSet<String> = packed.directory().keys().into_iter().collect();
    let allow = qwen_allow_unused_prefixes(true);
    assert_eq!(expected.len(), 749);
    assert_eq!(source.len(), 976);
    assert_eq!(source.difference(&expected).count(), 227);
    for k in source.difference(&expected) {
        assert!(
            allow.iter().any(|p| k.starts_with(p)),
            "unloaded key {k} outside allowlist"
        );
    }
    verify_strict_and_injections(&expected, &source, &allow)
}
