//! Validation tests for Qwen3-TTS config structs and speaker/language condition rules.

use serde_json::Value;

use crate::error::Error;

use super::{
    canonical_speaker, codec_condition, Qwen3TtsConfig, SpeechTokenizerConfig, TtsModelType,
    DEFAULT_SPEAKER_LABEL, SPEAKERS,
};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn cv_json() -> Value {
    serde_json::from_str(include_str!("fixtures/customvoice_config.json")).unwrap_or(Value::Null)
}

fn base_json() -> Value {
    serde_json::from_str(include_str!("fixtures/base_config.json")).unwrap_or(Value::Null)
}

fn st_json() -> Value {
    serde_json::from_str(include_str!("fixtures/speech_tokenizer_config.json"))
        .unwrap_or(Value::Null)
}

fn to_bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap_or_default()
}

fn cv_cfg() -> Res<Qwen3TtsConfig> {
    Ok(Qwen3TtsConfig::from_json_bytes(include_bytes!(
        "fixtures/customvoice_config.json"
    ))?)
}

fn expect_val_err(res: crate::error::Result<impl std::fmt::Debug>) {
    assert!(
        matches!(res, Err(Error::Validation { .. })),
        "expected Error::Validation, got {res:?}"
    );
}

#[test]
fn config_customvoice_fixture_parses_geometry_and_dialects() -> Res<()> {
    let c = cv_cfg()?;
    assert_eq!(c.tts_model_type, TtsModelType::CustomVoice);
    assert_eq!(c.tokenizer_type, "qwen3_tts_tokenizer_12hz");
    assert_eq!(c.talker_config.hidden_size, 2048);
    assert_eq!(c.talker_config.num_hidden_layers, 28);
    assert_eq!(c.talker_config.num_code_groups, 16);
    assert_eq!(c.talker_config.vocab_size, 3072);
    assert_eq!(c.talker_config.code_predictor_config.vocab_size, 2048);
    assert_eq!(c.talker_config.code_predictor_config.hidden_size, 1024);
    assert_eq!(c.talker_config.spk_id.get("vivian"), Some(&3065));
    assert_eq!(
        c.talker_config
            .spk_is_dialect
            .get("dylan")
            .and_then(|x| x.as_deref()),
        Some("beijing_dialect")
    );
    assert_eq!(c.talker_config.spk_is_dialect.get("vivian"), Some(&None));
    assert_eq!(c.speaker_encoder_config, None);
    Ok(())
}

#[test]
fn config_base_and_speech_tokenizer_pair_validation() -> Res<()> {
    let b = Qwen3TtsConfig::from_json_bytes(include_bytes!("fixtures/base_config.json"))?;
    let st = SpeechTokenizerConfig::from_json_bytes(include_bytes!(
        "fixtures/speech_tokenizer_config.json"
    ))?;
    assert_eq!(b.tts_model_type, TtsModelType::Base);
    assert_eq!(
        b.speaker_encoder_config.as_ref().map(|s| s.enc_dim),
        Some(2048)
    );
    assert!(b.talker_config.spk_id.is_empty());
    assert_eq!(st.output_sample_rate, 24000);
    assert_eq!(st.decode_upsample_rate, 1920);
    assert_eq!(st.decoder_config.num_quantizers, 16);
    assert_eq!(st.decoder_config.num_semantic_quantizers, 1);
    cv_cfg()?.validate_pair(&st)?;
    b.validate_pair(&st)?;
    Ok(())
}

#[test]
fn config_refuses_bad_tokenizer_type_missing_required_and_bad_json() -> Res<()> {
    let mut v1 = cv_json();
    v1["tokenizer_type"] = Value::String("other_tokenizer".into());
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v1)));

    let mut v2 = cv_json();
    if let Some(obj) = v2.as_object_mut() {
        obj.remove("tts_bos_token_id");
    }
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v2)));

    let mut v3 = cv_json();
    if let Some(obj) = v3["talker_config"].as_object_mut() {
        obj.remove("hidden_size");
    }
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v3)));

    let mut v4 = cv_json();
    if let Some(obj) = v4["talker_config"].as_object_mut() {
        obj.remove("code_predictor_config");
    }
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v4)));

    let mut v5 = cv_json();
    v5["tts_model_type"] = Value::String("not_a_mode".into());
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v5)));

    expect_val_err(Qwen3TtsConfig::from_json_bytes(b"{not valid json"));
    Ok(())
}

#[test]
fn config_refuses_dialect_true_numeric_and_out_of_range_language_id() -> Res<()> {
    let mut v1 = cv_json();
    v1["talker_config"]["spk_is_dialect"]["dylan"] = Value::Bool(true);
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v1)));

    let mut v2 = cv_json();
    v2["talker_config"]["spk_is_dialect"]["dylan"] = Value::from(42);
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v2)));

    let mut v3 = cv_json();
    v3["talker_config"]["codec_language_id"]["russian"] = Value::from(999_999);
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&v3)));
    Ok(())
}

#[test]
fn config_refuses_base_speaker_errors_and_codec_ratio_mismatch() -> Res<()> {
    let mut b1 = base_json();
    if let Some(obj) = b1.as_object_mut() {
        obj.remove("speaker_encoder_config");
    }
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&b1)));

    let mut b2 = base_json();
    b2["speaker_encoder_config"]["enc_dim"] = Value::from(1024);
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&b2)));

    let mut cv1 = cv_json();
    if let Some(obj) = cv1["talker_config"]["spk_id"].as_object_mut() {
        obj.remove("vivian");
    }
    expect_val_err(Qwen3TtsConfig::from_json_bytes(&to_bytes(&cv1)));

    let mut st1 = st_json();
    st1["decoder_config"]["upsample_rates"] = serde_json::json!([8, 5]);
    expect_val_err(SpeechTokenizerConfig::from_json_bytes(&to_bytes(&st1)));

    let mut st2 = st_json();
    st2["output_sample_rate"] = Value::from(16_000);
    expect_val_err(SpeechTokenizerConfig::from_json_bytes(&to_bytes(&st2)));

    let mut cv2 = cv_cfg()?;
    cv2.talker_config.num_code_groups = 15;
    let st_ok = SpeechTokenizerConfig::from_json_bytes(include_bytes!(
        "fixtures/speech_tokenizer_config.json"
    ))?;
    expect_val_err(cv2.validate_pair(&st_ok));
    Ok(())
}

#[test]
fn condition_canonical_speakers_default_label_and_unknown_lists_all_nine() -> Res<()> {
    assert_eq!(canonical_speaker("Vivian (default)")?, "vivian");
    assert_eq!(canonical_speaker(DEFAULT_SPEAKER_LABEL)?, "vivian");
    assert_eq!(canonical_speaker("RYAN")?, "ryan");
    assert_eq!(canonical_speaker("  ERIC  ")?, "eric");
    assert_eq!(canonical_speaker("Ono_Anna")?, "ono_anna");
    assert_eq!(canonical_speaker("Uncle_Fu")?, "uncle_fu");
    assert_eq!(canonical_speaker("VIVIAN (DEFAULT)")?, "vivian");

    let res = canonical_speaker("bob");
    let msg = match &res {
        Err(Error::Validation { message }) => message.as_str(),
        other => return Err(format!("expected Validation error for bob, got {other:?}").into()),
    };
    for s in SPEAKERS {
        assert!(msg.contains(s), "message must list '{s}': {msg}");
    }
    Ok(())
}

#[test]
fn condition_language_aliases_auto_prefix_and_unknown_language() -> Res<()> {
    let t = cv_cfg()?.talker_config;
    let ru = codec_condition(&t, "ru", Some("Vivian"))?;
    assert_eq!(ru.speaker, Some(3065));
    assert_eq!(ru.language, "russian");
    assert_eq!(ru.prefix, vec![2154, 2156, 2069, 2157]);

    let ru_full = codec_condition(&t, "Russian", Some("VIVIAN (default)"))?;
    assert_eq!(ru_full.prefix, ru.prefix);
    let zh = codec_condition(&t, "zh", None)?;
    assert_eq!(zh.prefix, vec![2154, 2156, 2055, 2157]);
    assert_eq!(zh.speaker, None);
    assert_eq!(codec_condition(&t, "Chinese", None)?.prefix, zh.prefix);
    let en = codec_condition(&t, "en", None)?;
    assert_eq!(en.prefix, vec![2154, 2156, 2050, 2157]);

    for auto_hint in ["Auto", "auto", ""] {
        let a = codec_condition(&t, auto_hint, Some("Vivian"))?;
        assert_eq!(
            a.prefix,
            vec![
                t.codec_nothink_id,
                t.codec_think_bos_id,
                t.codec_think_eos_id
            ],
            "{auto_hint}"
        );
        assert_eq!(a.prefix.len(), 3);
    }
    expect_val_err(codec_condition(&t, "klingon", None));
    Ok(())
}

#[test]
fn condition_dialect_override_rules_and_missing_dialect_entry() -> Res<()> {
    let mut t = cv_cfg()?.talker_config;
    let d_auto = codec_condition(&t, "auto", Some("dylan"))?;
    assert_eq!(d_auto.language, "beijing_dialect");
    assert_eq!(d_auto.prefix, vec![2154, 2156, 2074, 2157]);

    let d_zh = codec_condition(&t, "zh", Some("Dylan"))?;
    assert_eq!(d_zh.language, "beijing_dialect");
    assert_eq!(d_zh.prefix, vec![2154, 2156, 2074, 2157]);

    let d_en = codec_condition(&t, "en", Some("dylan"))?;
    assert_eq!(d_en.language, "english");
    assert_eq!(d_en.prefix, vec![2154, 2156, 2050, 2157]);

    let eric_auto = codec_condition(&t, "auto", Some("eric"))?;
    assert_eq!(eric_auto.language, "sichuan_dialect");
    assert_eq!(eric_auto.prefix, vec![2154, 2156, 2062, 2157]);
    let eric_ru = codec_condition(&t, "ru", Some("eric"))?;
    assert_eq!(eric_ru.language, "russian");

    t.spk_is_dialect.remove("vivian");
    expect_val_err(codec_condition(&t, "ru", Some("Vivian")));
    Ok(())
}
