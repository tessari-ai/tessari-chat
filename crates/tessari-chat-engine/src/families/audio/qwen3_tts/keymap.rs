//! Expected key-set builders and non-masking allowlists for Qwen3-TTS strict GGUF load.

use std::collections::BTreeSet;

use super::{Qwen3TtsConfig, SpeechTokenizerConfig};

const QWEN3_LAYER_SUFFIXES: [&str; 11] = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

const CODEC_LAYER_SUFFIXES: [&str; 11] = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "self_attn_layer_scale.scale",
    "mlp_layer_scale.scale",
];

const UPSAMPLE_SUFFIXES: [&str; 11] = [
    "0.conv.weight",
    "0.conv.bias",
    "1.dwconv.conv.weight",
    "1.dwconv.conv.bias",
    "1.norm.weight",
    "1.norm.bias",
    "1.pwconv1.weight",
    "1.pwconv1.bias",
    "1.pwconv2.weight",
    "1.pwconv2.bias",
    "1.gamma",
];

fn insert_suffixes(out: &mut BTreeSet<String>, prefix: &str, suffixes: &[&str]) {
    for s in suffixes {
        out.insert(format!("{prefix}.{s}"));
    }
}

fn insert_pair(out: &mut BTreeSet<String>, base: &str) {
    out.insert(format!("{base}.weight"));
    out.insert(format!("{base}.bias"));
}

/// Expected talker + code predictor (+ optional ECAPA) full logical GGUF keys.
pub fn talker_predictor_expected_keys(
    talker_layers: usize,
    cp_layers: usize,
    code_groups: usize,
    include_speaker_encoder: bool,
    include_small_to_mtp: bool,
) -> BTreeSet<String> {
    let mw = "model_weights";
    let mut out = BTreeSet::new();
    for k in [
        "talker.model.codec_embedding.weight",
        "talker.model.text_embedding.weight",
        "talker.model.norm.weight",
        "talker.codec_head.weight",
        "talker.text_projection.linear_fc1.weight",
        "talker.text_projection.linear_fc1.bias",
        "talker.text_projection.linear_fc2.weight",
        "talker.text_projection.linear_fc2.bias",
        "talker.code_predictor.model.norm.weight",
    ] {
        out.insert(format!("{mw}/{k}"));
    }
    if include_small_to_mtp {
        insert_pair(
            &mut out,
            &format!("{mw}/talker.code_predictor.small_to_mtp_projection"),
        );
    }
    for g in 0..code_groups.saturating_sub(1) {
        out.insert(format!(
            "{mw}/talker.code_predictor.model.codec_embedding.{g}.weight"
        ));
        out.insert(format!("{mw}/talker.code_predictor.lm_head.{g}.weight"));
    }
    for l in 0..talker_layers {
        insert_suffixes(
            &mut out,
            &format!("{mw}/talker.model.layers.{l}"),
            &QWEN3_LAYER_SUFFIXES,
        );
    }
    for l in 0..cp_layers {
        insert_suffixes(
            &mut out,
            &format!("{mw}/talker.code_predictor.model.layers.{l}"),
            &QWEN3_LAYER_SUFFIXES,
        );
    }
    if include_speaker_encoder {
        out.extend(ecapa_expected_keys());
    }
    out
}

/// Expected talker/predictor (+ Base speaker encoder) keys from root model config.
pub fn talker_predictor_for_config(cfg: &Qwen3TtsConfig) -> BTreeSet<String> {
    talker_predictor_expected_keys(
        cfg.talker_config.num_hidden_layers,
        cfg.talker_config.code_predictor_config.num_hidden_layers,
        cfg.talker_config.num_code_groups,
        cfg.tts_model_type == super::TtsModelType::Base,
        cfg.talker_config.code_predictor_config.hidden_size != cfg.talker_config.hidden_size,
    )
}

/// Expected ECAPA speaker encoder (`speaker_encoder.*`) full logical keys (76 keys).
pub fn ecapa_expected_keys() -> BTreeSet<String> {
    let p = "model_weights/speaker_encoder";
    let mut out = BTreeSet::new();
    insert_pair(&mut out, &format!("{p}.blocks.0.conv"));
    for i in 1..4usize {
        let b = format!("{p}.blocks.{i}");
        insert_pair(&mut out, &format!("{b}.tdnn1.conv"));
        for j in 0..7usize {
            insert_pair(&mut out, &format!("{b}.res2net_block.blocks.{j}.conv"));
        }
        insert_pair(&mut out, &format!("{b}.tdnn2.conv"));
        insert_pair(&mut out, &format!("{b}.se_block.conv1"));
        insert_pair(&mut out, &format!("{b}.se_block.conv2"));
    }
    insert_pair(&mut out, &format!("{p}.mfa.conv"));
    for pre in ["asp.tdnn.conv", "asp.conv", "fc"] {
        insert_pair(&mut out, &format!("{p}.{pre}"));
    }
    out
}

/// Expected 12 Hz codec decoder (`speech_tokenizer_weights/`) keys for decoder geometry.
pub fn codec_decoder_expected_keys(
    upsampling_ratios_len: usize,
    upsample_rates_len: usize,
    num_semantic: usize,
    num_quantizers: usize,
    pre_transformer_layers: usize,
) -> BTreeSet<String> {
    let st = "speech_tokenizer_weights";
    let mut out = BTreeSet::new();
    out.insert(format!(
        "{st}/decoder.quantizer.rvq_first.output_proj.weight"
    ));
    out.insert(format!(
        "{st}/decoder.quantizer.rvq_rest.output_proj.weight"
    ));
    insert_pair(&mut out, &format!("{st}/decoder.pre_conv.conv"));
    insert_pair(
        &mut out,
        &format!("{st}/decoder.pre_transformer.input_proj"),
    );
    out.insert(format!("{st}/decoder.pre_transformer.norm.weight"));
    insert_pair(
        &mut out,
        &format!("{st}/decoder.pre_transformer.output_proj"),
    );

    for i in 0..num_semantic {
        let p = format!("{st}/decoder.quantizer.rvq_first.vq.layers.{i}._codebook");
        out.insert(format!("{p}.cluster_usage"));
        out.insert(format!("{p}.embedding_sum"));
    }
    for i in 0..num_quantizers.saturating_sub(num_semantic) {
        let p = format!("{st}/decoder.quantizer.rvq_rest.vq.layers.{i}._codebook");
        out.insert(format!("{p}.cluster_usage"));
        out.insert(format!("{p}.embedding_sum"));
    }
    for l in 0..pre_transformer_layers {
        insert_suffixes(
            &mut out,
            &format!("{st}/decoder.pre_transformer.layers.{l}"),
            &CODEC_LAYER_SUFFIXES,
        );
    }
    for i in 0..upsampling_ratios_len {
        insert_suffixes(
            &mut out,
            &format!("{st}/decoder.upsample.{i}"),
            &UPSAMPLE_SUFFIXES,
        );
    }
    insert_pair(&mut out, &format!("{st}/decoder.decoder.0.conv"));
    for i in 0..upsample_rates_len {
        let p = format!("{st}/decoder.decoder.{}.block", i.saturating_add(1));
        out.insert(format!("{p}.0.alpha"));
        out.insert(format!("{p}.0.beta"));
        insert_pair(&mut out, &format!("{p}.1.conv"));
        for u in 2..5usize {
            let up = format!("{p}.{u}");
            out.insert(format!("{up}.act1.alpha"));
            out.insert(format!("{up}.act1.beta"));
            out.insert(format!("{up}.act2.alpha"));
            out.insert(format!("{up}.act2.beta"));
            insert_pair(&mut out, &format!("{up}.conv1.conv"));
            insert_pair(&mut out, &format!("{up}.conv2.conv"));
        }
    }
    let fi = upsample_rates_len.saturating_add(1);
    out.insert(format!("{st}/decoder.decoder.{fi}.alpha"));
    out.insert(format!("{st}/decoder.decoder.{fi}.beta"));
    insert_pair(
        &mut out,
        &format!("{st}/decoder.decoder.{}.conv", fi.saturating_add(1)),
    );
    out
}

/// Expected 12 Hz codec decoder keys from speech tokenizer config.
pub fn codec_decoder_for_config(st: &SpeechTokenizerConfig) -> BTreeSet<String> {
    codec_decoder_expected_keys(
        st.decoder_config.upsampling_ratios.len(),
        st.decoder_config.upsample_rates.len(),
        st.decoder_config.num_semantic_quantizers,
        st.decoder_config.num_quantizers,
        st.decoder_config.num_hidden_layers,
    )
}

/// Non-masking allowlist prefixes for unused source tensors (empty overlap with expected).
pub fn qwen_allow_unused_prefixes(has_speaker_encoder: bool) -> Vec<String> {
    let mut v = Vec::with_capacity(4);
    if !has_speaker_encoder {
        v.push("model_weights/speaker_encoder.".to_string());
    }
    v.push("speech_tokenizer_weights/encoder.".to_string());
    v.push("speech_tokenizer_weights/decoder.quantizer.rvq_first.input_proj.weight".to_string());
    v.push("speech_tokenizer_weights/decoder.quantizer.rvq_rest.input_proj.weight".to_string());
    v
}
