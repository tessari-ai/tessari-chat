//! Expected key-set builders and allowlists for Stable Audio 3 Small SFX strict load.

use std::collections::BTreeSet;

use crate::error::{Error, Result};

use super::config::{StableAudioConfig, T5GemmaConfig};

const SFX_DIT_LAYER_SUFFIXES: [&str; 21] = [
    "pre_norm.gamma",
    "cross_attend_norm.gamma",
    "ff_norm.gamma",
    "self_attn.to_qkv.weight",
    "self_attn.to_out.weight",
    "self_attn.q_norm.gamma",
    "self_attn.k_norm.gamma",
    "cross_attn.to_q.weight",
    "cross_attn.to_kv.weight",
    "cross_attn.to_out.weight",
    "cross_attn.q_norm.gamma",
    "cross_attn.k_norm.gamma",
    "to_scale_shift_gate",
    "to_local_embed.0.weight",
    "to_local_embed.0.bias",
    "to_local_embed.2.weight",
    "to_local_embed.2.bias",
    "ff.ff.0.proj.weight",
    "ff.ff.0.proj.bias",
    "ff.ff.2.weight",
    "ff.ff.2.bias",
];

const SFX_SAME_TF_SUFFIXES: [&str; 18] = [
    "pre_norm.alpha",
    "pre_norm.beta",
    "pre_norm.gamma",
    "ff_norm.alpha",
    "ff_norm.beta",
    "ff_norm.gamma",
    "self_attn.to_qkv.weight",
    "self_attn.to_out.weight",
    "self_attn.q_norm.alpha",
    "self_attn.q_norm.beta",
    "self_attn.q_norm.gamma",
    "self_attn.k_norm.alpha",
    "self_attn.k_norm.beta",
    "self_attn.k_norm.gamma",
    "ff.ff.0.proj.weight",
    "ff.ff.0.proj.bias",
    "ff.ff.2.weight",
    "ff.ff.2.bias",
];

const SFX_T5_LAYER_SUFFIXES: [&str; 11] = [
    "pre_self_attn_layernorm.weight",
    "post_self_attn_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

fn insert_suffixes(out: &mut BTreeSet<String>, prefix: &str, suffixes: &[&str]) {
    for s in suffixes {
        out.insert(format!("{prefix}.{s}"));
    }
}

/// Depth counts governing SFX model and T5 encoder strict expected-key sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SfxKeyCounts {
    pub dit_depth: usize,
    pub t5_layers: usize,
    pub same_dec_depth: usize,
}

impl Default for SfxKeyCounts {
    fn default() -> Self {
        Self {
            dit_depth: 20,
            t5_layers: 12,
            same_dec_depth: 6,
        }
    }
}

impl SfxKeyCounts {
    pub fn from_configs(sa_cfg: &StableAudioConfig, t5_cfg: &T5GemmaConfig) -> Result<Self> {
        let same_dec_depth = sa_cfg
            .same_decoder_transformer_depths
            .first()
            .copied()
            .ok_or_else(|| {
                Error::validation("same decoder transformer_depths must be non-empty")
            })?;
        Ok(Self {
            dit_depth: sa_cfg.depth,
            t5_layers: t5_cfg.num_hidden_layers,
            same_dec_depth,
        })
    }
}

pub fn sfx_model_expected_keys_for(counts: &SfxKeyCounts) -> BTreeSet<String> {
    let mw = "model_weights";
    let mut out = BTreeSet::new();
    for k in [
        "model.model.transformer.project_in.weight",
        "model.model.transformer.project_out.weight",
        "model.model.preprocess_conv.weight",
        "model.model.postprocess_conv.weight",
        "model.model.transformer.memory_tokens",
        "conditioner.conditioners.prompt.padding_embedding",
        "conditioner.conditioners.seconds_total.embedder.embedding.1.weight",
        "conditioner.conditioners.seconds_total.embedder.embedding.1.bias",
        "pretransform.model.bottleneck.bias",
        "pretransform.model.bottleneck.running_std",
        "pretransform.model.bottleneck.scaling_factor",
        "pretransform.model.decoder.layers.1.weight",
        "pretransform.model.decoder.layers.1.bias",
        "pretransform.model.decoder.layers.3.mapping.weight_v",
        "pretransform.model.decoder.layers.3.mapping.weight_g",
        "pretransform.model.decoder.layers.3.mapping.bias",
        "pretransform.model.decoder.layers.3.new_tokens",
    ] {
        out.insert(format!("{mw}/{k}"));
    }
    let embed_sets: [(&str, &[&str]); 4] = [
        (
            "model.model.to_timestep_embed",
            &["0.weight", "0.bias", "2.weight", "2.bias"],
        ),
        ("model.model.to_cond_embed", &["0.weight", "2.weight"]),
        ("model.model.to_global_embed", &["0.weight", "2.weight"]),
        (
            "model.model.transformer.global_cond_embedder",
            &["0.weight", "0.bias", "2.weight", "2.bias"],
        ),
    ];
    for (pre, sufs) in embed_sets {
        insert_suffixes(&mut out, &format!("{mw}/{pre}"), sufs);
    }
    for l in 0..counts.dit_depth {
        insert_suffixes(
            &mut out,
            &format!("{mw}/model.model.transformer.layers.{l}"),
            &SFX_DIT_LAYER_SUFFIXES,
        );
    }
    for l in 0..counts.same_dec_depth {
        insert_suffixes(
            &mut out,
            &format!("{mw}/pretransform.model.decoder.layers.3.transformers.{l}"),
            &SFX_SAME_TF_SUFFIXES,
        );
    }
    out
}

pub fn sfx_t5_expected_keys_for(counts: &SfxKeyCounts) -> BTreeSet<String> {
    let t5 = "t5_weights/model.encoder";
    let mut out = BTreeSet::new();
    out.insert(format!("{t5}.embed_tokens.weight"));
    out.insert(format!("{t5}.norm.weight"));
    for l in 0..counts.t5_layers {
        insert_suffixes(
            &mut out,
            &format!("{t5}.layers.{l}"),
            &SFX_T5_LAYER_SUFFIXES,
        );
    }
    out
}

pub fn sfx_allow_unused_prefixes_for(counts: &SfxKeyCounts) -> Vec<String> {
    let mut v = Vec::with_capacity(counts.same_dec_depth.saturating_add(3));
    for l in 0..counts.same_dec_depth {
        v.push(format!(
            "model_weights/pretransform.model.decoder.layers.3.transformers.{l}.rope.inv_freq"
        ));
    }
    v.push("model_weights/model.model.transformer.rotary_pos_emb.inv_freq".to_string());
    v.push("model_weights/pretransform.model.encoder.".to_string());
    v.push("t5_weights/model.decoder.".to_string());
    v
}

/// Expected `model_weights/` keys on default Small geometry (557 keys).
pub fn sfx_model_expected_keys() -> BTreeSet<String> {
    sfx_model_expected_keys_for(&SfxKeyCounts::default())
}

/// Expected `t5_weights/model.encoder` keys on default 12-layer geometry (134 keys).
pub fn sfx_t5_expected_keys() -> BTreeSet<String> {
    sfx_t5_expected_keys_for(&SfxKeyCounts::default())
}

/// Allowlist covering unused source keys on default geometry (333 source keys, 9 entries).
pub fn sfx_allow_unused_prefixes() -> Vec<String> {
    sfx_allow_unused_prefixes_for(&SfxKeyCounts::default())
}
