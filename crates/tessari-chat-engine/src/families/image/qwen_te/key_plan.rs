//! Strict TE key accounting plan (1254 loaded keys + explicit 4-key unused allowlist).

use std::collections::BTreeSet;

use crate::error::{Error, Result};

/// Allow prefixes covering ONLY `lm_head.*` (3 tensors) and `model.norm.weight` (1 tensor).
pub(crate) const TE_UNUSED_ALLOW_PREFIXES: &[&str] = &["lm_head.", "model.norm.weight"];
/// Key prefix of the vision tower tensors (run iff `has_vision` is true for the call).
pub(crate) const TE_VISUAL_KEY_PREFIX: &str = "model.visual.";

/// Exact set of 4 TE source tensors never loaded into compute (unused LM head and final norm).
pub(crate) fn te_unused_exact_keys() -> BTreeSet<String> {
    [
        "lm_head.comfy_quant".to_string(),
        "lm_head.weight".to_string(),
        "lm_head.weight_scale".to_string(),
        "model.norm.weight".to_string(),
    ]
    .into_iter()
    .collect()
}

/// Build expected loaded key set = `all_keys - exact_4_unused`, verifying `all_keys - expected` equals exact 4.
pub(crate) fn te_expected_loaded_keys(all_keys: &BTreeSet<String>) -> Result<BTreeSet<String>> {
    let exact4 = te_unused_exact_keys();
    for k in &exact4 {
        if !all_keys.contains(k) {
            return Err(Error::WeightsInvalid {
                detail: format!("expected unused TE key missing from source: {k}"),
            });
        }
    }
    let loaded: BTreeSet<String> = all_keys.difference(&exact4).cloned().collect();
    Ok(loaded)
}

/// Expected loaded key set for one call: full 1254 when vision runs, non-visual 903 for T2I (`!has_vision`).
///
/// Keeps base exact-4 validation on every call so a malformed checkpoint schema is refused in both modes.
pub(crate) fn te_call_expected_keys(
    all_keys: &BTreeSet<String>,
    has_vision: bool,
) -> Result<BTreeSet<String>> {
    let base_expected = te_expected_loaded_keys(all_keys)?;
    if has_vision {
        return Ok(base_expected);
    }
    Ok(base_expected
        .into_iter()
        .filter(|k| !k.starts_with(TE_VISUAL_KEY_PREFIX))
        .collect())
}

/// Allow-unused prefixes for one call: base prefixes plus vision prefix only when vision is not run.
pub(crate) fn te_call_allow_unused_prefixes(has_vision: bool) -> Vec<&'static str> {
    let mut prefixes = TE_UNUSED_ALLOW_PREFIXES.to_vec();
    if !has_vision {
        prefixes.push(TE_VISUAL_KEY_PREFIX);
    }
    prefixes
}

/// Exact 25 source tensor keys belonging to text layer `layer_index` (7 linears x 3 tensors + 4 norms).
pub(crate) fn layer_source_keys(
    source: &crate::weights::safetensors::SafetensorsSource,
    layer_index: usize,
) -> Result<Vec<String>> {
    let stems = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];
    let mut out = Vec::with_capacity(25);
    for stem in stems {
        let prefix = format!("model.layers.{layer_index}.{stem}");
        let ws = format!("{prefix}.weight_scale");
        let sw = format!("{prefix}.scale_weight");
        let scale_key = if source.contains(&ws) {
            ws
        } else if source.contains(&sw) {
            sw
        } else {
            return Err(Error::WeightsInvalid {
                detail: format!("missing weight_scale/scale_weight for {prefix}"),
            });
        };
        out.push(format!("{prefix}.weight"));
        out.push(scale_key);
        out.push(format!("{prefix}.comfy_quant"));
    }
    for n in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    ] {
        out.push(format!("model.layers.{layer_index}.{n}"));
    }
    if out.len() != 25 {
        return Err(Error::validation(
            "layer key list must contain exactly 25 keys",
        ));
    }
    Ok(out)
}
