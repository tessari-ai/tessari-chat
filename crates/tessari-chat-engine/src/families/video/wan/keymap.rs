//! Strict GGUF T2V key inventory (`40*27 + 15 = 1095`) and header preflight.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Error, Result};

use super::config::WanDitConfig;

pub(crate) fn normalize_gguf_key_name(k: &str) -> String {
    if let Some(s) = k.strip_prefix("model.diffusion_model.") {
        s.to_string()
    } else if let Some(s) = k.strip_prefix("diffusion_model.") {
        s.to_string()
    } else {
        k.to_string()
    }
}

pub(crate) fn expected_gguf_logical_shapes(cfg: &WanDitConfig) -> BTreeMap<String, Vec<usize>> {
    let mut map = BTreeMap::new();
    let d = cfg.dim;
    let patch_prod = cfg.patch_size.iter().product::<usize>();
    map.insert(
        "patch_embedding.weight".to_string(),
        vec![
            d,
            cfg.in_dim,
            cfg.patch_size[0],
            cfg.patch_size[1],
            cfg.patch_size[2],
        ],
    );
    map.insert("patch_embedding.bias".to_string(), vec![d]);
    for prefix in [
        "text_embedding.0",
        "text_embedding.2",
        "time_embedding.0",
        "time_embedding.2",
        "time_projection.1",
        "head.head",
    ] {
        let (i_c, o_c) = match prefix {
            "text_embedding.0" => (cfg.text_dim, d),
            "time_embedding.0" => (cfg.freq_dim, d),
            "time_projection.1" => (d, d * 6),
            "head.head" => (d, cfg.out_dim * patch_prod),
            _ => (d, d),
        };
        map.insert(format!("{prefix}.weight"), vec![o_c, i_c]);
        map.insert(format!("{prefix}.bias"), vec![o_c]);
    }
    map.insert("head.modulation".to_string(), vec![1, 2, d]);

    for b in 0..cfg.num_layers {
        let bp = format!("blocks.{b}");
        for att in ["self_attn", "cross_attn"] {
            for qkv in ["q", "k", "v", "o"] {
                map.insert(format!("{bp}.{att}.{qkv}.weight"), vec![d, d]);
                map.insert(format!("{bp}.{att}.{qkv}.bias"), vec![d]);
            }
            map.insert(format!("{bp}.{att}.norm_q.weight"), vec![d]);
            map.insert(format!("{bp}.{att}.norm_k.weight"), vec![d]);
        }
        map.insert(format!("{bp}.norm3.weight"), vec![d]);
        map.insert(format!("{bp}.norm3.bias"), vec![d]);
        map.insert(format!("{bp}.ffn.0.weight"), vec![cfg.ffn_dim, d]);
        map.insert(format!("{bp}.ffn.0.bias"), vec![cfg.ffn_dim]);
        map.insert(format!("{bp}.ffn.2.weight"), vec![d, cfg.ffn_dim]);
        map.insert(format!("{bp}.ffn.2.bias"), vec![d]);
        map.insert(format!("{bp}.modulation"), vec![1, 6, d]);
    }
    map
}

pub(crate) fn wan_dit_expected_gguf_keys(cfg: &WanDitConfig) -> BTreeSet<String> {
    expected_gguf_logical_shapes(cfg).keys().cloned().collect()
}

pub(crate) fn validate_wan_dit_keymap(
    source_keys: &[String],
    cfg: &WanDitConfig,
) -> Result<(BTreeSet<String>, BTreeSet<String>)> {
    let expected = wan_dit_expected_gguf_keys(cfg);
    let normalized: Vec<String> = source_keys
        .iter()
        .map(|k| normalize_gguf_key_name(k))
        .collect();
    let src_set: BTreeSet<String> = normalized.into_iter().collect();
    if src_set.len() != source_keys.len() {
        return Err(Error::WeightsInvalid {
            detail: "duplicate GGUF keys after prefix normalization".to_string(),
        });
    }
    let missing: Vec<&String> = expected.difference(&src_set).take(5).collect();
    let extra: Vec<&String> = src_set.difference(&expected).take(5).collect();
    if missing.is_empty() && extra.is_empty() && src_set.len() == expected.len() {
        Ok((expected, src_set))
    } else {
        Err(Error::WeightsInvalid {
            detail: format!(
                "Wan DiT GGUF key count/membership mismatch: expected {} got {} (norm {}), missing_sample={missing:?} extra_sample={extra:?}",
                expected.len(),
                source_keys.len(),
                src_set.len()
            ),
        })
    }
}
