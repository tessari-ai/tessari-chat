//! Strict 1331-key GGUF inventory and keymap preflight for Wan VACE.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Error, Result};
use crate::families::video::wan::{expected_gguf_logical_shapes, WanDitConfig};

use super::config::{VACE_BLOCK_COUNT, VACE_COND_CHANNELS};

pub(crate) fn expected_vace_gguf_shapes(cfg: &WanDitConfig) -> BTreeMap<String, Vec<usize>> {
    let mut map = expected_gguf_logical_shapes(cfg);
    let d = cfg.dim;
    map.insert(
        "vace_patch_embedding.weight".to_string(),
        vec![
            d,
            VACE_COND_CHANNELS,
            cfg.patch_size[0],
            cfg.patch_size[1],
            cfg.patch_size[2],
        ],
    );
    map.insert("vace_patch_embedding.bias".to_string(), vec![d]);
    let base_shapes = expected_gguf_logical_shapes(cfg);
    for j in 0..VACE_BLOCK_COUNT {
        let main_prefix = format!("blocks.{j}.");
        let vace_prefix = format!("vace_blocks.{j}.");
        for (k, sh) in &base_shapes {
            if let Some(rest) = k.strip_prefix(&main_prefix) {
                map.insert(format!("{vace_prefix}{rest}"), sh.clone());
            }
        }
        map.insert(format!("{vace_prefix}after_proj.weight"), vec![d, d]);
        map.insert(format!("{vace_prefix}after_proj.bias"), vec![d]);
        if j == 0 {
            map.insert(format!("{vace_prefix}before_proj.weight"), vec![d, d]);
            map.insert(format!("{vace_prefix}before_proj.bias"), vec![d]);
        }
    }
    map
}

pub(crate) fn expected_vace_block_keys(block_index: usize) -> Result<BTreeSet<String>> {
    if block_index >= VACE_BLOCK_COUNT {
        return Err(Error::validation(format!(
            "vace block index {block_index} >= {VACE_BLOCK_COUNT}"
        )));
    }
    let cfg = WanDitConfig::wan_2_1_14b();
    let prefix = format!("vace_blocks.{block_index}.");
    Ok(expected_vace_gguf_shapes(&cfg)
        .into_keys()
        .filter(|k| k.starts_with(&prefix))
        .collect())
}

pub(crate) fn validate_vace_gguf_keymap(
    source_keys: &[String],
    cfg: &WanDitConfig,
) -> Result<(BTreeSet<String>, BTreeSet<String>)> {
    let expected: BTreeSet<String> = expected_vace_gguf_shapes(cfg).into_keys().collect();
    let src_set: BTreeSet<String> = source_keys.iter().cloned().collect();
    if src_set.len() != source_keys.len() {
        return Err(Error::WeightsInvalid {
            detail: "duplicate GGUF keys in VACE source".to_string(),
        });
    }
    if src_set == expected {
        return Ok((expected, src_set));
    }
    let missing: Vec<&String> = expected.difference(&src_set).take(5).collect();
    let extra: Vec<&String> = src_set.difference(&expected).take(5).collect();
    Err(Error::WeightsInvalid {
        detail: format!(
            "VACE GGUF key count/membership mismatch: expected {} got {} missing_sample={missing:?} extra_sample={extra:?}",
            expected.len(),
            src_set.len()
        ),
    })
}
