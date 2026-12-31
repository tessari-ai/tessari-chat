//! FastWan LoRA key classification, target translation and pair/diff audit.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Error, Result};
use crate::weights::lora::normalize_module_stem;

use super::config::WanDitConfig;
use super::keymap::wan_dit_expected_gguf_keys;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoraKeyKind {
    Down,
    Up,
    Diff,
    DiffB,
}

pub(crate) fn classify_fastwan_lora_key(source_key: &str) -> Option<(LoraKeyKind, String)> {
    if let Some(stem) = source_key.strip_suffix(".lora_down.weight") {
        Some((
            LoraKeyKind::Down,
            format!("{}.weight", normalize_module_stem(stem)),
        ))
    } else if let Some(stem) = source_key.strip_suffix(".lora_up.weight") {
        Some((
            LoraKeyKind::Up,
            format!("{}.weight", normalize_module_stem(stem)),
        ))
    } else if let Some(stem) = source_key.strip_suffix(".diff_b") {
        Some((
            LoraKeyKind::DiffB,
            format!("{}.bias", normalize_module_stem(stem)),
        ))
    } else {
        source_key.strip_suffix(".diff").map(|stem| {
            (
                LoraKeyKind::Diff,
                format!("{}.weight", normalize_module_stem(stem)),
            )
        })
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FastWanLoraReport {
    pub total: usize,
    pub down: usize,
    pub up: usize,
    pub diff: usize,
    pub diff_b: usize,
    pub pairs: usize,
    pub unmapped: Vec<String>,
    pub orphan_stems: Vec<String>,
    pub unknown_target: Vec<String>,
}

impl FastWanLoraReport {
    pub(crate) fn clean(&self) -> bool {
        self.unmapped.is_empty() && self.orphan_stems.is_empty() && self.unknown_target.is_empty()
    }
}

pub(crate) fn expected_lora_pair_target_keys(dit_cfg: &WanDitConfig) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for b in 0..dit_cfg.num_layers {
        for sub in [
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.o",
            "cross_attn.q",
            "cross_attn.k",
            "cross_attn.v",
            "cross_attn.o",
            "ffn.0",
            "ffn.2",
        ] {
            set.insert(format!("blocks.{b}.{sub}.weight"));
        }
    }
    for top in [
        "text_embedding.0.weight",
        "text_embedding.2.weight",
        "time_embedding.0.weight",
        "time_embedding.2.weight",
        "time_projection.1.weight",
        "head.head.weight",
    ] {
        set.insert(top.to_string());
    }
    set
}

pub(crate) fn audit_fastwan_lora_keys(
    source_keys: &[String],
    dit_cfg: &WanDitConfig,
) -> FastWanLoraReport {
    let gguf_keys = wan_dit_expected_gguf_keys(dit_cfg);
    let expected_pairs = expected_lora_pair_target_keys(dit_cfg);
    let mut rep = FastWanLoraReport {
        total: source_keys.len(),
        ..FastWanLoraReport::default()
    };
    let mut up_stems: BTreeMap<String, usize> = BTreeMap::new();
    let mut dmap: BTreeMap<String, usize> = BTreeMap::new();
    for k in source_keys {
        match classify_fastwan_lora_key(k) {
            None => rep.unmapped.push(k.clone()),
            Some((kind, target)) => {
                if !gguf_keys.contains(&target) {
                    rep.unknown_target.push(target.clone());
                }
                match kind {
                    LoraKeyKind::Down => {
                        rep.down += 1;
                        *dmap.entry(target).or_insert(0) += 1;
                    }
                    LoraKeyKind::Up => {
                        rep.up += 1;
                        *up_stems.entry(target).or_insert(0) += 1;
                    }
                    LoraKeyKind::Diff => rep.diff += 1,
                    LoraKeyKind::DiffB => rep.diff_b += 1,
                }
            }
        }
    }
    let mut stems: BTreeSet<String> = dmap.keys().cloned().collect();
    stems.extend(up_stems.keys().cloned());
    let mut matched_pairs = 0usize;
    for s in &stems {
        let dc = dmap.get(s).copied().unwrap_or(0);
        let uc = up_stems.get(s).copied().unwrap_or(0);
        if dc == 1 && uc == 1 {
            matched_pairs += 1;
        } else {
            rep.orphan_stems.push(s.clone());
        }
    }
    rep.pairs = matched_pairs;
    for t in &expected_pairs {
        if !dmap.contains_key(t) || !up_stems.contains_key(t) {
            rep.orphan_stems.push(format!("missing_expected_pair:{t}"));
        }
    }
    rep.orphan_stems.sort();
    rep.orphan_stems.dedup();
    rep
}

pub(crate) fn require_clean_lora_audit(
    rep: &FastWanLoraReport,
    expected_total: usize,
) -> Result<()> {
    let ok_total = expected_total == 0 || rep.total == expected_total;
    if rep.clean() && ok_total && rep.down == rep.up && rep.pairs == rep.down && rep.down > 0 {
        Ok(())
    } else {
        Err(Error::WeightsInvalid {
            detail: format!(
                "LoRA audit failed: total={} expected={} down={} up={} pairs={} unmapped={} orphans={} unknown_target={}",
                rep.total, expected_total, rep.down, rep.up, rep.pairs,
                rep.unmapped.len(), rep.orphan_stems.len(), rep.unknown_target.len()
            ),
        })
    }
}
