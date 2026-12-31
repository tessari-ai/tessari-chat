//! Strict streaming loader for `vace_blocks.{0..7}` weights with per-block key trackers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::families::video::wan::{BlockWeights, WanDitConfig};
use crate::ops::{LinearKind, LinearLayer};
use crate::weights::gguf::GgufSource;
use crate::weights::tracker::StrictLoadTracker;

use super::keymap::{expected_vace_block_keys, expected_vace_gguf_shapes};

pub(crate) struct VaceBlockWeights {
    pub(crate) base: BlockWeights,
    pub(crate) after_proj: LinearLayer,
    pub(crate) before_proj: Option<LinearLayer>,
}

fn tget(map: &BTreeMap<String, Tensor>, key: &str) -> Result<Tensor> {
    map.get(key).cloned().ok_or_else(|| Error::WeightsInvalid {
        detail: format!("preloaded VACE block tensor missing: {key}"),
    })
}

fn lin(map: &BTreeMap<String, Tensor>, prefix: &str) -> Result<LinearLayer> {
    Ok(LinearLayer {
        kind: LinearKind::Dense {
            weight: tget(map, &format!("{prefix}.weight"))?,
            bias: None,
        },
        adapters: Vec::new(),
        bias: Some(tget(map, &format!("{prefix}.bias"))?),
        bias_diff: None,
    })
}

pub(crate) fn load_vace_block_strict(
    v_idx: usize,
    dit_path: &Path,
    cfg: &WanDitConfig,
    device: &Device,
) -> Result<VaceBlockWeights> {
    let expected = expected_vace_block_keys(v_idx)?;
    let prefix = format!("vace_blocks.{v_idx}.");
    let keys: Vec<String> = expected.iter().cloned().collect();
    if keys.len() != if v_idx == 0 { 31 } else { 29 } {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "vace_blocks.{v_idx} expected key count mismatch {}",
                keys.len()
            ),
        });
    }
    let shapes = expected_vace_gguf_shapes(cfg);
    let nworkers = 4usize.min(keys.len());
    let chunk_sz = keys.len().div_ceil(nworkers);
    let source = GgufSource::open(dit_path)?;
    let src_keys: BTreeSet<String> = source
        .keys()
        .into_iter()
        .filter(|k| k.starts_with(&prefix))
        .collect();
    let mut tracker = StrictLoadTracker::new(expected, src_keys);

    let source_ref = &source;
    let mut collected: Vec<Result<Vec<(usize, Tensor)>>> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (wi, chunk) in keys.chunks(chunk_sz).enumerate() {
            let base = wi * chunk_sz;
            let shapes = &shapes;
            handles.push(scope.spawn(move || -> Result<Vec<(usize, Tensor)>> {
                let mut v = Vec::with_capacity(chunk.len());
                for (off, k) in chunk.iter().enumerate() {
                    let want = shapes.get(k).ok_or_else(|| Error::WeightsInvalid {
                        detail: format!("unexpected VACE block key {k}"),
                    })?;
                    let got = source_ref.directory().tensor_info(k)?.shape.clone();
                    if &got != want {
                        return Err(Error::WeightsInvalid {
                            detail: format!("VACE block tensor {k} shape {got:?} != {want:?}"),
                        });
                    }
                    let t = source_ref.tensor_as(k, DType::F32, device)?;
                    v.push((base + off, t));
                }
                Ok(v)
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => collected.push(r),
                Err(_) => collected.push(Err(Error::WeightsInvalid {
                    detail: "parallel VACE block worker panicked".to_string(),
                })),
            }
        }
    });

    let mut tmap: BTreeMap<String, Tensor> = BTreeMap::new();
    for item in collected {
        for (idx, t) in item? {
            let k = keys.get(idx).ok_or_else(|| Error::WeightsInvalid {
                detail: "VACE parallel index out of bounds".to_string(),
            })?;
            tmap.insert(k.clone(), t);
        }
    }
    for k in tmap.keys() {
        tracker.record_loaded(k)?;
    }
    tracker.finish(&[])?;

    let bp_prefix = format!("{prefix}before_proj");
    let before_proj = if v_idx == 0 {
        Some(lin(&tmap, &bp_prefix)?)
    } else {
        None
    };
    Ok(VaceBlockWeights {
        base: BlockWeights {
            sa_q: lin(&tmap, &format!("{prefix}self_attn.q"))?,
            sa_k: lin(&tmap, &format!("{prefix}self_attn.k"))?,
            sa_v: lin(&tmap, &format!("{prefix}self_attn.v"))?,
            sa_o: lin(&tmap, &format!("{prefix}self_attn.o"))?,
            sa_nq: tget(&tmap, &format!("{prefix}self_attn.norm_q.weight"))?,
            sa_nk: tget(&tmap, &format!("{prefix}self_attn.norm_k.weight"))?,
            sa_nq_diff: None,
            sa_nk_diff: None,
            ca_q: lin(&tmap, &format!("{prefix}cross_attn.q"))?,
            ca_k: lin(&tmap, &format!("{prefix}cross_attn.k"))?,
            ca_v: lin(&tmap, &format!("{prefix}cross_attn.v"))?,
            ca_o: lin(&tmap, &format!("{prefix}cross_attn.o"))?,
            ca_nq: tget(&tmap, &format!("{prefix}cross_attn.norm_q.weight"))?,
            ca_nk: tget(&tmap, &format!("{prefix}cross_attn.norm_k.weight"))?,
            ca_nq_diff: None,
            ca_nk_diff: None,
            ffn0: lin(&tmap, &format!("{prefix}ffn.0"))?,
            ffn2: lin(&tmap, &format!("{prefix}ffn.2"))?,
            norm3_w: Some(tget(&tmap, &format!("{prefix}norm3.weight"))?),
            norm3_b: Some(tget(&tmap, &format!("{prefix}norm3.bias"))?),
            norm3_w_diff: None,
            norm3_b_diff: None,
            modulation: tget(&tmap, &format!("{prefix}modulation"))?.reshape((1, 6, cfg.dim))?,
        },
        after_proj: lin(&tmap, &format!("{prefix}after_proj"))?,
        before_proj,
    })
}
