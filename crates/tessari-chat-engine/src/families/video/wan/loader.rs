//! Tracked GGUF parameter loading for top and per-block DiT weights with LoRA residuals.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::ops::LinearLayer;
use crate::weights::gguf::GgufSource;
use crate::weights::lora::LoraModel;
use crate::weights::tracker::StrictLoadTracker;

use super::blocks::BlockWeights;
use super::config::WanDitConfig;
use super::keymap::wan_dit_expected_gguf_keys;
use super::weights::{
    linear_from_map, linear_tracked, load_block_tensors_parallel, loaded_map_tensor, read_t,
};

pub(crate) struct TopWeights {
    pub(crate) patch_w: Tensor,
    pub(crate) patch_b: Tensor,
    pub(crate) te0: LinearLayer,
    pub(crate) te2: LinearLayer,
    pub(crate) ti0: LinearLayer,
    pub(crate) ti2: LinearLayer,
    pub(crate) tp1: LinearLayer,
    pub(crate) head_modulation: Tensor,
    pub(crate) head_linear: LinearLayer,
}

fn diff_w(lora: Option<&LoraModel>, key: &str, strength: f32) -> Option<Tensor> {
    if strength == 0.0 {
        return None;
    }
    lora.and_then(|m| m.weight_diff_for_weight(key))
}

fn diff_b(lora: Option<&LoraModel>, key: &str, strength: f32) -> Option<Tensor> {
    if strength == 0.0 {
        return None;
    }
    lora.and_then(|m| m.bias_diff_for_bias(key))
}

pub(crate) fn load_top_weights(
    source: &GgufSource,
    cfg: &WanDitConfig,
    device: &Device,
    lora: Option<&LoraModel>,
    lora_strength: f32,
    tracker: &mut StrictLoadTracker,
) -> Result<TopWeights> {
    let patch_w = read_t(source, cfg, "patch_embedding.weight", device, tracker)?;
    let patch_b_base = read_t(source, cfg, "patch_embedding.bias", device, tracker)?;
    let patch_b = match diff_b(lora, "patch_embedding.bias", lora_strength) {
        Some(db) => patch_b_base.broadcast_add(
            &db.to_device(device)?
                .to_dtype(DType::F32)?
                .affine(f64::from(lora_strength), 0.0)?,
        )?,
        None => patch_b_base,
    };
    Ok(TopWeights {
        patch_w,
        patch_b,
        te0: linear_tracked(
            source,
            cfg,
            "text_embedding.0",
            device,
            lora,
            lora_strength,
            tracker,
        )?,
        te2: linear_tracked(
            source,
            cfg,
            "text_embedding.2",
            device,
            lora,
            lora_strength,
            tracker,
        )?,
        ti0: linear_tracked(
            source,
            cfg,
            "time_embedding.0",
            device,
            lora,
            lora_strength,
            tracker,
        )?,
        ti2: linear_tracked(
            source,
            cfg,
            "time_embedding.2",
            device,
            lora,
            lora_strength,
            tracker,
        )?,
        tp1: linear_tracked(
            source,
            cfg,
            "time_projection.1",
            device,
            lora,
            lora_strength,
            tracker,
        )?,
        head_modulation: read_t(source, cfg, "head.modulation", device, tracker)?
            .reshape((1, 2, cfg.dim))?,
        head_linear: linear_tracked(
            source,
            cfg,
            "head.head",
            device,
            lora,
            lora_strength,
            tracker,
        )?,
    })
}

pub(crate) fn load_block_weights(
    index: usize,
    source: &GgufSource,
    cfg: &WanDitConfig,
    device: &Device,
    lora: Option<&LoraModel>,
    lora_strength: f32,
    tracker: &mut StrictLoadTracker,
) -> Result<BlockWeights> {
    if index >= cfg.num_layers {
        return Err(Error::validation(format!(
            "block index {index} >= num_layers {}",
            cfg.num_layers
        )));
    }
    let p = format!("blocks.{index}");
    let tmap = load_block_tensors_parallel(source, cfg, index, device)?;
    for k in tmap.keys() {
        tracker.record_loaded(k)?;
    }
    let sa_nq_key = format!("{p}.self_attn.norm_q.weight");
    let sa_nk_key = format!("{p}.self_attn.norm_k.weight");
    let ca_nq_key = format!("{p}.cross_attn.norm_q.weight");
    let ca_nk_key = format!("{p}.cross_attn.norm_k.weight");
    let n3w_key = format!("{p}.norm3.weight");
    let n3b_key = format!("{p}.norm3.bias");
    let lin = |sub: &str| linear_from_map(&tmap, &format!("{p}.{sub}"), lora, lora_strength);

    Ok(BlockWeights {
        sa_q: lin("self_attn.q")?,
        sa_k: lin("self_attn.k")?,
        sa_v: lin("self_attn.v")?,
        sa_o: lin("self_attn.o")?,
        sa_nq: loaded_map_tensor(&tmap, &sa_nq_key)?,
        sa_nk: loaded_map_tensor(&tmap, &sa_nk_key)?,
        sa_nq_diff: diff_w(lora, &sa_nq_key, lora_strength),
        sa_nk_diff: diff_w(lora, &sa_nk_key, lora_strength),
        ca_q: lin("cross_attn.q")?,
        ca_k: lin("cross_attn.k")?,
        ca_v: lin("cross_attn.v")?,
        ca_o: lin("cross_attn.o")?,
        ca_nq: loaded_map_tensor(&tmap, &ca_nq_key)?,
        ca_nk: loaded_map_tensor(&tmap, &ca_nk_key)?,
        ca_nq_diff: diff_w(lora, &ca_nq_key, lora_strength),
        ca_nk_diff: diff_w(lora, &ca_nk_key, lora_strength),
        ffn0: lin("ffn.0")?,
        ffn2: lin("ffn.2")?,
        norm3_w: Some(loaded_map_tensor(&tmap, &n3w_key)?),
        norm3_b: Some(loaded_map_tensor(&tmap, &n3b_key)?),
        norm3_w_diff: diff_w(lora, &n3w_key, lora_strength),
        norm3_b_diff: diff_b(lora, &n3b_key, lora_strength),
        modulation: loaded_map_tensor(&tmap, &format!("{p}.modulation"))?
            .reshape((1, 6, cfg.dim))?,
    })
}

pub(crate) fn load_block_strict(
    index: usize,
    dit_path: &std::path::Path,
    cfg: &WanDitConfig,
    device: &Device,
    lora: Option<&LoraModel>,
    lora_strength: f32,
) -> Result<BlockWeights> {
    let source = GgufSource::open(dit_path)?;
    let prefix = format!("blocks.{index}.");
    let keys: std::collections::BTreeSet<String> = wan_dit_expected_gguf_keys(cfg)
        .into_iter()
        .filter(|k| k.starts_with(&prefix))
        .collect();
    let src_keys: std::collections::BTreeSet<String> = source
        .keys()
        .into_iter()
        .filter(|k| k.starts_with(&prefix))
        .collect();
    let mut tracker = StrictLoadTracker::new(keys, src_keys);
    let bw = load_block_weights(
        index,
        &source,
        cfg,
        device,
        lora,
        lora_strength,
        &mut tracker,
    )?;
    tracker.finish(&[])?;
    Ok(bw)
}
