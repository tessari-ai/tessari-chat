//! Internal streaming prompt encoding driver (preprocessed patches + IDs -> `TextConditioning`).

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use super::config::{TeLoadEvent, TeTextConfig, TeVisionConfig, TextConditioning, IMAGE_TOKEN_ID};
use super::embed::lookup_embed_tokens;
use super::key_plan::{layer_source_keys, te_call_allow_unused_prefixes, te_call_expected_keys};
use super::paths::TeModelParts;
use super::position::{compute_mrope_position_ids, text_rope_cos_sin};
use super::preprocess::PreprocessedImages;
use super::rows::scatter_replace_rows;
use super::stream::{run_te_phases, TePhaseCallbacks};
use super::text_layer::TextLayer;
use super::tokenizer::build_tokenized_prompt;
use super::vision::model::VisionTower;
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::StrictLoadTracker;
use crate::CancelToken;

struct RunCtx<'a> {
    source: &'a SafetensorsSource,
    tracker: StrictLoadTracker,
    device: &'a Device,
    pixel_values: Vec<f32>,
    num_patches: usize,
    patch_dim: usize,
    grids: Vec<[u32; 3]>,
    input_ids: Vec<u32>,
    img_positions: Vec<usize>,
    expected_vl_slots: usize,
    cos: Tensor,
    sin: Tensor,
    text_cfg: TeTextConfig,
    vision_cfg: TeVisionConfig,
    hidden: Option<Tensor>,
    vision_main: Option<Tensor>,
    deepstack: Vec<Tensor>,
}

fn expected_vl_slot_total(grids: &[[u32; 3]], merge_size: usize) -> Result<usize> {
    let merge_u64 = u64::try_from(merge_size).map_err(|_| Error::validation("merge u64"))?;
    let merge_sq = merge_u64
        .checked_mul(merge_u64)
        .ok_or_else(|| Error::validation("merge_sq overflow"))?;
    let mut total = 0u64;
    for g in grids {
        let vol = u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]);
        total = total
            .checked_add(vol / merge_sq)
            .ok_or_else(|| Error::validation("expected_slots overflow"))?;
    }
    total
        .to_usize()
        .ok_or_else(|| Error::validation("expected slots usize"))
}

pub(crate) fn encode_from_pre(
    parts: TeModelParts<'_>,
    prompt: &str,
    pre: PreprocessedImages,
    cancel: &CancelToken,
    on_event: &mut dyn FnMut(TeLoadEvent),
) -> Result<TextConditioning> {
    cancel.check()?;
    let merge_size = parts.vision_cfg.spatial_merge_size;
    let hidden_sz = parts.text_cfg.hidden_size;

    let tok = build_tokenized_prompt(parts.tokenizer, prompt, &pre.grid_thw, merge_size)?;
    let seq_full = tok.input_ids.len();
    let expected_vl_slots = expected_vl_slot_total(&pre.grid_thw, merge_size)?;
    let img_positions: Vec<usize> = tok
        .image_pad_mask
        .iter()
        .enumerate()
        .filter(|(_, &m)| m)
        .map(|(i, _)| i)
        .collect();
    if img_positions.len() != expected_vl_slots {
        return Err(Error::validation(format!(
            "image_pad token count {} != expected VL slots {expected_vl_slots}",
            img_positions.len()
        )));
    }

    let pos_ids = compute_mrope_position_ids(&tok.input_ids, &pre.grid_thw)?;
    let (cos, sin) = text_rope_cos_sin(
        &pos_ids,
        seq_full,
        parts.text_cfg.head_dim,
        parts.text_cfg.rope_theta,
        parts.text_cfg.mrope_section,
        1.0,
        parts.device,
    )?;

    let has_vision = !pre.grid_thw.is_empty();
    let all_keys: BTreeSet<String> = parts.source.keys().into_iter().collect();
    let expected = te_call_expected_keys(&all_keys, has_vision)?;
    let expected_count = expected.len();
    let tracker = StrictLoadTracker::new(expected, all_keys);
    let visual_keys: Vec<String> = parts
        .source
        .keys()
        .into_iter()
        .filter(|k| k.starts_with("model.visual."))
        .collect();
    let layer_keys_all: Vec<Vec<String>> = (0..parts.text_cfg.num_hidden_layers)
        .map(|i| layer_source_keys(parts.source, i))
        .collect::<Result<Vec<_>>>()?;
    let allow_unused = te_call_allow_unused_prefixes(has_vision);

    let mut ctx = RunCtx {
        source: parts.source,
        tracker,
        device: parts.device,
        pixel_values: pre.pixel_values,
        num_patches: pre.num_patches,
        patch_dim: pre.patch_dim,
        grids: pre.grid_thw,
        input_ids: tok.input_ids,
        img_positions,
        expected_vl_slots,
        cos,
        sin,
        text_cfg: parts.text_cfg.clone(),
        vision_cfg: parts.vision_cfg.clone(),
        hidden: None,
        vision_main: None,
        deepstack: Vec::new(),
    };

    let callbacks = TePhaseCallbacks {
        load_vision: Box::new(|c: &mut RunCtx<'_>| {
            let tower = VisionTower::load(c.source, c.device, &visual_keys)?;
            if tower.loaded_key_count() != visual_keys.len() {
                return Err(Error::WeightsInvalid {
                    detail: "vision tower loaded tensor count mismatch".to_string(),
                });
            }
            for k in &visual_keys {
                c.tracker.record_loaded(k)?;
            }
            Ok(tower)
        }),
        run_vision: Box::new(|tower: VisionTower, c: &mut RunCtx<'_>| {
            let pv_data = std::mem::take(&mut c.pixel_values);
            let pv = Tensor::from_vec(pv_data, (c.num_patches, c.patch_dim), &Device::Cpu)?
                .to_device(c.device)?;
            let out = tower.forward(&pv, &c.grids, &c.vision_cfg)?;
            drop(tower);
            c.device.synchronize()?;
            if out.main_embeds.dims() != [c.expected_vl_slots, c.text_cfg.hidden_size] {
                return Err(Error::WeightsInvalid {
                    detail: "vision main_embeds shape mismatch with expected VL slots".to_string(),
                });
            }
            for ds in &out.deepstack {
                if ds.dims() != [c.expected_vl_slots, c.text_cfg.hidden_size] {
                    return Err(Error::WeightsInvalid {
                        detail: "deepstack feature shape mismatch with VL slots".to_string(),
                    });
                }
            }
            c.vision_main = Some(out.main_embeds);
            c.deepstack = out.deepstack;
            Ok(())
        }),
        prepare_embeddings: Box::new(|c: &mut RunCtx<'_>| {
            cancel.check()?;
            let mut emb = lookup_embed_tokens(c.source, &c.input_ids, c.device)?;
            for k in [
                "model.embed_tokens.weight",
                "model.embed_tokens.weight_scale",
                "model.embed_tokens.comfy_quant",
            ] {
                c.tracker.record_loaded(k)?;
            }
            if let Some(vm) = c.vision_main.take() {
                if c.img_positions.is_empty() {
                    return Err(Error::validation(
                        "vision embeddings present but prompt has no image_pad positions",
                    ));
                }
                let emb2 = emb
                    .reshape((c.input_ids.len(), c.text_cfg.hidden_size))?
                    .contiguous()?;
                emb = scatter_replace_rows(&emb2, &c.img_positions, &vm)?
                    .unsqueeze(0usize)?
                    .contiguous()?;
            }
            c.hidden = Some(emb);
            Ok(())
        }),
        load_layer: Box::new(|i: usize, c: &mut RunCtx<'_>| {
            let layer = TextLayer::from_safetensors(c.source, i, &c.text_cfg, c.device)?;
            let keys = layer_keys_all
                .get(i)
                .ok_or_else(|| Error::validation("layer key list index out of range"))?;
            for k in keys {
                c.tracker.record_loaded(k)?;
            }
            Ok(layer)
        }),
        run_layer: Box::new(|_i: usize, layer: TextLayer, c: &mut RunCtx<'_>| {
            cancel.check()?;
            let h = c
                .hidden
                .take()
                .ok_or_else(|| Error::conflict("hidden state missing before layer forward"))?;
            let next = layer.forward(
                &h,
                &c.cos,
                &c.sin,
                &c.deepstack,
                &c.img_positions,
                &c.text_cfg,
            )?;
            drop(layer);
            c.device.synchronize()?;
            if next.dims() != [1usize, c.input_ids.len(), c.text_cfg.hidden_size] {
                return Err(Error::validation("hidden shape changed inside text layer"));
            }
            c.hidden = Some(next);
            Ok(())
        }),
    };

    run_te_phases(
        parts.text_cfg.num_hidden_layers,
        has_vision,
        on_event,
        &mut ctx,
        callbacks,
    )?;

    cancel.check()?;
    ctx.tracker.finish(&allow_unused)?;
    if ctx.tracker.loaded_count() != expected_count {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "strict TE loaded count {} != expected {expected_count}",
                ctx.tracker.loaded_count()
            ),
        });
    }

    let drop_idx = parts.tokenizer.drop_idx();
    if seq_full <= drop_idx {
        return Err(Error::validation(format!(
            "sequence length {seq_full} <= drop_idx {drop_idx}"
        )));
    }
    let seq_out = seq_full - drop_idx;
    let hidden = ctx
        .hidden
        .take()
        .ok_or_else(|| Error::conflict("final TE hidden state missing"))?;
    let embeds = hidden
        .narrow(1usize, drop_idx, seq_out)?
        .contiguous()?
        .reshape((seq_out, hidden_sz))?
        .to_dtype(DType::F32)?;
    let image_pad_mask: Vec<bool> = ctx
        .input_ids
        .get(drop_idx..)
        .ok_or_else(|| Error::validation("slice range drop_idx.. out of bounds"))?
        .iter()
        .map(|&id| id == IMAGE_TOKEN_ID)
        .collect();

    Ok(TextConditioning {
        embeds,
        image_pad_mask,
        drop_idx,
    })
}
