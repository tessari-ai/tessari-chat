//! `VisionTower` (27 blocks + pos/rotary embeds + `merger` + 3 deepstack mergers) held for one TE call.

use std::collections::BTreeMap;

use candle_core::{DType, Device, Tensor};

use super::super::config::TeVisionConfig;
use super::blocks::vision_block;
use super::linear::matmul_bias;
use super::merger::patch_merger;
use super::rope::{interpolated_pos_embeds, vision_rope_cos_sin};
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;

/// Output of the vision tower (`main_embeds` and DeepStack features in prompt slot order).
#[derive(Clone, Debug)]
pub(crate) struct VisionOutput {
    pub(crate) main_embeds: Tensor,
    pub(crate) deepstack: Vec<Tensor>,
}

/// Scoped vision tower weights on device; dropped entirely after vision forward returns.
pub(crate) struct VisionTower {
    tensors: BTreeMap<String, Tensor>,
}

impl VisionTower {
    /// Load explicit `visual_keys` from source as F32 on `device`.
    pub(crate) fn load(
        source: &SafetensorsSource,
        device: &Device,
        visual_keys: &[String],
    ) -> Result<Self> {
        if visual_keys.is_empty() {
            return Err(Error::WeightsInvalid {
                detail: "VisionTower requested with 0 visual keys".to_string(),
            });
        }
        let mut tensors = BTreeMap::new();
        for k in visual_keys {
            let t = source.tensor_as(k, DType::F32, device)?;
            tensors.insert(k.clone(), t);
        }
        Ok(Self { tensors })
    }

    pub(crate) fn loaded_key_count(&self) -> usize {
        self.tensors.len()
    }

    /// Run patch embed + interpolated pos embed + blocks (collecting deepstack at config indices) + main merger.
    pub(crate) fn forward(
        &self,
        pixel_values: &Tensor,
        grids: &[[u32; 3]],
        cfg: &TeVisionConfig,
    ) -> Result<VisionOutput> {
        if grids.is_empty() {
            return Err(Error::validation(
                "VisionTower::forward requires at least 1 image grid",
            ));
        }
        let m_u = cfg.spatial_merge_size;
        if m_u == 0 {
            return Err(Error::validation("spatial_merge_size must be positive"));
        }
        let m_area = m_u
            .checked_mul(m_u)
            .ok_or_else(|| Error::validation("merge area overflow"))?;

        let expected_patches_u64: u64 = grids
            .iter()
            .map(|g| u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]))
            .sum();
        let expected_patches = usize::try_from(expected_patches_u64)
            .map_err(|_| Error::validation("expected patches usize overflow"))?;
        if pixel_values.rank() != 2 || pixel_values.dims()[0] != expected_patches {
            return Err(Error::validation(format!(
                "pixel_values dims {:?} != expected {expected_patches} rows",
                pixel_values.dims()
            )));
        }

        let patch_w = self
            .tensors
            .get("model.visual.patch_embed.proj.weight")
            .ok_or_else(|| Error::WeightsInvalid {
                detail: "missing model.visual.patch_embed.proj.weight".to_string(),
            })?;
        let patch_b = self
            .tensors
            .get("model.visual.patch_embed.proj.bias")
            .ok_or_else(|| Error::WeightsInvalid {
                detail: "missing model.visual.patch_embed.proj.bias".to_string(),
            })?;
        let mut x = matmul_bias(pixel_values, patch_w, Some(patch_b))?;

        let pos_t = self
            .tensors
            .get("model.visual.pos_embed.weight")
            .ok_or_else(|| Error::WeightsInvalid {
                detail: "missing model.visual.pos_embed.weight".to_string(),
            })?;
        let pos_e = interpolated_pos_embeds(pos_t, grids, m_u)?;
        x = x.broadcast_add(&pos_e)?;

        let (cos, sin) =
            vision_rope_cos_sin(grids, m_u, cfg.head_dim(), cfg.rope_theta, x.device())?;

        // `cu_seqlens` semantics: each frame chunk of `h*w` tokens attends only within itself.
        let mut img_spans: Vec<(usize, usize)> = Vec::new();
        let mut cursor = 0usize;
        for g in grids {
            let t_u = usize::try_from(g[0]).map_err(|_| Error::validation("t usize"))?;
            let h_u = usize::try_from(g[1]).map_err(|_| Error::validation("h usize"))?;
            let w_u = usize::try_from(g[2]).map_err(|_| Error::validation("w usize"))?;
            let frame_area = h_u
                .checked_mul(w_u)
                .ok_or_else(|| Error::validation("frame area overflow"))?;
            for _ti in 0..t_u {
                img_spans.push((cursor, frame_area));
                cursor = cursor
                    .checked_add(frame_area)
                    .ok_or_else(|| Error::validation("span cursor overflow"))?;
            }
        }

        let mut deepstack: Vec<Tensor> = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
        for layer_num in 0..cfg.depth {
            let prefix = format!("model.visual.blocks.{layer_num}");
            x = vision_block(&self.tensors, &prefix, &x, &cos, &sin, &img_spans, cfg)?;
            if let Some(ds_idx) = cfg
                .deepstack_visual_indexes
                .iter()
                .position(|&v| v == layer_num)
            {
                let m_prefix = format!("model.visual.deepstack_merger_list.{ds_idx}");
                let feat = patch_merger(&self.tensors, &m_prefix, &x, true, cfg.ln_eps, m_area)?;
                deepstack.push(feat);
            }
        }

        let main_embeds = patch_merger(
            &self.tensors,
            "model.visual.merger",
            &x,
            false,
            cfg.ln_eps,
            m_area,
        )?;
        Ok(VisionOutput {
            main_embeds,
            deepstack,
        })
    }
}
