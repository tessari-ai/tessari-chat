//! VACE DiT forward with streamed main and `vace_blocks` weights on Metal.

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::families::video::wan::{
    block_forward, load_block_strict, load_top_weights, rope_cos_sin, BlockContext, WanDit,
    WanDitConfig,
};
use crate::ops::attention::SdpaChunkConfig;
use crate::ops::{conv3d, Conv3dParams, LinearLayer};
use crate::weights::gguf::GgufSource;
use crate::weights::tracker::StrictLoadTracker;

use super::config::{
    vace_target_for_main, VACE_BLOCK_COUNT, VACE_COND_CHANNELS, VACE_LATENT_CHANNELS,
};
use super::keymap::{expected_vace_gguf_shapes, validate_vace_gguf_keymap};
use super::loader::load_vace_block_strict;

pub struct VaceDit {
    main: WanDit,
    config: WanDitConfig,
    device: Device,
    dit_path: PathBuf,
    vace_patch_w: Tensor,
    vace_patch_b: Tensor,
    sdpa_cfg: SdpaChunkConfig,
}

impl VaceDit {
    pub(crate) fn load(source: &GgufSource, config: WanDitConfig, device: Device) -> Result<Self> {
        let (expected, src_set) = validate_vace_gguf_keymap(&source.keys(), &config)?;
        let shapes = expected_vace_gguf_shapes(&config);
        for k in &expected {
            let info = source.directory().tensor_info(k)?;
            if shapes.get(k).map(Vec::as_slice) != Some(info.shape.as_slice()) {
                return Err(Error::WeightsInvalid {
                    detail: format!("VACE GGUF shape mismatch at {k}: {:?}", info.shape),
                });
            }
        }
        // Non-block main keys (15) plus vace_patch_embedding keys (2) = 17 resident top keys.
        let top_expected: std::collections::BTreeSet<String> = expected
            .into_iter()
            .filter(|k| !k.starts_with("blocks.") && !k.starts_with("vace_blocks."))
            .collect();
        if top_expected.len() != 17 {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "expected 17 top+vace_patch keys, got {}",
                    top_expected.len()
                ),
            });
        }
        let top_src: std::collections::BTreeSet<String> = src_set
            .into_iter()
            .filter(|k| top_expected.contains(k))
            .collect();
        let mut tracker = StrictLoadTracker::new(top_expected, top_src);
        let top = load_top_weights(source, &config, &device, None, 0.0, &mut tracker)?;
        let vace_patch_w = source.tensor_as("vace_patch_embedding.weight", DType::F32, &device)?;
        let vace_patch_b = source.tensor_as("vace_patch_embedding.bias", DType::F32, &device)?;
        tracker.record_loaded("vace_patch_embedding.weight")?;
        tracker.record_loaded("vace_patch_embedding.bias")?;
        tracker.finish(&[])?;

        let main = WanDit::from_parts(config.clone(), device.clone(), Vec::new(), top, 0.0)?;
        let sdpa_cfg = SdpaChunkConfig::new(1024, 256 * 1024 * 1024, None)?;
        Ok(Self {
            main,
            config,
            device,
            dit_path: source.path().to_path_buf(),
            vace_patch_w,
            vace_patch_b,
            sdpa_cfg,
        })
    }

    pub fn project_context(&self, raw_context: &Tensor) -> Result<Tensor> {
        self.main.text_embedding(raw_context)
    }

    pub fn forward_velocity(
        &self,
        x_lat: &Tensor,
        timestep: f64,
        context_proj: &Tensor,
        vace_context_96: &Tensor,
        vace_strength: f32,
    ) -> Result<Tensor> {
        if !timestep.is_finite() || timestep < 0.0 {
            return Err(Error::validation(
                "VACE timestep must be finite and non-negative",
            ));
        }
        if x_lat.rank() != 5
            || x_lat.dims()[1] != VACE_LATENT_CHANNELS
            || vace_context_96.rank() != 5
            || vace_context_96.dims()[1] != VACE_COND_CHANNELS
        {
            return Err(Error::validation(
                "VACE forward expects rank-5 x_lat and [B,96,T,H,W] vace_context",
            ));
        }
        let xl = x_lat.dims();
        let vc = vace_context_96.dims();
        if (xl[0], xl[2], xl[3], xl[4]) != (vc[0], vc[2], vc[3], vc[4]) {
            return Err(Error::validation(
                "x_lat and vace_context batch/spatial/temporal dims must match",
            ));
        }
        if context_proj.dims().last().copied() != Some(self.config.dim) {
            return Err(Error::validation(
                "context_proj last dim must equal DiT dim",
            ));
        }

        let (mut x, grid) = self.main.patch_embed(x_lat)?;
        if x.dims().len() != 3 || x.dims()[1] == 0 {
            return Err(Error::validation("main patch_embed produced empty tokens"));
        }
        let b = x.dims()[0];
        let l = x.dims()[1];
        let x_orig = x.clone();

        let v_c = vace_context_96
            .to_device(&self.device)?
            .to_dtype(DType::F32)?;
        let v_params = Conv3dParams::new(1, self.config.patch_size[1], 0, 0, 0);
        let v_xc = conv3d(
            &v_c,
            &self.vace_patch_w,
            Some(&self.vace_patch_b),
            &v_params,
        )?;
        let v_grid = (v_xc.dims()[2], v_xc.dims()[3], v_xc.dims()[4]);
        if v_grid != grid {
            return Err(Error::validation(format!(
                "vace patch grid {v_grid:?} != main {grid:?}"
            )));
        }
        let c_tok = v_xc
            .reshape((b, self.config.dim, l))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut c_state = vec![c_tok];

        let t_f = timestep
            .to_f32()
            .ok_or_else(|| Error::validation("timestep f32 conversion failed"))?;
        let t_ts = Tensor::from_vec(vec![t_f; b], b, &Device::Cpu)?.to_device(&self.device)?;
        let e = self.main.time_embedding(&t_ts)?;
        let e0 = self.main.time_projection(&e)?;
        let (cos, sin) = rope_cos_sin(
            grid,
            self.config.head_dim()?,
            self.config.theta,
            &self.device,
        )?;
        let bctx = BlockContext {
            e0: &e0,
            cos: &cos,
            sin: &sin,
            context: context_proj,
            strength: 0.0,
            sdpa_cfg: &self.sdpa_cfg,
        };

        for i in 0..self.config.num_layers {
            {
                let bw =
                    load_block_strict(i, &self.dit_path, &self.config, &self.device, None, 0.0)?;
                x = block_forward(&bw, &x, &bctx, &self.config)?;
            }
            if let Some(v_idx) = vace_target_for_main(i) {
                if v_idx >= VACE_BLOCK_COUNT {
                    return Err(Error::validation("vace target index >= VACE_BLOCK_COUNT"));
                }
                {
                    let vb =
                        load_vace_block_strict(v_idx, &self.dit_path, &self.config, &self.device)?;
                    for slot in &mut c_state {
                        let c_in = vace_block_input_tokens(vb.before_proj.as_ref(), slot, &x_orig)?;
                        let c_next = block_forward(&vb.base, &c_in, &bctx, &self.config)?;
                        let c_skip = vb.after_proj.forward(&c_next)?;
                        x = apply_vace_residual(&x, &c_skip, vace_strength)?;
                        *slot = c_next;
                    }
                }
            }
        }

        let h_tok = self.main.head(&x, &e)?;
        let out = self.main.unpatchify(&h_tok, grid)?;
        if out.dims() != x_lat.dims() {
            return Err(Error::validation(
                "VACE unpatchified dims mismatch input latent dims",
            ));
        }
        Ok(out)
    }
}

pub(crate) fn vace_block_input_tokens(
    before_proj: Option<&LinearLayer>,
    c: &Tensor,
    x_orig: &Tensor,
) -> Result<Tensor> {
    match before_proj {
        Some(bp) => Ok(bp.forward(c)?.broadcast_add(x_orig)?),
        None => Ok(c.clone()),
    }
}

pub(crate) fn apply_vace_residual(
    x_main: &Tensor,
    c_skip: &Tensor,
    vace_strength: f32,
) -> Result<Tensor> {
    Ok(x_main.broadcast_add(&c_skip.affine(f64::from(vace_strength), 0.0)?)?)
}
