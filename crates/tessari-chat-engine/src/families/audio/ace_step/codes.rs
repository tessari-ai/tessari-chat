//! Audio-code quantizer (`get_output_from_indices` FSQ implicit codes + project_out) and 25 Hz detokenizer.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::blocks::EncoderLayer;
use super::math::{fsq_implicit_code, linear, rms_norm};
use super::weights::{load_encoder_layer, load_linear_pair, load_tensor_recorded};

const POOL_WINDOW: usize = 5;
const DETOK_NORM_EPS: f64 = 1.1920928955078125e-7;

/// Audio code quantizer holding FSQ implicit codebook and output projection (`project_out`).
#[derive(Debug)]
pub struct AudioCodeQuantizer {
    pub(crate) codebook_table: Tensor,
    pub(crate) project_out_w: Tensor,
    pub(crate) project_out_b: Tensor,
    /// Remaining 30 loaded `tokenizer` tensors retained for strict key accounting.
    pub(crate) extra_loaded_tensors: Vec<Tensor>,
}

impl AudioCodeQuantizer {
    /// Loads all 32 `tokenizer` bucket tensors (30 aux into `extra_loaded_tensors` plus 2 `project_out`).
    pub fn load_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        let mut extra: Vec<Tensor> = Vec::with_capacity(30);
        let base = "model.diffusion_model.tokenizer.";
        let push_lin = |trk: &mut StrictLoadTracker,
                        wname: &str,
                        bname: Option<&str>,
                        extra: &mut Vec<Tensor>|
         -> Result<()> {
            let (w, b) = load_linear_pair(
                source,
                trk,
                &format!("{base}{wname}"),
                bname.map(|x| format!("{base}{x}")).as_deref(),
                device,
            )?;
            extra.push(w);
            if let Some(bb) = b {
                extra.push(bb);
            }
            Ok(())
        };
        push_lin(
            tracker,
            "audio_acoustic_proj.weight",
            Some("audio_acoustic_proj.bias"),
            &mut extra,
        )?;
        push_lin(
            tracker,
            "attention_pooler.embed_tokens.weight",
            Some("attention_pooler.embed_tokens.bias"),
            &mut extra,
        )?;
        extra.push(load_tensor_recorded(
            source,
            tracker,
            &format!("{base}attention_pooler.norm.weight"),
            device,
        )?);
        extra.push(load_tensor_recorded(
            source,
            tracker,
            &format!("{base}attention_pooler.special_token"),
            device,
        )?);
        for l in 0..2 {
            let lp = format!("{base}attention_pooler.layers.{l}.");
            for sub in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                extra.push(load_tensor_recorded(
                    source,
                    tracker,
                    &format!("{lp}{sub}"),
                    device,
                )?);
            }
        }
        push_lin(
            tracker,
            "quantizer.project_in.weight",
            Some("quantizer.project_in.bias"),
            &mut extra,
        )?;
        if extra.len() != 30 {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "expected 30 auxiliary tokenizer tensors, loaded {}",
                    extra.len()
                ),
            });
        }
        let (pw, pb) = load_linear_pair(
            source,
            tracker,
            &format!("{base}quantizer.project_out.weight"),
            Some(&format!("{base}quantizer.project_out.bias")),
            device,
        )?;
        let project_out_b = pb.ok_or_else(|| Error::WeightsInvalid {
            detail: "quantizer project_out bias missing".to_string(),
        })?;
        let mut cb_flat = Vec::with_capacity(64_000 * 6);
        for idx in 0..64_000u32 {
            cb_flat.extend_from_slice(&fsq_implicit_code(idx)?);
        }
        let codebook_table = Tensor::from_vec(cb_flat, (64_000, 6), device)?;
        Ok(Self {
            codebook_table,
            project_out_w: pw,
            project_out_b,
            extra_loaded_tensors: extra,
        })
    }

    /// Maps discrete audio codes `[B, T_codes]` into continuous 5 Hz hidden states `[B, T_codes, 2048]`.
    pub fn codes_to_embeddings(&self, audio_codes: &Tensor) -> Result<Tensor> {
        let _ = self.extra_loaded_tensors.len();
        if audio_codes.rank() != 2 {
            return Err(Error::validation(
                "audio_codes tensor must have shape [B, T_codes]",
            ));
        }
        let b = audio_codes.dims()[0];
        let t = audio_codes.dims()[1];
        if b == 0 || t == 0 {
            return Err(Error::validation("audio_codes dimensions must be positive"));
        }
        let u_vals = audio_codes
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        if u_vals.iter().any(|&v| v >= 64_000) {
            return Err(Error::validation(
                "audio code index out of FSQ codebook bounds",
            ));
        }
        let idx_t = Tensor::from_vec(u_vals, b * t, &self.device_or_cpu())?;
        let codes6 = self
            .codebook_table
            .index_select(&idx_t, 0)?
            .reshape((b, t, 6))?;
        linear(&codes6, &self.project_out_w, Some(&self.project_out_b))
    }

    fn device_or_cpu(&self) -> Device {
        self.codebook_table.device().clone()
    }
}

/// Audio token detokenizer expanding 5 Hz code embeddings to 25 Hz `64`-channel latent hints.
#[derive(Debug)]
pub struct AudioTokenDetokenizer {
    pub(crate) embed_w: Tensor,
    pub(crate) embed_b: Tensor,
    pub(crate) special_tokens: Tensor,
    pub(crate) layers: Vec<EncoderLayer>,
    pub(crate) norm_w: Tensor,
    pub(crate) proj_out_w: Tensor,
    pub(crate) proj_out_b: Tensor,
}

impl AudioTokenDetokenizer {
    /// Loads detokenizer weights (`detokenizer` 28 keys) strictly.
    pub fn load_from_source(
        source: &SafetensorsSource,
        tracker: &mut StrictLoadTracker,
        device: &Device,
    ) -> Result<Self> {
        let base = "model.diffusion_model.detokenizer.";
        let (embed_w, eb) = load_linear_pair(
            source,
            tracker,
            &format!("{base}embed_tokens.weight"),
            Some(&format!("{base}embed_tokens.bias")),
            device,
        )?;
        let embed_b = eb.ok_or_else(|| Error::WeightsInvalid {
            detail: "detokenizer embed_tokens bias missing".to_string(),
        })?;
        let special_tokens =
            load_tensor_recorded(source, tracker, &format!("{base}special_tokens"), device)?;
        let mut layers = Vec::with_capacity(2);
        for l in 0..2 {
            let lp = format!("{base}layers.{l}.");
            layers.push(load_encoder_layer(source, tracker, &lp, 16, 8, device)?);
        }
        let norm_w = load_tensor_recorded(source, tracker, &format!("{base}norm.weight"), device)?;
        let (proj_out_w, pb) = load_linear_pair(
            source,
            tracker,
            &format!("{base}proj_out.weight"),
            Some(&format!("{base}proj_out.bias")),
            device,
        )?;
        let proj_out_b = pb.ok_or_else(|| Error::WeightsInvalid {
            detail: "detokenizer proj_out bias missing".to_string(),
        })?;
        Ok(Self {
            embed_w,
            embed_b,
            special_tokens,
            layers,
            norm_w,
            proj_out_w,
            proj_out_b,
        })
    }

    /// Expands `[B, T_codes, 2048]` to `[B, T_codes * 5, 64]` via repeat + special tokens, 2 layers and projection.
    pub fn forward(&self, lm_hints_5hz: &Tensor) -> Result<Tensor> {
        if lm_hints_5hz.rank() != 3 {
            return Err(Error::validation(
                "detokenizer input must be rank 3 [B,T,hidden]",
            ));
        }
        let b = lm_hints_5hz.dims()[0];
        let t = lm_hints_5hz.dims()[1];
        let d = lm_hints_5hz.dims()[2];
        if b == 0 || t == 0 {
            return Err(Error::validation("detokenizer input dims must be positive"));
        }
        let emb = linear(lm_hints_5hz, &self.embed_w, Some(&self.embed_b))?;
        let pw = self.special_tokens.dims()[1];
        if pw != POOL_WINDOW {
            return Err(Error::validation("detokenizer pool window mismatch"));
        }
        let col = emb.unsqueeze(2)?;
        let parts: Vec<&Tensor> = (0..pw).map(|_| &col).collect();
        let stacked = Tensor::cat(&parts, 2)?;
        let st_b = self
            .special_tokens
            .to_dtype(DType::F32)?
            .reshape((1, 1, pw, d))?;
        let x_win = stacked
            .to_dtype(DType::F32)?
            .broadcast_add(&st_b)?
            .reshape((b * t, pw, d))?;
        let mut h = x_win;
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        let hn = rms_norm(&h, &self.norm_w, DETOK_NORM_EPS)?;
        let out = linear(&hn, &self.proj_out_w, Some(&self.proj_out_b))?.contiguous()?;
        let out_c = self.proj_out_w.dims()[0];
        Ok(out.reshape((b, t * pw, out_c))?)
    }
}
