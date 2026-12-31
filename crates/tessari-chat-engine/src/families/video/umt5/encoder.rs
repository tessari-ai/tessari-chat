//! Layer-streaming UMT5 encoder over `SafetensorsSource` with strict tracker accounting.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

use super::blocks::{
    attention_from_qkv, attention_mask_additive, gelu_tanh_mul, relative_bias_from_table,
    t5_layer_norm,
};
use super::config::Umt5Config;
use super::tokenizer::{EncodedPrompt, Umt5Tokenizer};
use super::weights::{
    gather_shared_embedding_rows, streaming_fp8_linear, umt5_expected_and_source_keys,
};

const UMT5_UNUSED_ALLOW_PREFIXES: &[&str] = &["scaled_fp8"];

#[derive(Clone, Debug)]
/// Typed `Umt5Encoder` definition used by the video inference pipeline.
pub struct Umt5Encoder {
    /// Value of `config` (config) for this type.
    pub config: Umt5Config,
    /// Value of `device` (device) for this type.
    pub device: Device,
}

impl Umt5Encoder {
    /// Runs `new` (new) with typed inputs and `Result` error propagation.
    pub fn new(config: Umt5Config, device: Device) -> Result<Self> {
        if config.num_layers == 0
            || config.num_heads == 0
            || config.d_kv == 0
            || config.d_model == 0
            || config.d_ff == 0
        {
            return Err(Error::validation(
                "umt5 config dimensions and layers must be positive",
            ));
        }
        config.inner_dim()?;
        Ok(Self { config, device })
    }

    pub(crate) fn encode_prompt(
        &self,
        source: &SafetensorsSource,
        enc: &EncodedPrompt,
        tracker: &mut StrictLoadTracker,
    ) -> Result<Tensor> {
        let l = enc.token_ids.len();
        if l == 0 || enc.attention_mask.len() != l || enc.weights.len() != l {
            return Err(Error::validation(
                "EncodedPrompt lengths inconsistent or empty",
            ));
        }
        let z1 = self.encode_core(source, &enc.token_ids, &enc.attention_mask, tracker)?;
        if !enc.has_non_unit_weights {
            return Ok(z1);
        }

        // Reference token-weight extrapolation against empty-prompt encoding (`gen_empty_tokens`).
        let mut empty_ids = vec![self.config.pad_token_id; l];
        empty_ids[0] = self.config.eos_token_id;
        let mut empty_mask = vec![0u32; l];
        empty_mask[0] = 1;
        let z_empty = self.encode_core(source, &empty_ids, &empty_mask, tracker)?;

        let d = self.config.d_model;
        let mut out = z1
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ze = z_empty
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for j in 0..l {
            let w = enc.weights.get(j).copied().unwrap_or(1.0);
            if w != 1.0 {
                for c in 0..d {
                    let idx = j * d + c;
                    if let (Some(o), Some(e)) = (out.get_mut(idx), ze.get(idx).copied()) {
                        *o = (*o - e) * w + e;
                    }
                }
            }
        }
        Ok(Tensor::from_vec(out, (1usize, l, d), &Device::Cpu)?.to_device(&self.device)?)
    }

    /// Runs `encode_text` (encode text) with typed inputs and `Result` error propagation.
    pub fn encode_text(
        &self,
        source: &SafetensorsSource,
        tokenizer: &Umt5Tokenizer,
        text: &str,
    ) -> Result<Tensor> {
        let enc = tokenizer.tokenize_padded(text)?;
        let all_keys = source.keys();
        let (expected, src_set) = umt5_expected_and_source_keys(&all_keys);
        let mut tracker = StrictLoadTracker::new(expected, src_set);
        tokenizer.mark_spiece_loaded(source, &mut tracker)?;
        let z = self.encode_prompt(source, &enc, &mut tracker)?;
        tracker.finish(UMT5_UNUSED_ALLOW_PREFIXES)?;
        Ok(z)
    }

    fn encode_core(
        &self,
        source: &SafetensorsSource,
        ids: &[u32],
        mask: &[u32],
        tracker: &mut StrictLoadTracker,
    ) -> Result<Tensor> {
        if ids.is_empty() || ids.len() != mask.len() {
            return Err(Error::validation(
                "encode_core ids/mask length mismatch or empty",
            ));
        }
        let mut x = gather_shared_embedding_rows(source, ids, self.config.d_model, &self.device)?;
        tracker.record_loaded("shared.weight")?;
        let l = ids.len();
        let mask_add = attention_mask_additive(mask, &self.device)?;
        let eps = self.config.layer_norm_epsilon;
        let heads = self.config.num_heads;
        let d_kv = self.config.d_kv;

        for b in 0..self.config.num_layers {
            let p = format!("encoder.block.{b}");
            let sa = format!("{p}.layer.0.SelfAttention");
            let ln0_key = format!("{p}.layer.0.layer_norm.weight");
            let rel_key = format!("{sa}.relative_attention_bias.weight");

            let ln0_w = source.tensor_as(&ln0_key, DType::F32, &self.device)?;
            tracker.record_loaded(&ln0_key)?;
            let rel_table = source.tensor_as(&rel_key, DType::F32, &self.device)?;
            tracker.record_loaded(&rel_key)?;
            let rel_bias = relative_bias_from_table(
                &rel_table,
                l,
                heads,
                self.config.relative_attention_num_buckets,
                self.config.relative_attention_max_distance,
                &self.device,
            )?;
            drop(rel_table);

            let h1 = t5_layer_norm(&x, &ln0_w, eps)?;
            let q = streaming_fp8_linear(&h1, source, &format!("{sa}.q"), tracker)?;
            let k = streaming_fp8_linear(&h1, source, &format!("{sa}.k"), tracker)?;
            let v = streaming_fp8_linear(&h1, source, &format!("{sa}.v"), tracker)?;
            let attn_pre = attention_from_qkv(&q, &k, &v, &mask_add, &rel_bias, heads, d_kv)?;
            drop(q);
            drop(k);
            drop(v);
            drop(rel_bias);
            let attn_out = streaming_fp8_linear(&attn_pre, source, &format!("{sa}.o"), tracker)?;
            drop(attn_pre);
            let x1 = x.broadcast_add(&attn_out)?;
            drop(attn_out);
            drop(x);

            let ln1_key = format!("{p}.layer.1.layer_norm.weight");
            let ln1_w = source.tensor_as(&ln1_key, DType::F32, &self.device)?;
            tracker.record_loaded(&ln1_key)?;
            let h2 = t5_layer_norm(&x1, &ln1_w, eps)?;
            drop(ln1_w);

            let dff = format!("{p}.layer.1.DenseReluDense");
            let w0 = streaming_fp8_linear(&h2, source, &format!("{dff}.wi_0"), tracker)?;
            let w1 = streaming_fp8_linear(&h2, source, &format!("{dff}.wi_1"), tracker)?;
            let mult = gelu_tanh_mul(&w0, &w1)?;
            drop(w0);
            drop(w1);
            drop(h2);
            let ff = streaming_fp8_linear(&mult, source, &format!("{dff}.wo"), tracker)?;
            drop(mult);
            let x_next = x1.broadcast_add(&ff)?;
            drop(x1);
            drop(ff);
            x = x_next;
            self.device.synchronize()?;
        }

        let fln_key = "encoder.final_layer_norm.weight";
        let fln_w = source.tensor_as(fln_key, DType::F32, &self.device)?;
        tracker.record_loaded(fln_key)?;
        let normed = t5_layer_norm(&x, &fln_w, eps)?;
        drop(x);
        drop(fln_w);
        let am_f: Vec<f32> = mask
            .iter()
            .map(|&m| if m == 0 { 0.0f32 } else { 1.0f32 })
            .collect();
        let am_t = Tensor::from_vec(am_f, (1usize, l, 1usize), &self.device)?;
        Ok(normed.broadcast_mul(&am_t)?.to_dtype(DType::F32)?)
    }
}
