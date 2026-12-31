//! Strict 292-tensor safetensors loader for multilingual T3 talker.

use std::collections::BTreeSet;
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use super::{
    block, cond, config, expected_t3_keys, validate_t3_key_set, T3Talker, T3_TENSOR_COUNT,
};
use crate::error::{Error, Result};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::StrictLoadTracker;

fn load_st(
    src: &SafetensorsSource,
    tr: &mut StrictLoadTracker,
    key: &str,
    device: &Device,
) -> Result<Tensor> {
    let t = src.tensor_as(key, DType::F32, device)?;
    tr.record_loaded(key)?;
    Ok(t)
}

impl T3Talker {
    /// Strictly loads all 292 tensors from `t3_mtl23ls_v2.safetensors` onto `device` with zero exemptions.
    pub fn load_from_safetensors(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let src = SafetensorsSource::open(path)?;
        let source_set: BTreeSet<String> = src.keys().into_iter().collect();
        validate_t3_key_set(&source_set)?;
        let mut tr = StrictLoadTracker::new(expected_t3_keys(), source_set);

        let mut blocks = Vec::with_capacity(30);
        for l in 0..30 {
            let p = format!("tfmr.layers.{l}");
            blocks.push(block::BlockWeights {
                in_ln_w: load_st(
                    &src,
                    &mut tr,
                    &format!("{p}.input_layernorm.weight"),
                    device,
                )?,
                q_w: load_st(
                    &src,
                    &mut tr,
                    &format!("{p}.self_attn.q_proj.weight"),
                    device,
                )?,
                k_w: load_st(
                    &src,
                    &mut tr,
                    &format!("{p}.self_attn.k_proj.weight"),
                    device,
                )?,
                v_w: load_st(
                    &src,
                    &mut tr,
                    &format!("{p}.self_attn.v_proj.weight"),
                    device,
                )?,
                o_w: load_st(
                    &src,
                    &mut tr,
                    &format!("{p}.self_attn.o_proj.weight"),
                    device,
                )?,
                post_ln_w: load_st(
                    &src,
                    &mut tr,
                    &format!("{p}.post_attention_layernorm.weight"),
                    device,
                )?,
                gate_w: load_st(&src, &mut tr, &format!("{p}.mlp.gate_proj.weight"), device)?,
                up_w: load_st(&src, &mut tr, &format!("{p}.mlp.up_proj.weight"), device)?,
                down_w: load_st(&src, &mut tr, &format!("{p}.mlp.down_proj.weight"), device)?,
            });
        }

        let ce = "cond_enc";
        let pa = format!("{ce}.perceiver.attn");
        let cond_w = cond::CondEncoderWeights {
            spkr_w: load_st(&src, &mut tr, &format!("{ce}.spkr_enc.weight"), device)?,
            spkr_b: load_st(&src, &mut tr, &format!("{ce}.spkr_enc.bias"), device)?,
            emo_w: load_st(
                &src,
                &mut tr,
                &format!("{ce}.emotion_adv_fc.weight"),
                device,
            )?,
            pre_q: load_st(
                &src,
                &mut tr,
                &format!("{ce}.perceiver.pre_attention_query"),
                device,
            )?,
            attn: cond::AttentionWeights {
                norm_w: load_st(&src, &mut tr, &format!("{pa}.norm.weight"), device)?,
                norm_b: load_st(&src, &mut tr, &format!("{pa}.norm.bias"), device)?,
                q_w: load_st(&src, &mut tr, &format!("{pa}.to_q.weight"), device)?,
                q_b: load_st(&src, &mut tr, &format!("{pa}.to_q.bias"), device)?,
                k_w: load_st(&src, &mut tr, &format!("{pa}.to_k.weight"), device)?,
                k_b: load_st(&src, &mut tr, &format!("{pa}.to_k.bias"), device)?,
                v_w: load_st(&src, &mut tr, &format!("{pa}.to_v.weight"), device)?,
                v_b: load_st(&src, &mut tr, &format!("{pa}.to_v.bias"), device)?,
                proj_w: load_st(&src, &mut tr, &format!("{pa}.proj_out.weight"), device)?,
                proj_b: load_st(&src, &mut tr, &format!("{pa}.proj_out.bias"), device)?,
            },
        };

        let final_norm_w = load_st(&src, &mut tr, "tfmr.norm.weight", device)?;
        let text_emb_w = load_st(&src, &mut tr, "text_emb.weight", device)?;
        let text_pos_w = load_st(&src, &mut tr, "text_pos_emb.emb.weight", device)?;
        let speech_emb_w = load_st(&src, &mut tr, "speech_emb.weight", device)?;
        let speech_pos_w = load_st(&src, &mut tr, "speech_pos_emb.emb.weight", device)?;
        let speech_head_w = load_st(&src, &mut tr, "speech_head.weight", device)?;
        let text_head_unused = load_st(&src, &mut tr, "text_head.weight", device)?;
        let embed_tokens_unused = load_st(&src, &mut tr, "tfmr.embed_tokens.weight", device)?;

        if tr.loaded_count() != T3_TENSOR_COUNT {
            return Err(Error::WeightsInvalid {
                detail: format!(
                    "t3 loaded count {} != {}",
                    tr.loaded_count(),
                    T3_TENSOR_COUNT
                ),
            });
        }
        tr.finish(&[])?;
        Ok(Self {
            blocks,
            cond_w,
            final_norm_w,
            text_emb_w,
            text_pos_w,
            speech_emb_w,
            speech_pos_w,
            speech_head_w,
            text_head_unused,
            embed_tokens_unused,
            cfg: config::default_t3_config()?,
            loaded_count: tr.loaded_count(),
            device: device.clone(),
        })
    }
}
