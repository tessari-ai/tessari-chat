//! Packed GGUF loaders for Qwen3 talker, code predictor and ECAPA speaker weights.

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::nn::Qwen3LayerWeights;
use crate::weights::gguf::GgufSource;
use crate::weights::StrictLoadTracker;

use super::predictor::PredictorWeights;
use super::speaker::{Conv1dW, EcapaBlockWeights, EcapaConfig, EcapaWeights};

pub(crate) struct TalkerWeights {
    pub codec_embedding: Tensor,
    pub text_embedding: Tensor,
    pub final_norm: Tensor,
    pub codec_head: Tensor,
    pub fc1_w: Tensor,
    pub fc1_b: Tensor,
    pub fc2_w: Tensor,
    pub fc2_b: Tensor,
    pub layers: Vec<Qwen3LayerWeights>,
}

fn fetch(
    src: &GgufSource,
    key: &str,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<Tensor> {
    let t = src.tensor(key, dev)?;
    tracker.record_loaded(key)?;
    Ok(t)
}

fn load_layer(
    src: &GgufSource,
    prefix: &str,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<Qwen3LayerWeights> {
    let mut g = |suffix: &str| fetch(src, &format!("{prefix}.{suffix}"), tracker, dev);
    Ok(Qwen3LayerWeights {
        input_ln: g("input_layernorm.weight")?,
        post_ln: g("post_attention_layernorm.weight")?,
        q_proj: g("self_attn.q_proj.weight")?,
        k_proj: g("self_attn.k_proj.weight")?,
        v_proj: g("self_attn.v_proj.weight")?,
        o_proj: g("self_attn.o_proj.weight")?,
        q_norm: g("self_attn.q_norm.weight")?,
        k_norm: g("self_attn.k_norm.weight")?,
        gate_proj: g("mlp.gate_proj.weight")?,
        up_proj: g("mlp.up_proj.weight")?,
        down_proj: g("mlp.down_proj.weight")?,
    })
}

pub(crate) fn load_talker_weights(
    src: &GgufSource,
    cfg: &super::config::Qwen3TtsConfig,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<TalkerWeights> {
    let t = &cfg.talker_config;
    let mw = "model_weights/talker";
    let mut layers = Vec::with_capacity(t.num_hidden_layers);
    for l in 0..t.num_hidden_layers {
        layers.push(load_layer(
            src,
            &format!("{mw}.model.layers.{l}"),
            tracker,
            dev,
        )?);
    }
    let tp = format!("{mw}.text_projection");
    Ok(TalkerWeights {
        codec_embedding: fetch(
            src,
            &format!("{mw}.model.codec_embedding.weight"),
            tracker,
            dev,
        )?,
        text_embedding: fetch(
            src,
            &format!("{mw}.model.text_embedding.weight"),
            tracker,
            dev,
        )?,
        final_norm: fetch(src, &format!("{mw}.model.norm.weight"), tracker, dev)?,
        codec_head: fetch(src, &format!("{mw}.codec_head.weight"), tracker, dev)?,
        fc1_w: fetch(src, &format!("{tp}.linear_fc1.weight"), tracker, dev)?,
        fc1_b: fetch(src, &format!("{tp}.linear_fc1.bias"), tracker, dev)?,
        fc2_w: fetch(src, &format!("{tp}.linear_fc2.weight"), tracker, dev)?,
        fc2_b: fetch(src, &format!("{tp}.linear_fc2.bias"), tracker, dev)?,
        layers,
    })
}

pub(crate) fn load_predictor_weights(
    src: &GgufSource,
    cfg: &super::config::Qwen3TtsConfig,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<PredictorWeights> {
    let t = &cfg.talker_config;
    let cp = &t.code_predictor_config;
    let base = format!("{}/talker.code_predictor", "model_weights");
    let need_proj = cp.hidden_size != t.hidden_size;
    let small_to_mtp_w = if need_proj {
        Some(fetch(
            src,
            &format!("{base}.small_to_mtp_projection.weight"),
            tracker,
            dev,
        )?)
    } else {
        None
    };
    let small_to_mtp_b = if need_proj {
        Some(fetch(
            src,
            &format!("{base}.small_to_mtp_projection.bias"),
            tracker,
            dev,
        )?)
    } else {
        None
    };
    let ng = t.num_code_groups.saturating_sub(1);
    let mut codec_embeddings = Vec::with_capacity(ng);
    let mut lm_heads = Vec::with_capacity(ng);
    for g in 0..ng {
        codec_embeddings.push(fetch(
            src,
            &format!("{base}.model.codec_embedding.{g}.weight"),
            tracker,
            dev,
        )?);
        lm_heads.push(fetch(
            src,
            &format!("{base}.lm_head.{g}.weight"),
            tracker,
            dev,
        )?);
    }
    let mut layers = Vec::with_capacity(cp.num_hidden_layers);
    for l in 0..cp.num_hidden_layers {
        layers.push(load_layer(
            src,
            &format!("{base}.model.layers.{l}"),
            tracker,
            dev,
        )?);
    }
    Ok(PredictorWeights {
        small_to_mtp_w,
        small_to_mtp_b,
        norm: fetch(src, &format!("{base}.model.norm.weight"), tracker, dev)?,
        layers,
        codec_embeddings,
        lm_heads,
    })
}

fn load_conv(
    src: &GgufSource,
    base_key: &str,
    out_c: usize,
    in_c: usize,
    k: usize,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<Conv1dW> {
    let w_raw = fetch(src, &format!("{base_key}.weight"), tracker, dev)?;
    let expect_elems = out_c
        .checked_mul(in_c)
        .and_then(|v| v.checked_mul(k))
        .ok_or_else(|| Error::WeightsInvalid {
            detail: "ecapa conv element count overflow".to_string(),
        })?;
    if w_raw.elem_count() != expect_elems {
        return Err(Error::WeightsInvalid {
            detail: format!("ecapa conv {base_key} shape mismatch"),
        });
    }
    let w = w_raw.reshape((out_c, in_c, k))?;
    let b_raw = fetch(src, &format!("{base_key}.bias"), tracker, dev)?;
    let b = b_raw.reshape((out_c,))?;
    Ok(Conv1dW { w, b })
}

pub(crate) fn load_ecapa_weights(
    src: &GgufSource,
    cfg: &EcapaConfig,
    tracker: &mut StrictLoadTracker,
    dev: &Device,
) -> Result<EcapaWeights> {
    if cfg.channels == 0 || cfg.scale < 2 || !cfg.channels.is_multiple_of(cfg.scale) {
        return Err(Error::validation("ecapa loader invalid scale/channels"));
    }
    let p = "model_weights/speaker_encoder";
    let c = cfg.channels;
    let se = cfg.se_channels;
    let w = c / cfg.scale;
    let m = cfg.mfa_channels;
    let input = load_conv(
        src,
        &format!("{p}.blocks.0.conv"),
        c,
        cfg.feature_dim,
        cfg.input_kernel,
        tracker,
        dev,
    )?;
    let mut blocks = Vec::with_capacity(3);
    for i in 0..3usize {
        let bp = format!("{p}.blocks.{}", i.saturating_add(1));
        let tdnn1 = load_conv(src, &format!("{bp}.tdnn1.conv"), c, c, 1, tracker, dev)?;
        let mut branches = Vec::with_capacity(cfg.scale.saturating_sub(1));
        for j in 0..cfg.scale.saturating_sub(1) {
            branches.push(load_conv(
                src,
                &format!("{bp}.res2net_block.blocks.{j}.conv"),
                w,
                w,
                cfg.kernels[i],
                tracker,
                dev,
            )?);
        }
        let tdnn2 = load_conv(src, &format!("{bp}.tdnn2.conv"), c, c, 1, tracker, dev)?;
        let se1 = load_conv(src, &format!("{bp}.se_block.conv1"), se, c, 1, tracker, dev)?;
        let se2 = load_conv(src, &format!("{bp}.se_block.conv2"), c, se, 1, tracker, dev)?;
        blocks.push(EcapaBlockWeights {
            tdnn1,
            branches,
            tdnn2,
            se1,
            se2,
        });
    }
    Ok(EcapaWeights {
        input,
        blocks,
        mfa: load_conv(
            src,
            &format!("{p}.mfa.conv"),
            m,
            c.saturating_mul(3),
            1,
            tracker,
            dev,
        )?,
        asp_tdnn: load_conv(
            src,
            &format!("{p}.asp.tdnn.conv"),
            cfg.attention_channels,
            m.saturating_mul(3),
            1,
            tracker,
            dev,
        )?,
        asp_conv: load_conv(
            src,
            &format!("{p}.asp.conv"),
            m,
            cfg.attention_channels,
            1,
            tracker,
            dev,
        )?,
        fc: load_conv(
            src,
            &format!("{p}.fc"),
            cfg.embedding_dim,
            m.saturating_mul(2),
            1,
            tracker,
            dev,
        )?,
    })
}
