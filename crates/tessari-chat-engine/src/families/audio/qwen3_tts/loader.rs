//! Loader for offline 12 Hz codec decoder weights from packed GGUF source.

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::gguf::GgufSource;

use super::codec::{
    CodecResBlock, CodecResUnit, CodecUpsample, CodecWeights, QuantizerTables,
    SpeechTokenizerConfig,
};
use super::layers::normalize_codebook;

fn load_t(source: &GgufSource, suffix: &str, device: &Device) -> Result<Tensor> {
    source.tensor(&format!("speech_tokenizer_weights/{suffix}"), device)
}

fn load_table_pair(
    source: &GgufSource,
    base: &str,
    layers_n: usize,
    device: &Device,
) -> Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(layers_n);
    for i in 0..layers_n {
        let p = format!("{base}.vq.layers.{i}._codebook");
        let es = load_t(source, &format!("{p}.embedding_sum"), device)?;
        let cu = load_t(source, &format!("{p}.cluster_usage"), device)?;
        out.push(normalize_codebook(&es, &cu)?);
    }
    Ok(out)
}

fn load_upsample(source: &GgufSource, i: usize, device: &Device) -> Result<CodecUpsample> {
    let p = format!("decoder.upsample.{i}");
    Ok(CodecUpsample {
        up_w: load_t(source, &format!("{p}.0.conv.weight"), device)?,
        up_b: load_t(source, &format!("{p}.0.conv.bias"), device)?,
        dw_w: load_t(source, &format!("{p}.1.dwconv.conv.weight"), device)?,
        dw_b: load_t(source, &format!("{p}.1.dwconv.conv.bias"), device)?,
        ln_w: load_t(source, &format!("{p}.1.norm.weight"), device)?,
        ln_b: load_t(source, &format!("{p}.1.norm.bias"), device)?,
        pw1_w: load_t(source, &format!("{p}.1.pwconv1.weight"), device)?,
        pw1_b: load_t(source, &format!("{p}.1.pwconv1.bias"), device)?,
        pw2_w: load_t(source, &format!("{p}.1.pwconv2.weight"), device)?,
        pw2_b: load_t(source, &format!("{p}.1.pwconv2.bias"), device)?,
        gamma: load_t(source, &format!("{p}.1.gamma"), device)?,
    })
}

fn load_block(source: &GgufSource, i: usize, device: &Device) -> Result<CodecResBlock> {
    let p = format!("decoder.decoder.{}.block", i.saturating_add(1));
    let mut units = Vec::with_capacity(3);
    for u in 0..3usize {
        let up = format!("{p}.{}", u.saturating_add(2));
        units.push(CodecResUnit {
            a1: load_t(source, &format!("{up}.act1.alpha"), device)?,
            b1: load_t(source, &format!("{up}.act1.beta"), device)?,
            a2: load_t(source, &format!("{up}.act2.alpha"), device)?,
            b2: load_t(source, &format!("{up}.act2.beta"), device)?,
            c1_w: load_t(source, &format!("{up}.conv1.conv.weight"), device)?,
            c1_b: load_t(source, &format!("{up}.conv1.conv.bias"), device)?,
            c2_w: load_t(source, &format!("{up}.conv2.conv.weight"), device)?,
            c2_b: load_t(source, &format!("{up}.conv2.conv.bias"), device)?,
        });
    }
    Ok(CodecResBlock {
        alpha0: load_t(source, &format!("{p}.0.alpha"), device)?,
        beta0: load_t(source, &format!("{p}.0.beta"), device)?,
        up_w: load_t(source, &format!("{p}.1.conv.weight"), device)?,
        up_b: load_t(source, &format!("{p}.1.conv.bias"), device)?,
        units,
    })
}

/// Load all 269 expected 12 Hz codec decoder tensors into a `CodecWeights` bundle.
pub(crate) fn load_codec_weights(
    source: &GgufSource,
    cfg: &SpeechTokenizerConfig,
    device: &Device,
) -> Result<CodecWeights> {
    let dc = &cfg.decoder_config;
    if dc.codebook_dim == 0 || !dc.codebook_dim.is_multiple_of(2) {
        return Err(Error::validation("codebook_dim must be positive and even"));
    }
    let split = dc.codebook_dim / 2;
    let of_raw = load_t(
        source,
        "decoder.quantizer.rvq_first.output_proj.weight",
        device,
    )?;
    let or_raw = load_t(
        source,
        "decoder.quantizer.rvq_rest.output_proj.weight",
        device,
    )?;
    let of_w = of_raw.reshape((of_raw.dims()[0], split))?;
    let or_w = or_raw.reshape((or_raw.dims()[0], split))?;

    let rvq_first = load_table_pair(
        source,
        "decoder.quantizer.rvq_first",
        dc.num_semantic_quantizers,
        device,
    )?;
    let n_rest = dc.num_quantizers.saturating_sub(dc.num_semantic_quantizers);
    let rvq_rest = load_table_pair(source, "decoder.quantizer.rvq_rest", n_rest, device)?;

    let mut ln1 = Vec::new();
    let mut ln2 = Vec::new();
    let mut qw = Vec::new();
    let mut kw = Vec::new();
    let mut vw = Vec::new();
    let mut ow = Vec::new();
    let mut ascale = Vec::new();
    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut down = Vec::new();
    let mut mscale = Vec::new();
    for l in 0..dc.num_hidden_layers {
        let p = format!("decoder.pre_transformer.layers.{l}");
        ln1.push(load_t(
            source,
            &format!("{p}.input_layernorm.weight"),
            device,
        )?);
        ln2.push(load_t(
            source,
            &format!("{p}.post_attention_layernorm.weight"),
            device,
        )?);
        qw.push(load_t(
            source,
            &format!("{p}.self_attn.q_proj.weight"),
            device,
        )?);
        kw.push(load_t(
            source,
            &format!("{p}.self_attn.k_proj.weight"),
            device,
        )?);
        vw.push(load_t(
            source,
            &format!("{p}.self_attn.v_proj.weight"),
            device,
        )?);
        ow.push(load_t(
            source,
            &format!("{p}.self_attn.o_proj.weight"),
            device,
        )?);
        ascale.push(load_t(
            source,
            &format!("{p}.self_attn_layer_scale.scale"),
            device,
        )?);
        gate.push(load_t(
            source,
            &format!("{p}.mlp.gate_proj.weight"),
            device,
        )?);
        up.push(load_t(source, &format!("{p}.mlp.up_proj.weight"), device)?);
        down.push(load_t(
            source,
            &format!("{p}.mlp.down_proj.weight"),
            device,
        )?);
        mscale.push(load_t(
            source,
            &format!("{p}.mlp_layer_scale.scale"),
            device,
        )?);
    }

    let mut upsamples = Vec::new();
    for i in 0..dc.upsampling_ratios.len() {
        upsamples.push(load_upsample(source, i, device)?);
    }
    let mut blocks = Vec::new();
    for i in 0..dc.upsample_rates.len() {
        blocks.push(load_block(source, i, device)?);
    }
    let fi = dc.upsample_rates.len().saturating_add(1);

    Ok(CodecWeights {
        quant: QuantizerTables {
            rvq_first,
            rvq_rest,
            out_first_w: of_w,
            out_rest_w: or_w,
        },
        pre_conv_w: load_t(source, "decoder.pre_conv.conv.weight", device)?,
        pre_conv_b: load_t(source, "decoder.pre_conv.conv.bias", device)?,
        in_proj_w: load_t(source, "decoder.pre_transformer.input_proj.weight", device)?,
        in_proj_b: load_t(source, "decoder.pre_transformer.input_proj.bias", device)?,
        ln1,
        ln2,
        qw,
        kw,
        vw,
        ow,
        ascale,
        gate,
        up,
        down,
        mscale,
        post_norm: load_t(source, "decoder.pre_transformer.norm.weight", device)?,
        out_proj_w: load_t(source, "decoder.pre_transformer.output_proj.weight", device)?,
        out_proj_b: load_t(source, "decoder.pre_transformer.output_proj.bias", device)?,
        upsamples,
        dec0_w: load_t(source, "decoder.decoder.0.conv.weight", device)?,
        dec0_b: load_t(source, "decoder.decoder.0.conv.bias", device)?,
        blocks,
        final_alpha: load_t(source, &format!("decoder.decoder.{fi}.alpha"), device)?,
        final_beta: load_t(source, &format!("decoder.decoder.{fi}.beta"), device)?,
        final_w: load_t(
            source,
            &format!("decoder.decoder.{}.conv.weight", fi.saturating_add(1)),
            device,
        )?,
        final_b: load_t(
            source,
            &format!("decoder.decoder.{}.conv.bias", fi.saturating_add(1)),
            device,
        )?,
    })
}
