//! Shared deterministic tiny tensor fixtures for Qwen3-TTS unit tests.

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};

use super::codec::{CodecResBlock, CodecResUnit, CodecUpsample, CodecWeights, QuantizerTables};
use super::{SpeechDecoderConfig, SpeechTokenizerConfig};

pub(super) type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn u32i(x: usize) -> u32 {
    u32::try_from(x).unwrap_or(0)
}

fn qt_or<T>(r: candle_core::Result<T>) -> Result<T> {
    r.map_err(Error::from)
}

fn wmat(out_c: usize, in_c: usize, seed: usize, dev: &Device) -> Result<Tensor> {
    let mut v = Vec::with_capacity(out_c * in_c);
    for i in 0..out_c * in_c {
        let x = (i as f32) * 0.37 + (seed as f32) * 0.91;
        v.push(x.sin() * 0.2);
    }
    qt_or(Tensor::from_vec(v, (out_c, in_c), dev))
}

fn wconv3(a: usize, b: usize, k: usize, seed: usize, dev: &Device) -> Result<Tensor> {
    let mut v = Vec::with_capacity(a * b * k);
    for i in 0..a * b * k {
        let x = (i as f32) * 0.23 + (seed as f32) * 0.51;
        v.push(x.cos() * 0.2);
    }
    qt_or(Tensor::from_vec(v, (a, b, k), dev))
}

pub(super) fn vec1(n: usize, val: f32, dev: &Device) -> Result<Tensor> {
    qt_or(Tensor::from_vec(vec![val; n], (n,), dev))
}

pub(super) fn tiny_st_cfg() -> SpeechTokenizerConfig {
    SpeechTokenizerConfig {
        model_type: "qwen3_tts_tokenizer_12hz".to_string(),
        input_sample_rate: 24_000,
        output_sample_rate: 24_000,
        decode_upsample_rate: 8,
        encode_downsample_rate: 8,
        decoder_config: SpeechDecoderConfig {
            num_quantizers: 4,
            num_semantic_quantizers: 1,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            head_dim: 4,
            hidden_size: 16,
            latent_dim: 8,
            codebook_size: 8,
            codebook_dim: 4,
            vector_quantization_hidden_dimension: 2,
            sliding_window: 3,
            upsample_rates: vec![2, 2],
            upsampling_ratios: vec![2],
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
    }
}

pub(super) fn quant_tables(dev: &Device) -> Res<QuantizerTables> {
    let mut f0 = Vec::new();
    for c in 0..8u32 {
        let x = (c + 1) as f32;
        f0.extend([x, 2.0 * x]);
    }
    let mut rest = Vec::new();
    for j in 0..3usize {
        let mut tv = Vec::new();
        for c in 0..8u32 {
            let x = (c + 1) as f32;
            let m = (j + 1) as f32;
            tv.extend([m * x, -m]);
        }
        rest.push(qt_or(Tensor::from_vec(tv, (8, 2), dev))?);
    }
    let w_first = qt_or(Tensor::from_vec(
        vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0],
        (4, 2),
        dev,
    ))?;
    let w_rest = qt_or(Tensor::from_vec(
        vec![0.0f32, 1.0, 1.0, 0.0, 2.0, -1.0, 1.0, -2.0],
        (4, 2),
        dev,
    ))?;
    Ok(QuantizerTables {
        rvq_first: vec![qt_or(Tensor::from_vec(f0, (8, 2), dev))?],
        rvq_rest: rest,
        out_first_w: w_first,
        out_rest_w: w_rest,
    })
}

fn unit_set(cout: usize, seed: usize, dev: &Device) -> Res<CodecResUnit> {
    Ok(CodecResUnit {
        a1: vec1(cout, 0.0, dev)?,
        b1: vec1(cout, 0.0, dev)?,
        a2: vec1(cout, 0.0, dev)?,
        b2: vec1(cout, 0.0, dev)?,
        c1_w: wconv3(cout, cout, 7, seed, dev)?,
        c1_b: vec1(cout, 0.0, dev)?,
        c2_w: wconv3(cout, cout, 1, seed + 5, dev)?,
        c2_b: vec1(cout, 0.0, dev)?,
    })
}

pub(super) fn tiny_weights(dev: &Device) -> Res<CodecWeights> {
    let cfg = tiny_st_cfg();
    let dc = &cfg.decoder_config;
    let h = dc.hidden_size;
    let lat = dc.latent_dim;
    let mut tables = quant_tables(dev)?;
    tables.out_first_w = wmat(h, 2, 11, dev)?;
    tables.out_rest_w = wmat(h, 2, 12, dev)?;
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
        ln1.push(vec1(h, 1.0, dev)?);
        ln2.push(vec1(h, 1.0, dev)?);
        qw.push(wmat(16, h, 20 + l, dev)?);
        kw.push(wmat(16, h, 21 + l, dev)?);
        vw.push(wmat(16, h, 22 + l, dev)?);
        ow.push(wmat(h, 16, 23 + l, dev)?);
        ascale.push(vec1(h, 1.0, dev)?);
        gate.push(wmat(32, h, 24 + l, dev)?);
        up.push(wmat(32, h, 25 + l, dev)?);
        down.push(wmat(h, 32, 26 + l, dev)?);
        mscale.push(vec1(h, 1.0, dev)?);
    }
    let mut ups = Vec::new();
    for _ in 0..dc.upsampling_ratios.len() {
        ups.push(CodecUpsample {
            up_w: wconv3(lat, lat, 2, 31, dev)?,
            up_b: vec1(lat, 0.0, dev)?,
            dw_w: wconv3(lat, 1, 7, 32, dev)?,
            dw_b: vec1(lat, 0.0, dev)?,
            ln_w: vec1(lat, 1.0, dev)?,
            ln_b: vec1(lat, 0.0, dev)?,
            pw1_w: wmat(16, lat, 33, dev)?,
            pw1_b: vec1(16, 0.0, dev)?,
            pw2_w: wmat(lat, 16, 34, dev)?,
            pw2_b: vec1(lat, 0.0, dev)?,
            gamma: vec1(lat, 0.1, dev)?,
        });
    }
    let mut blocks = Vec::new();
    for (i, _s) in dc.upsample_rates.iter().enumerate() {
        let cin = 32 / (1usize << i);
        let cout = cin / 2;
        let mut units = Vec::new();
        for u in 0..3usize {
            units.push(unit_set(cout, 40 + u + i * 10, dev)?);
        }
        blocks.push(CodecResBlock {
            alpha0: vec1(cin, 0.0, dev)?,
            beta0: vec1(cin, 0.0, dev)?,
            up_w: wconv3(cin, cout, 4, 50 + i, dev)?,
            up_b: vec1(cout, 0.0, dev)?,
            units,
        });
    }
    Ok(CodecWeights {
        quant: tables,
        pre_conv_w: wconv3(lat, h, 3, 60, dev)?,
        pre_conv_b: vec1(lat, 0.0, dev)?,
        in_proj_w: wmat(h, lat, 61, dev)?,
        in_proj_b: vec1(h, 0.0, dev)?,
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
        post_norm: vec1(h, 1.0, dev)?,
        out_proj_w: wmat(lat, h, 62, dev)?,
        out_proj_b: vec1(lat, 0.0, dev)?,
        upsamples: ups,
        dec0_w: wconv3(32, lat, 7, 63, dev)?,
        dec0_b: vec1(32, 0.0, dev)?,
        blocks,
        final_alpha: vec1(8, 0.0, dev)?,
        final_beta: vec1(8, 0.0, dev)?,
        final_w: wconv3(1, 8, 7, 64, dev)?,
        final_b: vec1(1, 0.0, dev)?,
    })
}
