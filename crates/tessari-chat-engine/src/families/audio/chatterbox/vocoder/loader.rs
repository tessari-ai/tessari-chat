//! Strict 328-tensor `mel2wav.*` loader with weight-norm merge at load and zero allowlist exemptions.

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};

use super::blocks::{ResBlockW, ResConvTriple, SourceDownW};
use super::f0::F0Predictor;
use super::{expected_mel2wav_keys, validate_mel2wav_key_set, HiftVocoder};
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{merge_weight_norm, ConvW};
use crate::weights::{PtCheckpoint, StrictLoadTracker};

fn pt_f32(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    key: &str,
    dev: &Device,
) -> Result<Tensor> {
    let t = pt.tensor(key, dev)?.to_dtype(DType::F32)?;
    tr.record_loaded(key)?;
    Ok(t)
}

fn load_wn_conv(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    prefix: &str,
    dev: &Device,
) -> Result<ConvW> {
    let base = format!("{prefix}.parametrizations.weight");
    let g = pt_f32(pt, tr, &format!("{base}.original0"), dev)?;
    let v = pt_f32(pt, tr, &format!("{base}.original1"), dev)?;
    let w = merge_weight_norm(&g, &v)?.to_device(dev)?;
    let b = pt_f32(pt, tr, &format!("{prefix}.bias"), dev)?;
    Ok(ConvW { w, b: Some(b) })
}

fn load_alpha(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    key: &str,
    dev: &Device,
) -> Result<Tensor> {
    pt_f32(pt, tr, key, dev)
}

fn load_resblock(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    prefix: &str,
    dev: &Device,
) -> Result<ResBlockW> {
    let mut items = Vec::with_capacity(3);
    for j in 0..3 {
        let dil = [1usize, 3, 5][j];
        let c1 = load_wn_conv(pt, tr, &format!("{prefix}.convs1.{j}"), dev)?;
        let k = c1.w.dims()[2];
        let a1 = load_alpha(pt, tr, &format!("{prefix}.activations1.{j}.alpha"), dev)?;
        let c2 = load_wn_conv(pt, tr, &format!("{prefix}.convs2.{j}"), dev)?;
        let a2 = load_alpha(pt, tr, &format!("{prefix}.activations2.{j}.alpha"), dev)?;
        items.push(ResConvTriple {
            c1,
            a1,
            c2,
            a2,
            dil,
            k,
        });
    }
    Ok(ResBlockW { items })
}

pub(crate) fn load_vocoder_from_s3gen_pt(
    path: impl AsRef<std::path::Path>,
    device: &Device,
) -> Result<HiftVocoder> {
    let pt = PtCheckpoint::open(path)?;
    let source: BTreeSet<String> = pt
        .tensor_paths()
        .into_iter()
        .filter(|k| k.starts_with("mel2wav."))
        .collect();
    validate_mel2wav_key_set(&source)?;
    let mut tr = StrictLoadTracker::new(expected_mel2wav_keys(), source);

    let conv_pre = load_wn_conv(&pt, &mut tr, "mel2wav.conv_pre", device)?;
    let conv_post = load_wn_conv(&pt, &mut tr, "mel2wav.conv_post", device)?;

    let mut ups_w = Vec::with_capacity(3);
    let mut ups_b = Vec::with_capacity(3);
    let mut ups_stride = Vec::with_capacity(3);
    for (i, u) in [8usize, 5, 3].into_iter().enumerate() {
        let cw = load_wn_conv(&pt, &mut tr, &format!("mel2wav.ups.{i}"), device)?;
        ups_w.push(cw.w);
        ups_b.push(cw.b.ok_or_else(|| Error::WeightsInvalid {
            detail: format!("ups.{i} missing bias"),
        })?);
        ups_stride.push(u);
    }

    let mut sd = Vec::with_capacity(3);
    for (i, u) in [15usize, 3, 1].into_iter().enumerate() {
        let w = pt_f32(
            &pt,
            &mut tr,
            &format!("mel2wav.source_downs.{i}.weight"),
            device,
        )?;
        let b = pt_f32(
            &pt,
            &mut tr,
            &format!("mel2wav.source_downs.{i}.bias"),
            device,
        )?;
        let (stride, pad) = if u == 1 { (1, 0) } else { (u, u / 2) };
        sd.push(SourceDownW {
            cw: ConvW { w, b: Some(b) },
            stride,
            pad,
        });
    }

    let mut resblocks = Vec::with_capacity(9);
    for i in 0..9 {
        resblocks.push(load_resblock(
            &pt,
            &mut tr,
            &format!("mel2wav.resblocks.{i}"),
            device,
        )?);
    }

    let mut source_resblocks = Vec::with_capacity(3);
    for i in 0..3 {
        source_resblocks.push(load_resblock(
            &pt,
            &mut tr,
            &format!("mel2wav.source_resblocks.{i}"),
            device,
        )?);
    }

    let mut f0_convs = Vec::with_capacity(5);
    for idx in [0usize, 2, 4, 6, 8] {
        f0_convs.push(load_wn_conv(
            &pt,
            &mut tr,
            &format!("mel2wav.f0_predictor.condnet.{idx}"),
            device,
        )?);
    }
    let f0 = F0Predictor {
        convs: f0_convs,
        clf_w: pt_f32(
            &pt,
            &mut tr,
            "mel2wav.f0_predictor.classifier.weight",
            device,
        )?,
        clf_b: pt_f32(&pt, &mut tr, "mel2wav.f0_predictor.classifier.bias", device)?,
    };

    let l_sin_w = pt_f32(&pt, &mut tr, "mel2wav.m_source.l_linear.weight", device)?;
    let l_sin_b = pt_f32(&pt, &mut tr, "mel2wav.m_source.l_linear.bias", device)?;

    if tr.loaded_count() != 328 {
        return Err(Error::WeightsInvalid {
            detail: format!("mel2wav loaded {} != 328", tr.loaded_count()),
        });
    }
    tr.finish(&[])?;
    Ok(HiftVocoder {
        device: device.clone(),
        loaded_count: tr.loaded_count(),
        conv_pre,
        conv_post,
        ups_w,
        ups_b,
        ups_stride,
        sd,
        source_resblocks,
        resblocks,
        f0,
        l_sin_w,
        l_sin_b,
    })
}
