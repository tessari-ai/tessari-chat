//! Strict `speaker_encoder.*` loader: 815 parameter/stat keys loaded, 122 `num_batches_tracked` allowlisted.

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};

use super::blocks::{
    CamDenseBlockW, CamDenseLayerW, CamLayerW, HeadW, Res2d, StatsDenseW, TdnnLayerW, TransitW,
};
use super::CampPlus;
use crate::error::{Error, Result};
use crate::families::audio::chatterbox::ops::{BnW, ConvW};
use crate::weights::{PtCheckpoint, StrictLoadTracker};

fn t_f32(pt: &PtCheckpoint, tr: &mut StrictLoadTracker, key: &str, dev: &Device) -> Result<Tensor> {
    let t = pt.tensor(key, dev)?.to_dtype(DType::F32)?;
    tr.record_loaded(key)?;
    Ok(t)
}

fn conv_nobias(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    prefix: &str,
    dev: &Device,
) -> Result<ConvW> {
    Ok(ConvW {
        w: t_f32(pt, tr, &format!("{prefix}.weight"), dev)?,
        b: None,
    })
}

fn conv_bias(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    prefix: &str,
    dev: &Device,
) -> Result<ConvW> {
    Ok(ConvW {
        w: t_f32(pt, tr, &format!("{prefix}.weight"), dev)?,
        b: Some(t_f32(pt, tr, &format!("{prefix}.bias"), dev)?),
    })
}

fn bn_affine(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    prefix: &str,
    dev: &Device,
) -> Result<BnW> {
    Ok(BnW {
        w: Some(t_f32(pt, tr, &format!("{prefix}.weight"), dev)?),
        b: Some(t_f32(pt, tr, &format!("{prefix}.bias"), dev)?),
        mean: t_f32(pt, tr, &format!("{prefix}.running_mean"), dev)?,
        var: t_f32(pt, tr, &format!("{prefix}.running_var"), dev)?,
    })
}

fn bn_noaffine(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    prefix: &str,
    dev: &Device,
) -> Result<BnW> {
    Ok(BnW {
        w: None,
        b: None,
        mean: t_f32(pt, tr, &format!("{prefix}.running_mean"), dev)?,
        var: t_f32(pt, tr, &format!("{prefix}.running_var"), dev)?,
    })
}

fn load_res2d(
    pt: &PtCheckpoint,
    tr: &mut StrictLoadTracker,
    prefix: &str,
    sh: usize,
    has_shortcut: bool,
    dev: &Device,
) -> Result<Res2d> {
    let shortcut = if has_shortcut {
        Some((
            conv_nobias(pt, tr, &format!("{prefix}.shortcut.0"), dev)?,
            bn_affine(pt, tr, &format!("{prefix}.shortcut.1"), dev)?,
        ))
    } else {
        None
    };
    Ok(Res2d {
        c1: conv_nobias(pt, tr, &format!("{prefix}.conv1"), dev)?,
        bn1: bn_affine(pt, tr, &format!("{prefix}.bn1"), dev)?,
        c2: conv_nobias(pt, tr, &format!("{prefix}.conv2"), dev)?,
        bn2: bn_affine(pt, tr, &format!("{prefix}.bn2"), dev)?,
        shortcut,
        sh,
    })
}

pub(crate) fn load_camp_from_s3gen_pt(
    path: impl AsRef<std::path::Path>,
    device: &Device,
) -> Result<CampPlus> {
    let pt = PtCheckpoint::open(path)?;
    let source: BTreeSet<String> = pt
        .tensor_paths()
        .into_iter()
        .filter(|k| k.starts_with("speaker_encoder."))
        .collect();
    CampPlus::validate_camp_key_sets(&source)?;
    let (expected_params, nbt_set) = CampPlus::expected_camp_key_sets();
    if nbt_set.len() != 122 {
        return Err(Error::WeightsInvalid {
            detail: format!(
                "expected 122 num_batches_tracked keys, got {}",
                nbt_set.len()
            ),
        });
    }
    let nbt_refs: Vec<&str> = nbt_set.iter().map(|s| s.as_str()).collect();
    let mut tr = StrictLoadTracker::new(expected_params, source);

    let head = HeadW {
        c1: conv_nobias(&pt, &mut tr, "speaker_encoder.head.conv1", device)?,
        bn1: bn_affine(&pt, &mut tr, "speaker_encoder.head.bn1", device)?,
        layer1: vec![
            load_res2d(
                &pt,
                &mut tr,
                "speaker_encoder.head.layer1.0",
                2,
                true,
                device,
            )?,
            load_res2d(
                &pt,
                &mut tr,
                "speaker_encoder.head.layer1.1",
                1,
                false,
                device,
            )?,
        ],
        layer2: vec![
            load_res2d(
                &pt,
                &mut tr,
                "speaker_encoder.head.layer2.0",
                2,
                true,
                device,
            )?,
            load_res2d(
                &pt,
                &mut tr,
                "speaker_encoder.head.layer2.1",
                1,
                false,
                device,
            )?,
        ],
        c2: conv_nobias(&pt, &mut tr, "speaker_encoder.head.conv2", device)?,
        bn2: bn_affine(&pt, &mut tr, "speaker_encoder.head.bn2", device)?,
    };

    let xp = "speaker_encoder.xvector";
    let tdnn = TdnnLayerW {
        conv: conv_nobias(&pt, &mut tr, &format!("{xp}.tdnn.linear"), device)?,
        bn: bn_affine(
            &pt,
            &mut tr,
            &format!("{xp}.tdnn.nonlinear.batchnorm"),
            device,
        )?,
        stride: 2,
        pad: 2,
        dil: 1,
    };

    let mut cam_blocks = Vec::with_capacity(3);
    let mut transits = Vec::with_capacity(3);
    for (b, n_layers, dil) in [(1usize, 12usize, 1usize), (2, 24, 2), (3, 16, 2)] {
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let lp = format!("{xp}.block{b}.tdnnd{}", i + 1);
            layers.push(CamDenseLayerW {
                bn1: bn_affine(&pt, &mut tr, &format!("{lp}.nonlinear1.batchnorm"), device)?,
                conv1: conv_nobias(&pt, &mut tr, &format!("{lp}.linear1"), device)?,
                bn2: bn_affine(&pt, &mut tr, &format!("{lp}.nonlinear2.batchnorm"), device)?,
                cam: CamLayerW {
                    linear_local: conv_nobias(
                        &pt,
                        &mut tr,
                        &format!("{lp}.cam_layer.linear_local"),
                        device,
                    )?,
                    linear1: conv_bias(&pt, &mut tr, &format!("{lp}.cam_layer.linear1"), device)?,
                    linear2: conv_bias(&pt, &mut tr, &format!("{lp}.cam_layer.linear2"), device)?,
                    dil,
                    pad: dil, // (k - 1) / 2 * dil with k = 3 -> pad == dil
                },
            });
        }
        cam_blocks.push(CamDenseBlockW { layers });
        transits.push(TransitW {
            bn: bn_affine(
                &pt,
                &mut tr,
                &format!("{xp}.transit{b}.nonlinear.batchnorm"),
                device,
            )?,
            conv: conv_nobias(&pt, &mut tr, &format!("{xp}.transit{b}.linear"), device)?,
        });
    }

    let tail = StatsDenseW {
        out_bn: bn_affine(
            &pt,
            &mut tr,
            &format!("{xp}.out_nonlinear.batchnorm"),
            device,
        )?,
        dense_conv: conv_nobias(&pt, &mut tr, &format!("{xp}.dense.linear"), device)?,
        dense_bn: bn_noaffine(
            &pt,
            &mut tr,
            &format!("{xp}.dense.nonlinear.batchnorm"),
            device,
        )?,
    };

    if tr.loaded_count() != 815 {
        return Err(Error::WeightsInvalid {
            detail: format!("camp loaded {} != 815", tr.loaded_count()),
        });
    }
    tr.finish(&nbt_refs)?;

    Ok(CampPlus {
        device: device.clone(),
        loaded_count: tr.loaded_count(),
        allowlisted_count: 122,
        head,
        tdnn,
        cam_blocks,
        transits,
        tail,
    })
}
