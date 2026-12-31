//! Strict key accounting, input validation refusals and non-merging LoRA tests.

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};

use super::test_support::{
    det_tensor, make_input, max_abs_diff, tiny_config, tiny_run_inputs, tiny_weights,
};
use super::{KvCacheMode, PrefixKvCache, Qwen21DiT};
use crate::error::{Error, Result};
use crate::ops::{LinearKind, LinearLayer};
use crate::weights::{LoraAdapter, LoraModel};

#[test]
fn dit_strict_keys_and_input_validation_refusals() -> Result<()> {
    let cfg = tiny_config();
    let weights = tiny_weights(&cfg)?;

    let mut missing = weights.clone();
    missing.remove("transformer_blocks.1.attn.to_q.weight");
    match Qwen21DiT::load_from_tensor_map(cfg.clone(), &missing, None, &Device::Cpu) {
        Err(e) => assert!(
            e.to_string()
                .contains("transformer_blocks.1.attn.to_q.weight"),
            "{e}"
        ),
        Ok(_) => return Err(Error::conflict("missing key accepted")),
    }

    let mut extra = weights.clone();
    extra.insert(
        "unexpected_extra.weight".to_string(),
        det_tensor(&[4, 4], 77, 0.1)?,
    );
    match Qwen21DiT::load_from_tensor_map(cfg.clone(), &extra, None, &Device::Cpu) {
        Err(e) => assert!(e.to_string().contains("unexpected_extra.weight")),
        Ok(_) => return Err(Error::conflict("unexpected extra key accepted")),
    }

    let dit = Qwen21DiT::load_from_tensor_map(cfg, &weights, None, &Device::Cpu)?;
    let (latents, context, img_mask, shapes) = tiny_run_inputs()?;

    let mut c_tmp = PrefixKvCache::new(2);
    let mut bad1 = make_input(
        &latents,
        &context,
        0.5,
        &img_mask,
        &shapes,
        Some(&mut c_tmp),
        KvCacheMode::None,
    );
    assert!(dit.forward(&mut bad1).is_err());
    let mut bad2 = make_input(
        &latents,
        &context,
        0.5,
        &img_mask,
        &shapes,
        None,
        KvCacheMode::Extract,
    );
    assert!(dit.forward(&mut bad2).is_err());
    let mut c_empty = PrefixKvCache::new(2);
    let mut bad3 = make_input(
        &latents,
        &context,
        0.5,
        &img_mask,
        &shapes,
        Some(&mut c_empty),
        KvCacheMode::Cached,
    );
    assert!(dit.forward(&mut bad3).is_err());

    let odd_shapes = [[1u32, 2, 2], [1u32, 3, 4]];
    let odd_lat = det_tensor(&[12usize, 4usize], 5, 0.5)?;
    let mut bad4 = make_input(
        &odd_lat,
        &context,
        0.5,
        &img_mask,
        &odd_shapes,
        None,
        KvCacheMode::None,
    );
    assert!(
        dit.forward(&mut bad4).is_err(),
        "odd target H_lat must be refused"
    );
    Ok(())
}

#[test]
fn dit_lora_residual_exact_and_base_weights_unchanged() -> Result<()> {
    let w = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (2usize, 2usize), &Device::Cpu)?;
    let w_before = w.to_vec2::<f32>()?;
    let kind = LinearKind::Dense {
        weight: w.clone(),
        bias: None,
    };
    let ad = LoraAdapter {
        down: Tensor::from_vec(vec![1.0f32, 2.0], (1usize, 2usize), &Device::Cpu)?,
        up: Tensor::from_vec(vec![3.0f32, 4.0], (2usize, 1usize), &Device::Cpu)?,
        scale: 0.5,
    };
    let layer = LinearLayer::new(kind, vec![ad]);
    let x = Tensor::from_vec(vec![1.0f32, 3.0], (1usize, 2usize), &Device::Cpu)?;
    let y_base = LinearLayer::new(
        LinearKind::Dense {
            weight: w.clone(),
            bias: None,
        },
        Vec::new(),
    )
    .forward(&x)?;
    let y = layer.forward(&x)?;
    let yv = y.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        (yv[0] - 11.5).abs() < 1e-5 && (yv[1] - 17.0).abs() < 1e-5,
        "unexpected {yv:?}"
    );
    assert!(max_abs_diff(&y, &y_base)? > 1e-3);
    assert_eq!(w.to_vec2::<f32>()?, w_before);

    let cfg = tiny_config();
    let weights = tiny_weights(&cfg)?;
    let base_before = weights["transformer_blocks.0.attn.to_q.weight"].to_vec2::<f32>()?;
    let mut lora_map = BTreeMap::new();
    lora_map.insert(
        "transformer_blocks.0.attn.to_q.weight".to_string(),
        vec![LoraAdapter {
            down: det_tensor(&[2usize, 16usize], 3, 0.5)?,
            up: det_tensor(&[16usize, 2usize], 4, 0.5)?,
            scale: 1.0,
        }],
    );
    let lm = LoraModel {
        adapters: lora_map,
        ..LoraModel::default()
    };
    let dit_base = Qwen21DiT::load_from_tensor_map(cfg.clone(), &weights, None, &Device::Cpu)?;
    let dit_lora = Qwen21DiT::load_from_tensor_map(cfg, &weights, Some(&lm), &Device::Cpu)?;
    let (latents, context, img_mask, shapes) = tiny_run_inputs()?;
    let mut i0 = make_input(
        &latents,
        &context,
        0.8,
        &img_mask,
        &shapes,
        None,
        KvCacheMode::None,
    );
    let mut i1 = make_input(
        &latents,
        &context,
        0.8,
        &img_mask,
        &shapes,
        None,
        KvCacheMode::None,
    );
    let o0 = dit_base.forward(&mut i0)?;
    let o1 = dit_lora.forward(&mut i1)?;
    let ldiff = max_abs_diff(&o0, &o1)?;
    assert!(
        ldiff > 1e-5,
        "LoRA in DiT changed output by only {ldiff} (<=1e-5)"
    );
    assert_eq!(
        weights["transformer_blocks.0.attn.to_q.weight"].to_vec2::<f32>()?,
        base_before
    );
    Ok(())
}
