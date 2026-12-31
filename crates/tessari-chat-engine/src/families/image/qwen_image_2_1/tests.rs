//! Joint placement, interleaved RoPE roundtrip and real-weight DiT single forward tests.

use std::path::Path;

use candle_core::{DType, Device, Tensor};

use super::joint::assemble_joint;
use super::rope::{expand_vlm_slots, position_indices, rope_cos_sin};
use super::test_support::{det_tensor, make_input, max_abs_diff};
use super::{KvCacheMode, PrefixKvCache, Qwen21DiT};
use crate::error::Result;
use crate::families::image::qwen_te::Qwen3VlEncoder;
use crate::metal_device;
use crate::weights::{load_lora_file, GgufSource};
use crate::CancelToken;

#[test]
fn dit_joint_placement_fills_exact_slots_and_rejects_mismatch() -> Result<()> {
    let (expanded, repeats) = expand_vlm_slots(&[false, false, true, false], 4)?;
    let text_proj = Tensor::from_vec(
        vec![10.0f32, 0.0, 20.0, 0.0, 30.0, 0.0, 40.0, 0.0],
        (4usize, 2usize),
        &Device::Cpu,
    )?;
    let mut img_vals = Vec::new();
    for &v in &[100.0f32, 110.0, 120.0, 130.0, 200.0, 210.0, 220.0, 230.0] {
        img_vals.push(v);
        img_vals.push(0.0);
    }
    let img_proj = Tensor::from_vec(img_vals, (8usize, 2usize), &Device::Cpu)?;
    let joint = assemble_joint(&text_proj, &img_proj, &expanded, &repeats)?;
    assert_eq!(joint.dims(), &[11, 2]);
    let flat = joint.flatten_all()?.to_vec1::<f32>()?;
    let expected = vec![
        10.0f32, 0.0, 20.0, 0.0, 100.0, 0.0, 110.0, 0.0, 120.0, 0.0, 130.0, 0.0, 40.0, 0.0, 200.0,
        0.0, 210.0, 0.0, 220.0, 0.0, 230.0, 0.0,
    ];
    assert_eq!(flat, expected, "joint placement literal mismatch");

    let bad_img = Tensor::zeros((7usize, 2usize), DType::F32, &Device::Cpu)?;
    assert!(assemble_joint(&text_proj, &bad_img, &expanded, &repeats).is_err());
    Ok(())
}

#[test]
fn dit_rope_interleaved_and_theta_negation_roundtrip() -> Result<()> {
    let shapes = [[1u32, 2, 2], [1u32, 2, 2]];
    let (expanded, _) = expand_vlm_slots(&[false, false, true, false], 4)?;
    let pos = position_indices(&expanded, &shapes)?;
    let (cos, sin) = rope_cos_sin(&pos, [2, 4, 2], 10_000.0, &Device::Cpu)?;
    assert_eq!(cos.dims(), &[11, 4]);
    assert_eq!(sin.dims(), &[11, 4]);
    let c0 = cos.narrow(0usize, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
    let s0 = sin.narrow(0usize, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
    for (&c, &s) in c0.iter().zip(s0.iter()) {
        assert!(
            (c - 1.0).abs() < 1e-6 && s.abs() < 1e-6,
            "pos 0 cos/sin mismatch"
        );
    }

    let x = det_tensor(&[11usize, 2usize, 8usize], 42, 1.0)?;
    let cr = cos.reshape((11usize, 1usize, 4usize))?;
    let sr = sin.reshape((11usize, 1usize, 4usize))?;
    let r1 = crate::ops::apply_rope(&x, &cr, &sr, crate::ops::RopeLayout::Interleaved)?;

    let neg_pos: Vec<(i64, i64, i64)> = pos.iter().map(|&(a, b, c)| (-a, -b, -c)).collect();
    let (cneg, sneg) = rope_cos_sin(&neg_pos, [2, 4, 2], 10_000.0, &Device::Cpu)?;
    let r2 = crate::ops::apply_rope(
        &r1,
        &cneg.reshape((11usize, 1usize, 4usize))?,
        &sneg.reshape((11usize, 1usize, 4usize))?,
        crate::ops::RopeLayout::Interleaved,
    )?;
    let rt_err = max_abs_diff(&x, &r2)?;
    assert!(rt_err < 1e-5, "rope roundtrip err {rt_err} >= 1e-5");
    assert!(max_abs_diff(&x, &r1)? > 1e-2);
    Ok(())
}

#[test]
#[ignore = "loads real Q5_K_M DiT GGUF (297 keys) with Turbo LoRA and runs Metal forward (read-only)"]
fn real_dit_single_forward() -> Result<()> {
    let gguf_path = Path::new(
        "/Users/boogvar/.tessari.ai/tessari-chat/models/media/photo/diffusion_models/qwen-image-2.1-step90000-Q5_K_M.gguf",
    );
    let lora_path = Path::new(
        "/Users/boogvar/.tessari.ai/tessari-chat/models/media/photo/loras/chatrlabs-omni-turbo-8step-fp32.safetensors",
    );
    let te_path = Path::new(
        "/Users/boogvar/.tessari.ai/tessari-chat/models/media/photo/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    );
    let tok_path = Path::new(
        "/Users/boogvar/.cache/huggingface/hub/models--Qwen--Qwen-Image-2.1/snapshots/d26bb61231c349cf6b7896fa83353113880e1ba3/processor/tokenizer.json",
    );
    for p in [gguf_path, lora_path, te_path, tok_path] {
        assert!(p.is_file(), "missing file {}", p.display());
    }

    let device = metal_device(0)?;
    let mut te = Qwen3VlEncoder::load(te_path, tok_path, &device)?;
    let cancel = CancelToken::new();
    let cond = te.encode(
        "A red vintage car parked by the sea at sunset, photorealistic",
        &[],
        &cancel,
    )?;
    drop(te);
    drop(cancel);
    device.synchronize()?;
    let context = cond.embeds.to_dtype(DType::F32)?;
    let img_mask = cond.image_pad_mask.clone();
    assert!(!img_mask.iter().any(|&m| m), "T2I must have no VLM slots");
    drop(cond);

    let lora = load_lora_file(lora_path, 1.0, &device, DType::F32)?;
    assert_eq!(lora.stats.lora_pairs, 224);

    let source = GgufSource::open(gguf_path)?;
    let cfg = Qwen21DiT::config_from_gguf_directory(source.directory())?;
    assert_eq!(cfg.num_layers, 32);
    assert_eq!(cfg.head_dim, 128);

    let t0 = std::time::Instant::now();
    let dit = Qwen21DiT::load_from_gguf(&source, Some(&lora), &device)?;
    let load_s = t0.elapsed().as_secs_f64();
    assert_eq!(dit.expected_key_count(), 297);
    assert_eq!(source.keys().len(), 297);

    let target_tokens = 64usize;
    let mut lat_vals = Vec::with_capacity(target_tokens * 64);
    for i in 0..(target_tokens * 64) {
        let fi = f32::from(u16::try_from(i % 97).unwrap_or(0));
        lat_vals.push(((fi + 1.0) * 0.11).sin() * 0.5);
    }
    let latents =
        Tensor::from_vec(lat_vals, (target_tokens, 64usize), &Device::Cpu)?.to_device(&device)?;
    let shapes = [[1u32, 8, 8]];

    let t1 = std::time::Instant::now();
    let mut in_full = make_input(
        &latents,
        &context,
        0.9,
        &img_mask,
        &shapes,
        None,
        KvCacheMode::None,
    );
    let out_full = dit.forward(&mut in_full)?;
    assert_eq!(out_full.dims(), &[1usize, target_tokens, 64usize]);
    let mut out_cache = PrefixKvCache::new(32);
    let mut in_ext = make_input(
        &latents,
        &context,
        0.9,
        &img_mask,
        &shapes,
        Some(&mut out_cache),
        KvCacheMode::Extract,
    );
    let out_ext = dit.forward(&mut in_ext)?;
    assert_eq!(out_ext.dims(), [1usize, target_tokens, 64usize]);
    assert_eq!(out_cache.populated_count(), 32);

    let lat_step1 = latents.affine(0.98, 0.01)?;
    let mut in_c1 = make_input(
        &lat_step1,
        &context,
        0.7,
        &img_mask,
        &shapes,
        Some(&mut out_cache),
        KvCacheMode::Cached,
    );
    let out_c1 = dit.forward(&mut in_c1)?;
    assert_eq!(out_c1.dims(), &[1usize, target_tokens, 64usize]);

    let wall_s = t1.elapsed().as_secs_f64();
    let fv = out_full
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cv1 = out_c1
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(fv.iter().all(|v| v.is_finite()) && cv1.iter().all(|v| v.is_finite()));
    let n_f = num_traits::ToPrimitive::to_f32(&fv.len()).unwrap_or(1.0);
    let mean: f32 = fv.iter().sum::<f32>() / n_f;
    let var: f32 = fv.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n_f;
    let stddev = var.sqrt();
    assert!(stddev > 1e-4, "real DiT stddev {stddev} <= 1e-4");
    let full_vs_ext = max_abs_diff(&out_full, &out_ext)?;
    assert!(
        full_vs_ext < 1e-3,
        "Extract vs full prefill diff {full_vs_ext}"
    );
    println!(
        "DIT_REAL_FORWARD ok keys=297 out_shape=[1,{target_tokens},64] stddev={stddev:.6} full_vs_ext_diff={full_vs_ext:.6} load_s={load_s:.3} forward_wall_s={wall_s:.3}"
    );
    Ok(())
}
