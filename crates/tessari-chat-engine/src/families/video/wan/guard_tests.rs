//! Strict 1095 GGUF and 1459 LoRA keymap tests, preflight refusals and cancel/partial cleanup guards.

use candle_core::{DType, Device};

use super::config::WanDitConfig;
use super::keymap::{
    expected_gguf_logical_shapes, validate_wan_dit_keymap, wan_dit_expected_gguf_keys,
};
use super::lora_map::{
    audit_fastwan_lora_keys, classify_fastwan_lora_key, require_clean_lora_audit, LoraKeyKind,
};
use super::support::{make_temp_dir, REAL_LORA_ST, REAL_T2V_GGUF, REAL_VACE_GGUF};
use crate::error::{Error, Result};
use crate::weights::gguf::GgufSource;
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

#[test]
fn wan_config_14b_exact_dims_and_head_axes() -> Result<()> {
    let c = WanDitConfig::wan_2_1_14b();
    assert_eq!(
        (c.dim, c.ffn_dim, c.num_heads, c.num_layers),
        (5120, 13824, 40, 40)
    );
    assert_eq!(c.head_dim()?, 128);
    assert_eq!(c.axes_dim()?, [44, 42, 42]);
    assert_eq!(
        (c.in_dim, c.out_dim, c.text_dim, c.freq_dim),
        (16, 16, 4096, 256)
    );
    assert_eq!(c.patch_size, [1, 2, 2]);
    assert!(c.cross_attn_norm && c.qk_norm && (c.eps - 1e-6).abs() < 1e-12);
    let t = WanDitConfig::tiny();
    assert_eq!(t.num_layers, 2);
    assert_eq!(t.axes_dim()?.iter().sum::<usize>(), t.head_dim()?);
    Ok(())
}

#[test]
fn wan_gguf_1095_keymap_and_real_headers_strict() -> Result<()> {
    let cfg = WanDitConfig::wan_2_1_14b();
    let expected = wan_dit_expected_gguf_keys(&cfg);
    assert_eq!(
        expected.len(),
        1095,
        "expected 1095 keys, got {}",
        expected.len()
    );
    let shapes = expected_gguf_logical_shapes(&cfg);
    assert_eq!(shapes.len(), 1095);

    let src = GgufSource::open(REAL_T2V_GGUF)?;
    let keys = src.keys();
    assert_eq!(
        keys.len(),
        1095,
        "real T2V GGUF header must have 1095 tensors"
    );
    let (exp_norm, src_norm) = validate_wan_dit_keymap(&keys, &cfg)?;
    assert_eq!(exp_norm, expected);
    assert_eq!(src_norm.len(), 1095);

    for (k, sh) in &shapes {
        let info = src.directory().tensor_info(k)?;
        assert_eq!(&info.shape, sh, "logical GGUF shape mismatch on {k}");
    }
    // Specific logical shapes verified against linear/conv layout:
    assert_eq!(
        info_shape(&src, "patch_embedding.weight")?,
        vec![5120, 16, 1, 2, 2]
    );
    assert_eq!(
        info_shape(&src, "blocks.0.ffn.0.weight")?,
        vec![13824, 5120]
    );
    assert_eq!(info_shape(&src, "blocks.0.modulation")?, vec![1, 6, 5120]);

    let mut tracker = StrictLoadTracker::new(exp_norm, src_norm);
    for k in &expected {
        tracker.record_loaded(k)?;
    }
    assert_eq!(tracker.loaded_count(), 1095);
    tracker.finish(&[])?;

    // Real VACE GGUF has 1331 keys and must be refused by T2V preflight.
    let vace_src = GgufSource::open(REAL_VACE_GGUF)?;
    assert_eq!(vace_src.keys().len(), 1331);
    assert!(
        validate_wan_dit_keymap(&vace_src.keys(), &cfg).is_err(),
        "VACE 1331 keys must not pass T2V 1095 preflight"
    );
    Ok(())
}

fn info_shape(src: &GgufSource, k: &str) -> Result<Vec<usize>> {
    Ok(src.directory().tensor_info(k)?.shape.clone())
}

#[test]
fn wan_strict_keymap_preflight_rejects_missing_extra_and_normalizes_prefix() -> Result<()> {
    let cfg = WanDitConfig::wan_2_1_14b();
    let keys: Vec<String> = wan_dit_expected_gguf_keys(&cfg).into_iter().collect();
    assert!(validate_wan_dit_keymap(&keys, &cfg).is_ok());

    let mut missing = keys.clone();
    missing.pop();
    assert!(
        validate_wan_dit_keymap(&missing, &cfg).is_err(),
        "1094 keys missing 1 must fail"
    );

    let mut extra = keys.clone();
    extra.push("blocks.0.bogus_extra.weight".to_string());
    assert!(
        validate_wan_dit_keymap(&extra, &cfg).is_err(),
        "1096 keys with extra must fail"
    );

    let prefixed: Vec<String> = keys
        .iter()
        .map(|k| format!("diffusion_model.{k}"))
        .collect();
    let (exp_n, src_n) = validate_wan_dit_keymap(&prefixed, &cfg)?;
    assert_eq!(exp_n.len(), 1095);
    assert_eq!(src_n.len(), 1095);
    Ok(())
}

#[test]
fn wan_lora_1459_header_audit_and_tiny_loader_mapping() -> Result<()> {
    let cfg = WanDitConfig::wan_2_1_14b();
    let src = SafetensorsSource::open(REAL_LORA_ST)?;
    assert_eq!(src.keys().len(), 1459);
    let rep = audit_fastwan_lora_keys(&src.keys(), &cfg);
    assert_eq!(rep.total, 1459);
    assert_eq!(
        (rep.down, rep.up, rep.diff, rep.diff_b),
        (406, 406, 200, 447)
    );
    assert_eq!(rep.pairs, 406);
    assert!(
        rep.unmapped.is_empty(),
        "unmapped LoRA keys: {:?}",
        rep.unmapped.first()
    );
    assert!(
        rep.orphan_stems.is_empty(),
        "orphan LoRA stems: {:?}",
        rep.orphan_stems.first()
    );
    assert!(
        rep.unknown_target.is_empty(),
        "LoRA target not in T2V GGUF: {:?}",
        rep.unknown_target.first()
    );
    require_clean_lora_audit(&rep, 1459)?;

    // Classification helper literal checks:
    let (k1, t1) =
        classify_fastwan_lora_key("diffusion_model.blocks.0.self_attn.q.lora_down.weight")
            .ok_or_else(|| Error::validation("classify down failed"))?;
    assert_eq!(k1, LoraKeyKind::Down);
    assert_eq!(t1, "blocks.0.self_attn.q.weight");
    let (k2, t2) = classify_fastwan_lora_key("diffusion_model.blocks.0.norm3.diff_b")
        .ok_or_else(|| Error::validation("classify diff_b failed"))?;
    assert_eq!(k2, LoraKeyKind::DiffB);
    assert_eq!(t2, "blocks.0.norm3.bias");
    let (k3, t3) = classify_fastwan_lora_key("diffusion_model.blocks.0.self_attn.norm_q.diff")
        .ok_or_else(|| Error::validation("classify diff failed"))?;
    assert_eq!(k3, LoraKeyKind::Diff);
    assert_eq!(t3, "blocks.0.self_attn.norm_q.weight");
    Ok(())
}

#[test]
fn wan_lora_loader_tiny_safetensors_targets_match_lora_model_maps() -> Result<()> {
    let dir = make_temp_dir()?;
    let f32b = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // Tiny pair rank=2, in=4, out=4 on target blocks.0.self_attn.q.weight + bias + norm3.weight/bias
    let down = vec![0.5f32; 8];
    let up = vec![0.25f32; 8];
    let bd = vec![0.1f32; 4];
    let wd = vec![0.2f32; 4];
    let mut entries: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "diffusion_model.blocks.0.self_attn.q.lora_down.weight".to_string(),
            "F32",
            vec![2, 4],
            f32b(&down),
        ),
        (
            "diffusion_model.blocks.0.self_attn.q.lora_up.weight".to_string(),
            "F32",
            vec![4, 2],
            f32b(&up),
        ),
        (
            "diffusion_model.blocks.0.self_attn.q.diff_b".to_string(),
            "F32",
            vec![4],
            f32b(&bd),
        ),
        (
            "diffusion_model.blocks.0.self_attn.norm_q.diff".to_string(),
            "F32",
            vec![4],
            f32b(&wd),
        ),
    ];
    let p = dir.0.join("tiny_lora.safetensors");
    crate::weights::test_support::write_safetensors_raw(&p, &entries, None, None);
    entries.clear();

    let lm = crate::weights::lora::load_lora_file(&p, 1.0, &Device::Cpu, DType::F32)?;
    let w_target =
        classify_fastwan_lora_key("diffusion_model.blocks.0.self_attn.q.lora_down.weight")
            .map(|(_, t)| t)
            .ok_or_else(|| Error::validation("missing target"))?;
    assert_eq!(
        lm.adapters_for_weight(&w_target).len(),
        1,
        "LoraModel adapters must be indexed by translated target weight key"
    );

    let b_target = classify_fastwan_lora_key("diffusion_model.blocks.0.self_attn.q.diff_b")
        .map(|(_, t)| t)
        .ok_or_else(|| Error::validation("missing bias target"))?;
    let bd_loaded = lm
        .bias_diff_for_bias(&b_target)
        .ok_or_else(|| Error::validation("bias_diff_for_bias miss"))?;
    assert_eq!(bd_loaded.flatten_all()?.to_vec1::<f32>()?[0], 0.1f32);

    let n_target = classify_fastwan_lora_key("diffusion_model.blocks.0.self_attn.norm_q.diff")
        .map(|(_, t)| t)
        .ok_or_else(|| Error::validation("missing diff target"))?;
    let wd_loaded = lm
        .weight_diff_for_weight(&n_target)
        .ok_or_else(|| Error::validation("weight_diff_for_weight miss"))?;
    assert_eq!(wd_loaded.flatten_all()?.to_vec1::<f32>()?[0], 0.2f32);
    Ok(())
}
