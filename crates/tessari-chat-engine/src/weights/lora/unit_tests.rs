//! LoRA key normalization, pairing, alpha scaling and diff accounting tests (RED C).

use candle_core::{DType, Device};

use crate::error::Error;
use crate::weights::lora::{load_lora_model, normalize_module_stem};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::test_support::{unique_temp_dir, write_safetensors_raw};

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn lora_module_stem_normalization_rules() {
    assert_eq!(
        normalize_module_stem("transformer.transformer_blocks.0.attn.to_q"),
        "transformer_blocks.0.attn.to_q"
    );
    assert_eq!(
        normalize_module_stem("diffusion_model.blocks.0.cross_attn.k"),
        "blocks.0.cross_attn.k"
    );
    assert_eq!(normalize_module_stem("blocks.1.ffn.0"), "blocks.1.ffn.0");
}

#[test]
fn lora_load_pairs_alphas_diffs_and_exact_accounting() {
    // Pair 1 (diffusion_model prefix, lora_down/up, no alpha -> scale 1.0): rank 2, in 4, out 3
    let down1 = f32s(&[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]); // [2,4]
    let up1 = f32s(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]); // [3,2]
                                                     // Pair 2 (alpha=16, rank=4 -> scale = 16/4 * multiplier 0.5 = 2.0)
    let mut e = vec![
        (
            "diffusion_model.blocks.0.attn.q.lora_down.weight".to_string(),
            "F32",
            vec![2, 4],
            down1,
        ),
        (
            "diffusion_model.blocks.0.attn.q.lora_up.weight".to_string(),
            "F32",
            vec![3, 2],
            up1,
        ),
        (
            "transformer.blocks.0.ffn.lora_A.weight".to_string(),
            "F32",
            vec![4, 4],
            f32s(&[1.0; 16]),
        ),
        (
            "transformer.blocks.0.ffn.lora_B.weight".to_string(),
            "F32",
            vec![4, 4],
            f32s(&[1.0; 16]),
        ),
        (
            "transformer.blocks.0.ffn.alpha".to_string(),
            "F32",
            vec![],
            f32s(&[16.0]),
        ),
        (
            "diffusion_model.blocks.0.attn.q.diff_b".to_string(),
            "F32",
            vec![3],
            f32s(&[0.1, 0.2, 0.3]),
        ),
        (
            "diffusion_model.blocks.0.norm_k.diff".to_string(),
            "F32",
            vec![4],
            f32s(&[0.01, 0.02, 0.03, 0.04]),
        ),
    ];
    let dir = unique_temp_dir("lora_unit");
    let p = write_safetensors_raw(&dir.join("lora.safetensors"), &e, None, None);
    let src = SafetensorsSource::open(&p).expect("open synthetic lora");
    let m = load_lora_model(&src, 0.5, &Device::Cpu, DType::F32);
    assert!(m.is_ok(), "load_lora_model failed: {m:?}");
    let m = m.expect("m");
    e.clear();

    // Target keys are checkpoint tensor names
    let a_q = m.adapters_for_weight("blocks.0.attn.q.weight");
    assert_eq!(
        a_q.len(),
        1,
        "expected 1 adapter for blocks.0.attn.q.weight"
    );
    assert!(
        (a_q[0].scale - 0.5).abs() < 1e-6,
        "default scale = multiplier 0.5, got {}",
        a_q[0].scale
    );

    let a_ffn = m.adapters_for_weight("blocks.0.ffn.weight");
    assert_eq!(a_ffn.len(), 1, "expected 1 adapter for blocks.0.ffn.weight");
    // alpha=16, rank=4, multiplier=0.5 -> scale = (16/4)*0.5 = 2.0
    assert!(
        (a_ffn[0].scale - 2.0).abs() < 1e-6,
        "alpha scale got {}",
        a_ffn[0].scale
    );

    assert!(
        m.bias_diff_for_bias("blocks.0.attn.q.bias").is_some(),
        "bias diff keyed by target bias tensor"
    );
    assert!(
        m.weight_diff_for_weight("blocks.0.norm_k.weight").is_some(),
        "weight diff keyed by target weight tensor"
    );
    assert_eq!(m.stats.total_tensors, 7);
    assert_eq!(m.stats.lora_pairs, 2);
    assert_eq!(m.stats.alpha_count, 1);
    assert_eq!(m.stats.bias_diff_count, 1);
    assert_eq!(m.stats.weight_diff_count, 1);
    assert_eq!(
        m.stats.lora_pairs * 2
            + m.stats.alpha_count
            + m.stats.bias_diff_count
            + m.stats.weight_diff_count,
        m.stats.total_tensors,
        "accounting partition must cover 100% of tensors"
    );
}

#[test]
fn lora_refuses_orphan_pairs_and_unclassified_tensors() {
    let dir = unique_temp_dir("lora_bad");
    // Orphan down without matching up
    let orphan = vec![(
        "diffusion_model.blocks.0.attn.q.lora_down.weight".to_string(),
        "F32",
        vec![2, 4],
        f32s(&[1.0; 8]),
    )];
    let p1 = write_safetensors_raw(&dir.join("orphan.safetensors"), &orphan, None, None);
    let s1 = SafetensorsSource::open(&p1).expect("open orphan");
    match load_lora_model(&s1, 1.0, &Device::Cpu, DType::F32) {
        Err(Error::WeightsInvalid { detail }) => assert!(
            detail.contains("pair") || detail.contains("orphan"),
            "reason: {detail}"
        ),
        other => panic!("expected orphan pair refusal, got {other:?}"),
    }

    // Unclassified extra tensor in LoRA file -> named refusal (never silently dropped)
    let junk = vec![
        (
            "diffusion_model.blocks.0.attn.q.lora_down.weight".to_string(),
            "F32",
            vec![2, 4],
            f32s(&[1.0; 8]),
        ),
        (
            "diffusion_model.blocks.0.attn.q.lora_up.weight".to_string(),
            "F32",
            vec![3, 2],
            f32s(&[1.0; 6]),
        ),
        (
            "diffusion_model.mystery.weight".to_string(),
            "F32",
            vec![2],
            f32s(&[1.0, 2.0]),
        ),
    ];
    let p2 = write_safetensors_raw(&dir.join("junk.safetensors"), &junk, None, None);
    let s2 = SafetensorsSource::open(&p2).expect("open junk");
    match load_lora_model(&s2, 1.0, &Device::Cpu, DType::F32) {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(detail.contains("unclassified"), "reason: {detail}")
        }
        other => panic!("expected unclassified refusal, got {other:?}"),
    }
}
