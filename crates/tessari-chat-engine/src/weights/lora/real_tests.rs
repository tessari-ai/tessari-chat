//! Real LoRA 100% key accounting and GGUF target existence test (read-only).

use std::path::Path;

use candle_core::{DType, Device};

use super::load_lora_model;
use crate::weights::gguf::GgufSource;
use crate::weights::safetensors::SafetensorsSource;

#[test]
#[ignore = "real LoRA files mapped 100% and matched against local GGUF tensor names"]
fn real_lora_keys_map_100_percent() {
    let media = Path::new("/Users/boogvar/.tessari.ai/tessari-chat/models/media");
    let cases = [
        (
            media.join("photo/loras/chatrlabs-omni-turbo-8step-fp32.safetensors"),
            media.join("photo/diffusion_models/qwen-image-2.1-step90000-Q5_K_M.gguf"),
            (448usize, 224usize, 0usize, 0usize),
        ),
        (
            media.join("video/loras/FastWan_T2V_14B_480p_lora_rank_64_bf16.safetensors"),
            media.join("video/diffusion_models/wan2.1-t2v-14b-Q4_K_M.gguf"),
            (1459usize, 406usize, 447usize, 200usize),
        ),
    ];
    for (lp, gp, (total, pairs, bdiff, wdiff)) in cases {
        let src = SafetensorsSource::open(&lp).expect("open real LoRA");
        let m = load_lora_model(&src, 1.0, &Device::Cpu, DType::F32).expect("load real LoRA model");
        assert_eq!(m.stats.total_tensors, total);
        assert_eq!(m.stats.lora_pairs, pairs);
        assert_eq!(m.stats.bias_diff_count, bdiff);
        assert_eq!(m.stats.weight_diff_count, wdiff);
        assert_eq!(
            m.stats.lora_pairs * 2
                + m.stats.alpha_count
                + m.stats.bias_diff_count
                + m.stats.weight_diff_count,
            total,
            "LoRA accounting partition mismatch"
        );

        let gguf = GgufSource::open(&gp).expect("open target GGUF");
        for weight_name in m.adapters.keys() {
            assert!(
                gguf.directory().tensors.contains_key(weight_name.as_str()),
                "LoRA target linear weight '{weight_name}' not found in {}",
                gp.display()
            );
        }
        for bias_name in m.bias_diffs.keys() {
            assert!(
                gguf.directory().tensors.contains_key(bias_name.as_str()),
                "LoRA bias diff target '{bias_name}' not found in GGUF"
            );
        }
        for wname in m.weight_diffs.keys() {
            assert!(
                gguf.directory().tensors.contains_key(wname.as_str()),
                "LoRA weight diff target '{wname}' not found in GGUF"
            );
        }
        println!(
            "REAL LORA MAP OK {} total={} pairs={} bias_diffs={} weight_diffs={} -> all targets in {}",
            lp.file_name().and_then(|s| s.to_str()).unwrap_or("lora"),
            total, pairs, bdiff, wdiff,
            gp.file_name().and_then(|s| s.to_str()).unwrap_or("gguf")
        );
    }
}
