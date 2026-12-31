//! Strict tracker edge cases, real AIO header bijection and weight-norm loader tests.

use std::collections::BTreeSet;

use candle_core::{Device, Tensor};

use super::buckets_tests::full_synthetic_source;
use super::keymap::{
    assign_aio_buckets, bucket_for_key, plan_strict_load, vae_encoder_allowlist_fixture, AioBucket,
};
use super::weights::load_merged_weight_norm_conv;
use crate::error::ErrorCategory;
use crate::weights::test_support::{f32_to_bytes, unique_temp_dir, write_safetensors_raw};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

#[test]
fn ace_step_keymap_unknown_bucket_for_key_none_and_refused() {
    assert_eq!(
        bucket_for_key("text_encoders.qwen3_06b.logit_scale"),
        Some(AioBucket::Qwen06b)
    );
    assert_eq!(
        bucket_for_key("text_encoders.qwen3_2b.logit_scale"),
        Some(AioBucket::Qwen2b)
    );
    assert_eq!(
        bucket_for_key("model.diffusion_model.null_condition_emb"),
        Some(AioBucket::DitNullCondition)
    );
    assert_eq!(
        bucket_for_key("model.diffusion_model.decoder.scale_shift_table"),
        Some(AioBucket::DitDecoder)
    );
    assert_eq!(
        bucket_for_key("model.diffusion_model.encoder.text_projector.weight"),
        Some(AioBucket::DitConditionEncoder)
    );
    assert_eq!(
        bucket_for_key("model.diffusion_model.tokenizer.quantizer.project_in.weight"),
        Some(AioBucket::DitAudioTokenizer)
    );
    assert_eq!(
        bucket_for_key("model.diffusion_model.detokenizer.special_tokens"),
        Some(AioBucket::DitAudioDetokenizer)
    );
    assert_eq!(
        bucket_for_key("vae.decoder.layers.0.bias"),
        Some(AioBucket::VaeDecoder)
    );
    assert_eq!(
        bucket_for_key("vae.encoder.layers.0.bias"),
        Some(AioBucket::VaeEncoderAllowlist)
    );
    assert_eq!(bucket_for_key("unknown.prefix.weight"), None);
    let err = assign_aio_buckets(&["unknown.prefix.weight".to_string()]).unwrap_err();
    assert_eq!(err.category(), ErrorCategory::Validation);
}

#[test]
fn ace_step_vae_allowlist_fixture_183_exact_keys() {
    let keys = full_synthetic_source();
    let plan = plan_strict_load(&keys).unwrap();
    let list = vae_encoder_allowlist_fixture().unwrap();
    assert_eq!(list.len(), 183);
    let set: BTreeSet<String> = list.iter().cloned().collect();
    assert_eq!(set.len(), 183);
    assert!(set.iter().all(|k| k.starts_with("vae.encoder.")));
    assert_eq!(set, plan.allowlist_vae_encoder);
}

#[test]
fn ace_step_real_aio_header_1664_bijection_and_strict_plan() {
    let aio = "/Users/boogvar/.tessari.ai/tessari-chat/models/media/audio/music/ace_step_1.5_turbo_aio.safetensors";
    let keys = full_synthetic_source();
    let plan = plan_strict_load(&keys).unwrap();
    let src = SafetensorsSource::open(aio).unwrap();
    assert_eq!(src.len(), 1664);
    let real_keys = src.keys();
    let real_plan = plan_strict_load(&real_keys).unwrap();
    assert_eq!(
        real_plan, plan,
        "independent synthetic set must equal real AIO header sets"
    );
}

#[test]
fn ace_step_weight_norm_loader_records_both_raw_keys_and_merges() {
    let dir = unique_temp_dir("wn_loader");
    let g = vec![2.0f32, 3.0];
    let v = vec![3.0f32, 4.0, 0.0, 5.0];
    let bias = vec![0.5f32, -0.5];
    let entries = vec![
        (
            "vae.decoder.layers.0.parametrizations.weight.original0".to_string(),
            "F32",
            vec![2, 1, 1],
            f32_to_bytes(&g),
        ),
        (
            "vae.decoder.layers.0.parametrizations.weight.original1".to_string(),
            "F32",
            vec![2, 2, 1],
            f32_to_bytes(&v),
        ),
        (
            "vae.decoder.layers.0.bias".to_string(),
            "F32",
            vec![2],
            f32_to_bytes(&bias),
        ),
    ];
    let p = write_safetensors_raw(&dir.join("wn.safetensors"), &entries, None, None);
    let src = SafetensorsSource::open(&p).unwrap();
    let expected: BTreeSet<String> = entries.iter().map(|e| e.0.clone()).collect();
    let mut tracker = StrictLoadTracker::new(expected, src.keys().into_iter().collect());
    let (w, b) = load_merged_weight_norm_conv(
        &src,
        &mut tracker,
        "vae.decoder.layers.0.",
        true,
        &Device::Cpu,
    )
    .unwrap();
    assert_eq!(w.dims(), &[2, 2, 1]);
    let wv = w.reshape((2, 2)).unwrap().to_vec2::<f32>().unwrap();
    assert!((wv[0][0] - 2.0 * 3.0 / 5.0).abs() < 1e-5);
    assert!((wv[0][1] - 2.0 * 4.0 / 5.0).abs() < 1e-5);
    assert!((wv[1][1] - 3.0 * 5.0 / 5.0).abs() < 1e-5);
    assert_eq!(b.unwrap().elem_count(), 2);
    assert_eq!(tracker.loaded_count(), 3);
    tracker.finish(&[]).unwrap();
    let _ = Tensor::from_vec(vec![0.0f32], 1, &Device::Cpu).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
