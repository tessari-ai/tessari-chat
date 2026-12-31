//! Tests extracted from `fit.rs` to keep module files <=300 lines.

use super::*;

const GIB: u64 = 1_073_741_824;

fn base_input() -> FitInput {
    FitInput {
        transformer_bytes: 5 * GIB,
        vae_bytes: GIB / 2,
        text_encoder_bytes: 2 * GIB,
        te_on_cpu: false,
        width: 1024,
        height: 1024,
        gpu_pool_bytes: Some(16 * GIB),
        gpu_hard_ceiling: false,
        unified_memory: false,
        system_ram_bytes: Some(32 * GIB),
    }
}

#[test]
fn fit_labels_are_explicit_text() {
    assert_eq!(FitLevel::Good.label(), "Good fit");
    assert_eq!(FitLevel::Maybe.label(), "Might fit");
    assert_eq!(FitLevel::No.label(), "Won't fit");
}

#[test]
fn exact_share_thresholds_and_offload_policies() {
    let mut i = base_input();
    let budget = 16 * GIB;
    let fixed = i.vae_bytes + i.text_encoder_bytes + (GIB * 3) / 2;
    i.transformer_bytes = (budget * 7) / 10 - fixed;
    let v = fit_estimate(&i).unwrap();
    assert_eq!(v.fit, FitLevel::Good);
    assert_eq!(v.policy, OffloadPolicy::FullGpu);
    assert_eq!(v.budget_bytes, Some(budget));

    i.transformer_bytes += 1;
    let v2 = fit_estimate(&i).unwrap();
    assert_eq!(v2.fit, FitLevel::Maybe);
    assert_eq!(v2.policy, OffloadPolicy::GroupOffload);

    i.transformer_bytes = (budget * 9) / 10 - fixed;
    assert_eq!(fit_estimate(&i).unwrap().fit, FitLevel::Maybe);
    i.transformer_bytes += 1;
    let v3 = fit_estimate(&i).unwrap();
    assert_eq!(v3.fit, FitLevel::No);
    assert_eq!(v3.policy, OffloadPolicy::ModelOffload);
}

#[test]
fn macos_hard_ceiling_scales_pool_by_085() {
    let mut i = base_input();
    i.gpu_hard_ceiling = true;
    i.gpu_pool_bytes = Some(32 * GIB);
    let v = fit_estimate(&i).unwrap();
    assert_eq!(v.budget_bytes, Some((32 * GIB * 85) / 100));
}

#[test]
fn unified_ram_counts_cpu_text_encoder_and_can_override_good_gpu() {
    let mut i = base_input();
    i.te_on_cpu = true;
    i.unified_memory = true;
    i.gpu_pool_bytes = Some(20 * GIB);
    i.text_encoder_bytes = 18 * GIB;
    let target_ram_budget = (25 * GIB) * 10 / 8;
    i.system_ram_bytes = Some(target_ram_budget + UNIFIED_RESERVE_BYTES);
    let v = fit_estimate(&i).unwrap();
    assert_eq!(v.fit, FitLevel::Maybe);
    assert_eq!(v.policy, OffloadPolicy::FullGpu);
    assert_eq!(v.resident_bytes, 25 * GIB);

    i.text_encoder_bytes = 25 * GIB;
    let v2 = fit_estimate(&i).unwrap();
    assert_eq!(v2.fit, FitLevel::No);
    assert_eq!(v2.policy, OffloadPolicy::FullGpu);
}

#[test]
fn unknown_gpu_pool_defaults_to_maybe_group() {
    let mut i = base_input();
    i.gpu_pool_bytes = None;
    let v = fit_estimate(&i).unwrap();
    assert_eq!(v.fit, FitLevel::Maybe);
    assert_eq!(v.policy, OffloadPolicy::GroupOffload);
    assert_eq!(v.budget_bytes, None);
}

#[test]
fn overflow_inputs_refuse_cleanly() {
    let mut i = base_input();
    i.transformer_bytes = u64::MAX;
    assert!(fit_estimate(&i).is_err());
}
