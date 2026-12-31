use super::*;
use crate::error::Error;
use crate::progress::Stage;

#[test]
fn evict_unused_immediately_drops_text_encoder_before_denoiser_load() {
    let stages = [
        PlanStage::new(
            "encode",
            Stage::EncodingPrompt,
            vec![
                ComponentSpec::new(ComponentKind::TextEncoder, 9),
                ComponentSpec::new(ComponentKind::VisionTower, 1),
            ],
        ),
        PlanStage::new(
            "sample",
            Stage::Sampling,
            vec![ComponentSpec::new(ComponentKind::Denoiser, 12)],
        ),
        PlanStage::new(
            "decode",
            Stage::DecodingVae,
            vec![ComponentSpec::new(ComponentKind::VaeDecoder, 2)],
        ),
    ];
    let plan = plan_phases(15, &stages, WarmPolicy::EvictUnusedImmediately).unwrap();
    assert_eq!(plan.peak_simultaneous_bytes, 12);
    let kinds: Vec<String> = plan
        .steps
        .iter()
        .map(|s| match s {
            PhaseStep::Load(c) => format!("load:{:?}", c.kind),
            PhaseStep::Evict(k) => format!("evict:{k:?}"),
            PhaseStep::RunStage { label, .. } => format!("run:{label}"),
        })
        .collect();
    // Evictions ordered largest bytes first (TextEncoder 9 > VisionTower 1) for determinism.
    assert_eq!(
        kinds,
        vec![
            "load:TextEncoder",
            "load:VisionTower",
            "run:encode",
            "evict:TextEncoder",
            "evict:VisionTower",
            "load:Denoiser",
            "run:sample",
            "evict:Denoiser",
            "load:VaeDecoder",
            "run:decode",
        ]
    );
}

#[test]
fn keep_warm_retains_unused_when_fits_and_evicts_when_needed() {
    let stages = [
        PlanStage::new(
            "enc",
            Stage::EncodingPrompt,
            vec![ComponentSpec::new(ComponentKind::TextEncoder, 5)],
        ),
        PlanStage::new(
            "smp",
            Stage::Sampling,
            vec![ComponentSpec::new(ComponentKind::Denoiser, 10)],
        ),
    ];
    let roomy = plan_phases(20, &stages, WarmPolicy::KeepWarmIfFits).unwrap();
    assert!(!roomy.steps.iter().any(|s| matches!(s, PhaseStep::Evict(_))));
    assert_eq!(roomy.peak_simultaneous_bytes, 15);

    let tight = plan_phases(12, &stages, WarmPolicy::KeepWarmIfFits).unwrap();
    assert!(tight
        .steps
        .contains(&PhaseStep::Evict(ComponentKind::TextEncoder)));
    assert_eq!(tight.peak_simultaneous_bytes, 10);
}

#[test]
fn unused_components_evicted_between_stages_and_peak_includes_first_stage() {
    let stages = [
        PlanStage::new(
            "s1",
            Stage::EncodingPrompt,
            vec![
                ComponentSpec::new(ComponentKind::VaeEncoder, 4),
                ComponentSpec::new(ComponentKind::TextEncoder, 5),
            ],
        ),
        PlanStage::new(
            "s2",
            Stage::Sampling,
            vec![ComponentSpec::new(ComponentKind::Denoiser, 8)],
        ),
    ];
    let p = plan_phases(12, &stages, WarmPolicy::EvictUnusedImmediately).unwrap();
    assert_eq!(
        p.peak_simultaneous_bytes, 9,
        "peak includes stage 1 working set (4+5=9) and stage 2 (8)"
    );
    assert!(p
        .steps
        .contains(&PhaseStep::Evict(ComponentKind::VaeEncoder)));
    assert!(p
        .steps
        .contains(&PhaseStep::Evict(ComponentKind::TextEncoder)));
}

#[test]
fn component_used_by_consecutive_stages_is_loaded_once_and_not_evicted_between_them() {
    let shared = ComponentSpec::new(ComponentKind::VaeEncoder, 3);
    let stages = [
        PlanStage::new("s1", Stage::EncodingPrompt, vec![shared]),
        PlanStage::new(
            "s2",
            Stage::Sampling,
            vec![shared, ComponentSpec::new(ComponentKind::Denoiser, 8)],
        ),
    ];
    let p = plan_phases(12, &stages, WarmPolicy::EvictUnusedImmediately).unwrap();
    let loads = p
        .steps
        .iter()
        .filter(|s| matches!(s, PhaseStep::Load(c) if c.kind == ComponentKind::VaeEncoder))
        .count();
    assert_eq!(
        loads, 1,
        "component needed in consecutive stages is not reloaded"
    );
    assert!(!p
        .steps
        .contains(&PhaseStep::Evict(ComponentKind::VaeEncoder)));
    assert_eq!(p.peak_simultaneous_bytes, 11);
}

#[test]
fn over_budget_single_stage_refuses_with_oom_and_names_sizes() {
    let stages = [PlanStage::new(
        "huge",
        Stage::Sampling,
        vec![
            ComponentSpec::new(ComponentKind::Denoiser, 20),
            ComponentSpec::new(ComponentKind::VaeDecoder, 10),
        ],
    )];
    let err = plan_phases(25, &stages, WarmPolicy::KeepWarmIfFits)
        .expect_err("must reject over-budget stage");
    assert!(
        matches!(err, Error::OutOfMemory { .. }),
        "expected OutOfMemory error, got {err:?}"
    );
    assert!(
        format!("{err}").contains("30"),
        "error message names required bytes total (30)"
    );
}

#[test]
fn budget_zero_with_empty_stages_ok_and_nonempty_fails() {
    let empty = plan_phases(0, &[], WarmPolicy::KeepWarmIfFits).unwrap();
    assert!(empty.steps.is_empty());
    let stages = [PlanStage::new(
        "s",
        Stage::Sampling,
        vec![ComponentSpec::new(ComponentKind::Denoiser, 1)],
    )];
    assert!(plan_phases(0, &stages, WarmPolicy::EvictUnusedImmediately).is_err());
}
