//! Tests extracted from `contract/descriptor.rs` to keep module files <=300 lines.

use super::*;
use crate::contract::control::{ControlGroup, ControlType};
use crate::contract::weights::{WeightFormat, WeightRole};

fn sample_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        family_id: FamilyId::new("qwen-image-2-1").unwrap(),
        model_id: "qwen-image-2.1-omni".into(),
        display_name: "Qwen-Image-2.1 Omni".into(),
        description: "6B+ image generation and editing".into(),
        modality: Modality::Image,
        tasks: vec![
            TaskKind::TextToImage,
            TaskKind::ImageEdit,
            TaskKind::ImageReference,
        ],
        slots: vec![
            WeightSlotSpec::new(
                "diffusion_model",
                WeightRole::Denoiser,
                true,
                vec![WeightFormat::Gguf],
            ),
            WeightSlotSpec::new(
                "llm_vision",
                WeightRole::VisionProjector,
                false,
                vec![WeightFormat::Safetensors],
            ),
        ],
        rules: vec![
            SlotRequirementRule {
                task: TaskKind::ImageEdit,
                required_slots: vec!["llm_vision".into()],
            },
            SlotRequirementRule {
                task: TaskKind::ImageReference,
                required_slots: vec!["llm_vision".into()],
            },
        ],
        controls: vec![ControlSpec {
            key: "steps".into(),
            label: "Steps".into(),
            group: ControlGroup::Sampling,
            control: ControlType::IntRange {
                default: 8,
                min: 1,
                max: 50,
                step: 1,
            },
        }],
        quants: vec![QuantSpec {
            id: "q5_k_m".into(),
            label: "Q5_K_M".into(),
            size_bytes: 5_212_543_776,
            sha256: None,
            download_repo: None,
            download_file: None,
        }],
        default_quant_id: Some("q5_k_m".into()),
        license: "Qwen Research License (non-commercial)".into(),
        attribution: "Qwen".into(),
        is_community_user_import: false,
    }
}

#[test]
fn descriptor_validation_catches_modality_task_and_quant_mismatch() {
    let d = sample_descriptor();
    assert!(d.validate().is_ok());

    let mut wrong_task = d.clone();
    wrong_task.tasks.push(TaskKind::TextToMusic);
    assert!(
        wrong_task.validate().is_err(),
        "Audio task on Image descriptor rejected"
    );

    let mut bad_quant = d.clone();
    bad_quant.default_quant_id = Some("q8_missing".into());
    assert!(
        bad_quant.validate().is_err(),
        "default_quant_id must exist in quants"
    );

    let mut bad_rules = d.clone();
    bad_rules.rules.push(SlotRequirementRule {
        task: TaskKind::TextToMusic,
        required_slots: vec![],
    });
    assert!(
        bad_rules.validate().is_err(),
        "rule task must belong to descriptor tasks"
    );

    let mut missing_required_rule_slot = d;
    missing_required_rule_slot.rules[0]
        .required_slots
        .push("nonexistent_slot".into());
    assert!(
        missing_required_rule_slot.validate().is_err(),
        "rule slot must reference declared slot"
    );
}

#[test]
fn runtime_capabilities_drop_tasks_when_optional_slot_absent() {
    let d = sample_descriptor();
    let present = vec!["diffusion_model".to_string(), "vae".to_string()];
    let caps = RuntimeCapabilities::from_slots(&d.tasks, &present, &d.rules, 4, true);
    assert_eq!(
        caps.available_tasks,
        vec![TaskKind::TextToImage],
        "Edit/Reference removed without llm_vision"
    );
    assert_eq!(caps.max_batch, 4);
    assert!(caps.supports_cancel);

    let with_vision = vec!["diffusion_model".to_string(), "llm_vision".to_string()];
    let caps2 = RuntimeCapabilities::from_slots(&d.tasks, &with_vision, &d.rules, 1, false);
    assert_eq!(
        caps2.available_tasks, d.tasks,
        "order preserved when all rule slots present"
    );
    assert!(!caps2.supports_cancel);
}
