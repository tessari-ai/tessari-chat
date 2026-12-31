//! Tests extracted from `contract/weights.rs` to keep module files <=300 lines.

use std::path::PathBuf;

use super::*;

fn base_slots() -> Vec<WeightSlotSpec> {
    vec![
        WeightSlotSpec::new(
            "diffusion_model",
            WeightRole::Denoiser,
            true,
            vec![WeightFormat::Gguf, WeightFormat::Safetensors],
        ),
        WeightSlotSpec::new(
            "vae",
            WeightRole::Vae,
            true,
            vec![WeightFormat::Safetensors],
        ),
        WeightSlotSpec::new(
            "lora",
            WeightRole::LoraAdapter,
            false,
            vec![WeightFormat::Safetensors],
        )
        .with_file_bounds(0, 3),
    ]
}

fn file(slot: &str, name: &str) -> ModelFileSpec {
    ModelFileSpec::new(slot, PathBuf::from(name))
}

#[test]
fn slot_validation_catches_duplicate_keys_and_bad_bounds() {
    let slots = base_slots();
    assert!(validate_slots(&slots).is_ok());
    let mut dup = slots.clone();
    dup.push(slots[0].clone());
    assert!(
        validate_slots(&dup).is_err(),
        "duplicate slot keys rejected"
    );
    let mut bad_bounds = slots;
    bad_bounds[0].min_files = 2;
    bad_bounds[0].max_files = 1;
    assert!(
        validate_slots(&bad_bounds).is_err(),
        "min_files > max_files rejected"
    );
    bad_bounds[0].min_files = 1;
    bad_bounds[0].max_files = 1;
    bad_bounds[0].formats.clear();
    assert!(
        validate_slots(&bad_bounds).is_err(),
        "empty formats rejected"
    );
}

#[test]
fn file_bundle_checks_required_counts_formats_and_unknown_slots() {
    let slots = base_slots();
    assert!(validate_files_for_slots(
        &slots,
        &[
            file("diffusion_model", "model.gguf"),
            file("vae", "vae.safetensors")
        ]
    )
    .is_ok());

    let missing_vae = validate_files_for_slots(&slots, &[file("diffusion_model", "model.gguf")]);
    assert!(missing_vae.is_err());
    assert!(
        format!("{}", missing_vae.err().unwrap()).contains("vae"),
        "error names missing slot"
    );

    let unknown_slot = validate_files_for_slots(
        &slots,
        &[
            file("diffusion_model", "m.gguf"),
            file("vae", "v.safetensors"),
            file("unknown", "x.gguf"),
        ],
    );
    assert!(unknown_slot.is_err());
    assert!(
        format!("{}", unknown_slot.err().unwrap()).contains("unknown"),
        "error names unknown slot"
    );

    let wrong_format = validate_files_for_slots(
        &slots,
        &[file("diffusion_model", "m.gguf"), file("vae", "v.gguf")],
    );
    assert!(
        wrong_format.is_err(),
        "gguf rejected for vae slot that only allows safetensors"
    );

    let too_many_loras = validate_files_for_slots(
        &slots,
        &[
            file("diffusion_model", "m.gguf"),
            file("vae", "v.safetensors"),
            file("lora", "a.safetensors"),
            file("lora", "b.safetensors"),
            file("lora", "c.safetensors"),
            file("lora", "d.safetensors"),
        ],
    );
    assert!(too_many_loras.is_err(), "4 loras exceeds max 3");
}
