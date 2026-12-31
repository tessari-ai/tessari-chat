//! Live real-weight smokes: create, edit with 2 refs, and reference mode (`#[ignore]`).

use std::path::PathBuf;

use crate::job::SeedSpec;
use crate::prompt::AnchorMode;
use crate::{Error, Result};

use super::request::PhotoPlanMode as PlanMode;
use super::smokekit::{
    assert_turbo_recipe, default_paths, mean_abs_diff, read_manifest, recipe_of, render_plan,
    require_completed, smoke_root, summarize_series, turbo_accel, write_manifest,
};
use super::testkit::base_plan;

#[test]
#[ignore = "live real-weight smoke; run via run_smoke.py in fresh process"]
fn smoke_qwen21_create_1024x1280() -> Result<()> {
    let paths = default_paths()?;
    assert!(paths.dit_gguf.to_string_lossy().contains("Q5_K_M"));
    let out_dir = smoke_root("create_1024x1280")?;
    let mut plan = base_plan(PlanMode::Series, &out_dir);
    plan.base_prompt = "Photorealistic editorial portrait of a woman in a red wool coat standing at a sunny harbor railing, golden hour rim light, natural skin texture, detailed fabric weave, 85mm lens".to_string();
    plan.negative_text = "blurry, low quality, cartoon, painting, watermark, text".to_string();
    plan.count = 1;
    plan.width = 1024;
    plan.height = 1280;
    plan.batch_seed = SeedSpec::Fixed(20261230);
    plan.anchor_mode = AnchorMode::None;
    plan.acceleration = turbo_accel()?;

    let out = render_plan(&paths, plan)?;
    require_completed(&out, 1)?;
    let item = &out.items[0];
    let r = recipe_of(&item.path)?;
    assert_turbo_recipe(&r, &item.path, 1024, 1280)?;
    assert!(r.model.path_or_id.contains("Q5_K_M"));
    assert_eq!((r.batch_seed, r.seed), (20261230, 20261230));
    let (m, _) = summarize_series(
        "smoke_qwen21_create_1024x1280",
        &out,
        "Turbo 8-step Q5_K_M 1024x1280",
    )?;
    write_manifest(&out_dir, &m)?;
    Ok(())
}

#[test]
#[ignore = "live real-weight smoke; run via run_smoke.py in fresh process"]
fn smoke_qwen21_edit_with_ref() -> Result<()> {
    let prev = read_manifest(&smoke_root("create_1024x1280")?.join("manifest.json"))?;
    let main_png = PathBuf::from(
        prev.png_paths
            .first()
            .ok_or_else(|| Error::validation("smoke 1 manifest has no png"))?,
    );
    assert!(main_png.is_file(), "smoke 1 output PNG must exist first");

    let out_dir = smoke_root("edit_with_ref")?;
    let src_img = image::open(&main_png)
        .map_err(|e| Error::validation(format!("open smoke1 for crop: {e}")))?;
    let (cw, ch) = (src_img.width() / 2, src_img.height() / 2);
    let second_ref = out_dir.join("ref_second_crop.png");
    src_img
        .crop_imm(cw / 2, ch / 2, cw, ch)
        .to_rgb8()
        .save(&second_ref)
        .map_err(|e| Error::validation(format!("save second ref: {e}")))?;
    assert!(main_png.is_file() && second_ref.is_file());

    let tmpl = crate::families::image::qwen_te::build_ti2i_text("recolor coat", 2)?;
    assert!(
        tmpl.contains("<image1>") && tmpl.contains("<image2>"),
        "2-ref template must emit <image1> and <image2>"
    );

    let mut plan = base_plan(PlanMode::Edit, &out_dir);
    plan.base_prompt = "Change the red wool coat to deep emerald green while preserving natural skin tones, harbor light and photorealistic detail".to_string();
    plan.count = 1;
    plan.width = 1024;
    plan.height = 1280;
    plan.batch_seed = SeedSpec::Fixed(20261231);
    plan.anchor_mode = AnchorMode::None;
    plan.refs = vec![main_png.clone(), second_ref];
    plan.acceleration = turbo_accel()?;

    let out = render_plan(&default_paths()?, plan)?;
    require_completed(&out, 1)?;
    let item = &out.items[0];
    let r = recipe_of(&item.path)?;
    assert_turbo_recipe(&r, &item.path, 1024, 1280)?;
    assert_eq!(r.mode, PlanMode::Edit.slug());
    let diff = mean_abs_diff(&item.path, &main_png)?;
    assert!(
        diff > 5.0,
        "edit mean abs diff {diff} must exceed 5 vs main input"
    );

    let (mut m, _) = summarize_series(
        "smoke_qwen21_edit_with_ref",
        &out,
        "Edit main + second crop (2 refs)",
    )?;
    m.diff_vs_main_ref = Some(diff);
    write_manifest(&out_dir, &m)?;
    Ok(())
}

#[test]
#[ignore = "live real-weight smoke; run via run_smoke.py in fresh process"]
fn smoke_qwen21_reference_mode() -> Result<()> {
    let prev = read_manifest(&smoke_root("create_1024x1280")?.join("manifest.json"))?;
    let ref_png = PathBuf::from(
        prev.png_paths
            .first()
            .ok_or_else(|| Error::validation("smoke 1 manifest has no png"))?,
    );
    assert!(ref_png.is_file(), "reference image must exist");

    let out_dir = smoke_root("reference_mode")?;
    let mut plan = base_plan(PlanMode::Series, &out_dir);
    plan.base_prompt = "Keep the harbor and red coat subject from the reference, reimagined in bright morning sunlight, photorealistic photograph".to_string();
    plan.count = 1;
    plan.width = 1024;
    plan.height = 1024;
    plan.batch_seed = SeedSpec::Fixed(20261232);
    plan.anchor_mode = AnchorMode::None;
    plan.refs = vec![ref_png];
    plan.acceleration = turbo_accel()?;

    let out = render_plan(&default_paths()?, plan)?;
    require_completed(&out, 1)?;
    let item = &out.items[0];
    let r = recipe_of(&item.path)?;
    assert_turbo_recipe(&r, &item.path, 1024, 1024)?;
    assert_eq!(
        r.mode, "series",
        "canonical ImageReference maps to Series slug"
    );

    let (m, _) = summarize_series("smoke_qwen21_reference_mode", &out, "Reference preset: TaskKind::ImageReference mapping = PhotoPlanMode::Series with 1 input ref (1024x1024)")?;
    write_manifest(&out_dir, &m)?;
    Ok(())
}
