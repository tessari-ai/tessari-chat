//! Live real-weight smokes: anchored photoshoot, non-turbo negative CFG, alt checkpoint (`#[ignore]`).

use crate::job::SeedSpec;
use crate::prompt::{data, AnchorMode};
use crate::Result;

use super::accelerator::AccelerationConfig;
use super::paths::default_media_photo_root;
use super::request::PhotoPlanMode;
use super::smokekit::{
    assert_turbo_recipe, check_metal_nonblank, default_paths, mean_abs_diff, recipe_of,
    render_plan, require_completed, smoke_root, summarize_series, turbo_accel, write_manifest,
};
use super::testkit::base_plan;

#[test]
#[ignore = "live real-weight smoke; run via run_smoke.py in fresh process"]
fn smoke_qwen21_photoshoot_3_anchored() -> Result<()> {
    let out_dir = smoke_root("photoshoot_3_anchored")?;
    let mut plan = base_plan(PhotoPlanMode::Photoshoot, &out_dir);
    plan.base_prompt = "Editorial harbor promenade photoshoot of a woman in a red coat, natural daylight, consistent identity and color grading".to_string();
    plan.count = 3;
    plan.width = 1024;
    plan.height = 1024;
    plan.batch_seed = SeedSpec::Fixed(777777);
    plan.anchor_mode = AnchorMode::FullFrame;
    plan.acceleration = turbo_accel()?;
    let expected_anchor_label = AnchorMode::FullFrame.label().to_string();

    let out = render_plan(&default_paths()?, plan)?;
    require_completed(&out, 3)?;
    let (mut m, recipes) = summarize_series(
        "smoke_qwen21_photoshoot_3_anchored",
        &out,
        "3 anchored FullFrame shots Turbo",
    )?;
    let b0 = recipes[0].batch_seed;
    assert_eq!(recipes[0].anchor_source_id, None);
    for (i, r) in recipes.iter().enumerate() {
        let i_u64 = u64::try_from(i).map_err(|_| crate::Error::validation("index u64"))?;
        assert_eq!(
            r.batch_seed, b0,
            "batch_seed must be equal across all 3 shots"
        );
        assert_eq!(
            r.index_in_batch,
            u32::try_from(i).map_err(|_| crate::Error::validation("index u32"))?
        );
        assert_eq!(
            r.seed,
            b0.checked_add(i_u64)
                .ok_or_else(|| crate::Error::validation("seed add overflow"))?
        );
        assert_eq!(r.anchor_mode, expected_anchor_label);
        if i > 0 {
            assert_eq!(r.anchor_source_id.as_deref(), Some(recipes[0].id.as_str()));
            assert_eq!(
                r.anchor_source_id.as_deref(),
                Some(recipes[0].job_id.as_str())
            );
        }
        assert_turbo_recipe(r, &out.items[i].path, 1024, 1024)?;
    }
    for (a, b) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let d = mean_abs_diff(&out.items[a].path, &out.items[b].path)?;
        assert!(d > 2.0, "pairwise diff ({a},{b}) = {d} must exceed 2");
        m.pairwise_diffs.push(d);
    }
    write_manifest(&out_dir, &m)?;
    Ok(())
}

#[test]
#[ignore = "live real-weight smoke; run via run_smoke.py in fresh process"]
fn smoke_qwen21_nonturbo_negative() -> Result<()> {
    let out_dir = smoke_root("nonturbo_negative")?;
    let mut plan = base_plan(PhotoPlanMode::Series, &out_dir);
    plan.base_prompt = "A crisp studio photograph of a ceramic blue teapot on a wooden table, soft natural window light".to_string();
    plan.negative_text =
        "blurry, cartoon, painting, oversaturated, distorted, text, watermark, extra handles"
            .to_string();
    plan.count = 1;
    plan.width = 512;
    plan.height = 512;
    plan.steps = 4;
    plan.cfg = 4.0;
    plan.batch_seed = SeedSpec::Fixed(55555);
    plan.anchor_mode = AnchorMode::None;
    plan.acceleration = AccelerationConfig::off();

    let out = render_plan(&default_paths()?, plan)?;
    require_completed(&out, 1)?;
    let item = &out.items[0];
    let r = recipe_of(&item.path)?;
    assert_eq!(r.steps, 4, "mechanical 4-step graph proof");
    assert!(
        (r.cfg - 4.0).abs() < 1e-9,
        "expected cfg=4.0 true CFG branch"
    );
    assert!(!r.negative_prompt.trim().is_empty());
    assert!(r.loras.is_empty(), "Off mode must have 0 LoRAs");
    assert_eq!(r.acceleration_mode, "off");
    assert!(r.accelerator_profile_id.is_none());
    check_metal_nonblank(&r, &item.path, 10.0)?;

    let (m, _) = summarize_series(
        "smoke_qwen21_nonturbo_negative",
        &out,
        "Mechanical 4-step non-turbo CFG=4.0 negative proof (not a 32-step quality claim)",
    )?;
    write_manifest(&out_dir, &m)?;
    Ok(())
}

#[test]
#[ignore = "live real-weight smoke; run via run_smoke.py in fresh process"]
fn smoke_qwen21_alt_checkpoint_q4km() -> Result<()> {
    let mut paths = default_paths()?;
    let alt = default_media_photo_root()
        .join("diffusion_models")
        .join(data::LEGACY_GGUF);
    assert!(alt.is_file(), "alt UC-Q4_K_M checkpoint must exist");
    paths.dit_gguf = alt;

    let out_dir = smoke_root("alt_checkpoint_q4km")?;
    let mut plan = base_plan(PhotoPlanMode::Series, &out_dir);
    plan.base_prompt = "Photorealistic close-up photograph of a vintage brass compass on a map by a window, warm afternoon light".to_string();
    plan.count = 1;
    plan.width = 512;
    plan.height = 512;
    plan.batch_seed = SeedSpec::Fixed(999001);
    plan.anchor_mode = AnchorMode::None;
    plan.acceleration = turbo_accel()?;

    let out = render_plan(&paths, plan)?;
    require_completed(&out, 1)?;
    let item = &out.items[0];
    let r = recipe_of(&item.path)?;
    assert_turbo_recipe(&r, &item.path, 512, 512)?;
    assert!(
        r.model.path_or_id.contains("UC-Q4_K_M"),
        "recipe must record alt checkpoint path"
    );

    let (m, _) = summarize_series(
        "smoke_qwen21_alt_checkpoint_q4km",
        &out,
        "Alt checkpoint UC-Q4_K_M Turbo 8-step 512x512",
    )?;
    write_manifest(&out_dir, &m)?;
    Ok(())
}
