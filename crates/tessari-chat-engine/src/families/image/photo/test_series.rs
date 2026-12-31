//! Orchestrator tests: modes, seeds, fallback shots, error continuation and cancellation.

use crate::error::{Error, Result};
use crate::job::SeedSpec;
use crate::prompt::{data, shot_for_slot};
use crate::{progress::ProgressSnapshot, CancelToken};

use super::request::{PhotoPlanMode, SeriesStatus};
use super::test_support::TempDir;
use super::testkit::{base_plan, RecRunner};
use super::{run_photo_series, QWEN21_FAMILY_ID};

#[test]
fn orchestrator_series_seeds_batch_and_shot_pose_wrapper_exact() -> Result<()> {
    let tmp = TempDir::new()?;
    let mut plan = base_plan(PhotoPlanMode::Series, &tmp.path);
    plan.count = 3;
    plan.scenes = vec![
        "rainy street at night".to_string(),
        String::new(),
        "seaside cafe".to_string(),
    ];
    plan.batch_seed = SeedSpec::Fixed(4242);
    plan.steps = 8;
    plan.cfg = 1.0;

    let mut r = RecRunner::new();
    let out = run_photo_series(
        &mut r,
        plan.clone(),
        &CancelToken::new(),
        &mut |_p: ProgressSnapshot| {},
    )?;
    assert_eq!(out.status, SeriesStatus::Completed);
    assert_eq!(out.items.len(), 3);
    assert_eq!(r.specs.len(), 3);
    assert_eq!(r.calls, 3);
    assert_eq!(plan.batch_seed, SeedSpec::Fixed(4242));

    for (i, s) in r.specs.iter().enumerate() {
        let iu = u64::try_from(i).map_err(|_| Error::validation("idx u64"))?;
        let want_seed = 4242u64
            .checked_add(iu)
            .ok_or_else(|| Error::validation("seed add"))?;
        assert_eq!(s.batch_seed, 4242);
        assert_eq!(s.seed, want_seed, "seed must be batch_seed + job_index");
        assert_eq!(out.items[i].seed, want_seed);
        assert_eq!(out.items[i].batch_seed, 4242);
        assert_eq!(s.steps, 8);
        assert_eq!(s.anchor_source_job_id, None);
        assert!(s.anchor_image.is_none());
    }
    assert_ne!(out.items[0].seed, out.items[1].seed);
    assert!(r.specs[0].full_prompt.contains(data::SHOT_POSE_HEAD));
    assert!(r.specs[0].full_prompt.contains("rainy street at night"));
    assert_eq!(
        r.specs[1].full_prompt,
        format!("{}\nStyle: {}", plan.base_prompt, plan.style)
    );
    assert!(r.specs[2].full_prompt.contains(data::SHOT_POSE_HEAD));
    assert_eq!(QWEN21_FAMILY_ID, "qwen-image-2.1");
    Ok(())
}

#[test]
fn orchestrator_photoshoot_3_and_20_fallback_and_collage2x2() -> Result<()> {
    let tmp = TempDir::new()?;
    for (count, expect_n) in [(3u32, 3usize), (20u32, 20usize)] {
        let mut plan = base_plan(PhotoPlanMode::Photoshoot, &tmp.path);
        plan.count = count;
        plan.scenes = Vec::new();
        let mut r = RecRunner::new();
        let out = run_photo_series(&mut r, plan, &CancelToken::new(), &mut |_p| {})?;
        assert_eq!(out.status, SeriesStatus::Completed);
        assert_eq!(out.items.len(), expect_n);
        assert_eq!(r.specs.len(), expect_n);
        for (i, spec) in r.specs.iter().take(expect_n).enumerate() {
            let shot = shot_for_slot(i);
            assert!(
                spec.full_prompt.contains(shot),
                "fallback photoshoot prompt {i} must contain slot shot '{shot}', got {}",
                spec.full_prompt
            );
        }
    }

    let mut cp = base_plan(PhotoPlanMode::Collage2x2, &tmp.path);
    cp.count = 4;
    cp.scenes = vec![
        "alpha".into(),
        "beta".into(),
        "gamma".into(),
        "delta".into(),
    ];
    cp.anchor_mode = crate::prompt::AnchorMode::FullFrame;
    let mut cr = RecRunner::new();
    let cout = run_photo_series(&mut cr, cp, &CancelToken::new(), &mut |_p| {})?;
    assert_eq!(cout.items.len(), 1);
    assert_eq!(cr.specs.len(), 1);
    let prompt = &cr.specs[0].full_prompt;
    assert!(prompt.contains("Top-left: alpha"), "{prompt}");
    assert!(prompt.contains("Top-right: beta"), "{prompt}");
    assert!(prompt.contains("Bottom-left: gamma"), "{prompt}");
    assert!(prompt.contains("Bottom-right: delta"), "{prompt}");
    assert!(cr.specs[0].anchor_image.is_none());
    assert!(cr.specs[0].anchor_source_job_id.is_none());
    Ok(())
}

#[test]
fn orchestrator_non_cancel_errors_continue_and_all_fail_named_err() -> Result<()> {
    let tmp = TempDir::new()?;
    let mut plan = base_plan(PhotoPlanMode::Series, &tmp.path);
    plan.count = 4;
    plan.scenes = vec!["s0".into(), "s1".into(), "s2".into(), "s3".into()];
    let mut r = RecRunner::new();
    r.fail_indices = vec![0, 2];
    let out = run_photo_series(&mut r, plan.clone(), &CancelToken::new(), &mut |_p| {})?;
    assert_eq!(out.status, SeriesStatus::Partial);
    assert_eq!(r.calls, 4, "non-cancel errors must continue remaining jobs");
    assert_eq!(out.items.len(), 2);
    assert_eq!(out.items[0].index_in_batch, 1);
    assert_eq!(out.items[1].index_in_batch, 3);
    assert_eq!(out.failures.len(), 2);
    assert_eq!(out.failures[0].item_index, 0);
    assert_eq!(out.failures[1].item_index, 2);

    let mut all_r = RecRunner::new();
    all_r.fail_indices = vec![0, 1, 2, 3];
    let res = run_photo_series(&mut all_r, plan, &CancelToken::new(), &mut |_p| {});
    assert_eq!(all_r.calls, 4);
    match res {
        Err(Error::Conflict { message }) => {
            assert!(message.contains("injected frame failure"), "{message}");
        }
        other => {
            return Err(Error::conflict(format!(
                "expected Conflict all-fail, got {other:?}"
            )))
        }
    }
    Ok(())
}

#[test]
fn orchestrator_cancel_returns_completed_items_and_stops_runner_calls() -> Result<()> {
    let tmp = TempDir::new()?;
    let mut plan = base_plan(PhotoPlanMode::Series, &tmp.path);
    plan.count = 5;
    plan.scenes = vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()];

    let cancel = CancelToken::new();
    let mut r = RecRunner::new();
    r.cancel_at_call = Some(2);
    r.cancel_token = Some(cancel.clone());
    let out = run_photo_series(&mut r, plan.clone(), &cancel, &mut |_p| {})?;
    assert_eq!(out.status, SeriesStatus::Cancelled);
    assert_eq!(
        out.items.len(),
        2,
        "completed frames 0 and 1 must be retained"
    );
    assert_eq!(r.calls, 3, "runner must stop being called after cancel");

    let pre = CancelToken::new();
    pre.cancel();
    let mut r2 = RecRunner::new();
    let out2 = run_photo_series(&mut r2, plan, &pre, &mut |_p| {})?;
    assert_eq!(out2.status, SeriesStatus::Cancelled);
    assert!(out2.items.is_empty());
    assert_eq!(r2.calls, 0, "pre-cancelled run must not call runner at all");
    Ok(())
}
