//! Orchestrator anchor chaining tests (FullFrame, Portrait crop and Edit extra-ref rule).

use std::path::PathBuf;

use crate::error::Result;
use crate::prompt::{data, portrait_crop_box, AnchorMode};
use crate::CancelToken;

use super::request::{PhotoPlanMode, SeriesStatus};
use super::run_photo_series;
use super::test_support::TempDir;
use super::testkit::{base_plan, RecRunner};

#[test]
fn orchestrator_series_fullframe_anchor_chains_frame0_after_index0() -> Result<()> {
    let tmp = TempDir::new()?;
    let mut plan = base_plan(PhotoPlanMode::Series, &tmp.path);
    plan.count = 3;
    plan.anchor_mode = AnchorMode::FullFrame;
    plan.width = 1024;
    plan.height = 1280;
    let mut r = RecRunner::new();
    let out = run_photo_series(&mut r, plan, &CancelToken::new(), &mut |_p| {})?;
    assert_eq!(out.status, SeriesStatus::Completed);
    assert_eq!(r.specs.len(), 3);

    assert!(r.specs[0].anchor_image.is_none());
    assert!(r.specs[0].anchor_source_job_id.is_none());
    assert!(r.specs[0].anchor_crop.is_none());

    for i in [1usize, 2usize] {
        assert_ne!(out.items[i].id, out.items[0].id);
        let s = &r.specs[i];
        assert_eq!(
            s.anchor_source_job_id.as_deref(),
            Some(out.items[0].id.as_str())
        );
        assert_eq!(s.anchor_source_job_id, Some(out.items[0].job_id.clone()));
        assert_eq!(s.anchor_image.as_ref(), Some(&out.items[0].path));
        assert_eq!(s.anchor_crop, None);
    }
    Ok(())
}

#[test]
fn orchestrator_series_portrait_anchor_applies_exact_crop_box() -> Result<()> {
    let tmp = TempDir::new()?;
    let mut plan = base_plan(PhotoPlanMode::Series, &tmp.path);
    plan.count = 3;
    plan.anchor_mode = AnchorMode::PortraitHeadShoulders;
    plan.width = 1280;
    plan.height = 1024;
    let mut r = RecRunner::new();
    let out = run_photo_series(&mut r, plan, &CancelToken::new(), &mut |_p| {})?;
    assert_eq!(out.items.len(), 3);
    assert_eq!(out.items[0].width, 1280);
    assert_eq!(out.items[0].height, 1024);
    assert!(r.specs[0].anchor_image.is_none());

    let expected_box = portrait_crop_box(1280, 1024);
    assert_eq!(expected_box, (256u32, 0u32, 1024u32, 460u32));
    for i in [1usize, 2usize] {
        assert_eq!(r.specs[i].anchor_crop, Some(expected_box));
        assert_eq!(r.specs[i].anchor_image.as_ref(), Some(&out.items[0].path));
        assert_eq!(
            r.specs[i].anchor_source_job_id,
            Some(out.items[0].id.clone())
        );
    }
    Ok(())
}

#[test]
fn orchestrator_edit_anchor_extra_ref_only_when_refs_lt_3_with_exact_prefix() -> Result<()> {
    let tmp = TempDir::new()?;
    let mut plan = base_plan(PhotoPlanMode::Edit, &tmp.path);
    plan.count = 2;
    plan.base_prompt = "turn jacket into blue denim".to_string();
    plan.anchor_mode = AnchorMode::FullFrame;
    plan.refs = vec![
        PathBuf::from("/in/ref-a.png"),
        PathBuf::from("/in/ref-b.png"),
    ];

    let mut r2 = RecRunner::new();
    let out2 = run_photo_series(&mut r2, plan.clone(), &CancelToken::new(), &mut |_p| {})?;
    assert_eq!(r2.specs.len(), 2);
    assert!(r2.specs[0].extra_refs.is_empty());
    assert!(!r2.specs[0]
        .full_prompt
        .starts_with("Keep the same edited style and color grading"));

    let f1 = &r2.specs[1];
    assert_eq!(
        f1.extra_refs.len(),
        1,
        "anchor must be appended as extra ref when refs < 3"
    );
    assert_eq!(f1.extra_refs[0], out2.items[0].path);
    assert_eq!((f1.input_refs.len(), f1.extra_refs.len()), (2, 1));
    assert!(f1.full_prompt.starts_with(data::EDIT_STYLE_ANCHOR_PREFIX));
    assert!(f1
        .full_prompt
        .starts_with("Keep the same edited style and color grading"));
    assert_eq!(f1.anchor_crop, None);
    assert_eq!(
        f1.anchor_source_job_id.as_deref(),
        Some(out2.items[0].id.as_str())
    );

    plan.refs = vec![
        PathBuf::from("/in/ref-a.png"),
        PathBuf::from("/in/ref-b.png"),
        PathBuf::from("/in/ref-c.png"),
    ];
    let mut r3 = RecRunner::new();
    let out3 = run_photo_series(&mut r3, plan, &CancelToken::new(), &mut |_p| {})?;
    assert_eq!(r3.specs.len(), 2);
    assert_eq!(out3.items.len(), 2);
    let g1 = &r3.specs[1];
    assert!(
        g1.extra_refs.is_empty(),
        "refs already 3 -> anchor must not be appended"
    );
    assert_eq!(g1.input_refs.len(), 3);
    assert!(!g1.full_prompt.starts_with(data::EDIT_STYLE_ANCHOR_PREFIX));
    assert!(g1.anchor_source_job_id.is_none());
    Ok(())
}
