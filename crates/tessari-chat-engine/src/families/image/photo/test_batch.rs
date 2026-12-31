//! BatchEdit lazy decoding and pre-loop count refusal tests.

use std::cell::Cell;
use std::path::PathBuf;

use crate::error::{Error, Result};
use crate::prompt::auto_latent_size;
use crate::CancelToken;

use super::orchestrator::PhotoRunner;
use super::request::{PhotoFrameSpec, PhotoPlanMode, RenderedImage, SeriesStatus};
use super::run_photo_series;
use super::test_support::TempDir;
use super::testkit::{base_plan, map_img_err, write_rgb_png, RecRunner};

struct LiveGuard<'a> {
    live: &'a Cell<u32>,
}

impl<'a> LiveGuard<'a> {
    fn enter(live: &'a Cell<u32>, peak: &Cell<u32>) -> Self {
        let now = live.get().saturating_add(1);
        live.set(now);
        if now > peak.get() {
            peak.set(now);
        }
        Self { live }
    }
}

impl Drop for LiveGuard<'_> {
    fn drop(&mut self) {
        self.live.set(self.live.get().saturating_sub(1));
    }
}

struct LazyRunner {
    live: Cell<u32>,
    peak: Cell<u32>,
    seen: Vec<(u32, u32, PathBuf)>,
}

impl PhotoRunner for LazyRunner {
    fn render(&mut self, req: PhotoFrameSpec) -> Result<RenderedImage> {
        {
            let _guard = LiveGuard::enter(&self.live, &self.peak);
            let src = req
                .input_refs
                .first()
                .ok_or_else(|| Error::validation("missing input ref"))?;
            let img = image::open(src).map_err(map_img_err)?;
            let rgb = img.to_rgb8();
            assert_eq!(
                (req.width, req.height),
                auto_latent_size("auto", rgb.width(), rgb.height()),
                "batch edit latent size derives from decoded source dimensions"
            );
            self.seen
                .push((req.width, req.height, req.input_refs[0].clone()));
        }
        Ok(RenderedImage {
            id: req.job_id.clone(),
            job_id: req.job_id.clone(),
            path: req.output_dir.join(format!("batch-{}.png", req.job_index)),
            thumb_path: None,
            width: req.width,
            height: req.height,
            duration_ms: 5,
        })
    }
}

#[test]
fn orchestrator_batch_edit_lazy_decodes_one_image_at_a_time() -> Result<()> {
    let tmp = TempDir::new()?;
    let dims = [
        (128u32, 64u32),
        (80, 160),
        (160, 96),
        (64, 128),
        (112, 144),
        (96, 64),
    ];
    let mut paths = Vec::new();
    for (i, &(w, h)) in dims.iter().enumerate() {
        let p = tmp.path.join(format!("in-{i}.png"));
        write_rgb_png(&p, w, h, [30, 120, 200])?;
        paths.push(p);
    }
    let mut plan = base_plan(PhotoPlanMode::BatchEdit, &tmp.path);
    plan.refs = paths.clone();
    plan.size_label = "auto".to_string();

    let mut r = LazyRunner {
        live: Cell::new(0),
        peak: Cell::new(0),
        seen: Vec::new(),
    };
    let out = run_photo_series(&mut r, plan, &CancelToken::new(), &mut |_p| {})?;
    assert_eq!(out.status, SeriesStatus::Completed);
    assert_eq!(out.items.len(), dims.len());
    assert_eq!(r.seen.len(), dims.len());
    assert_eq!(
        r.peak.get(),
        1,
        "peak simultaneous open decodes must be exactly 1"
    );
    assert_eq!(r.live.get(), 0, "all decodes dropped after each job");
    for (i, &(ow, oh)) in dims.iter().enumerate() {
        let expected_wh = auto_latent_size("auto", ow, oh);
        assert_eq!((r.seen[i].0, r.seen[i].1), expected_wh);
        assert_eq!(
            r.seen[i].2, paths[i],
            "batch jobs must follow input path order"
        );
    }
    Ok(())
}

#[test]
fn orchestrator_batch_edit_refuses_51_and_zero_paths_before_runner() -> Result<()> {
    let tmp = TempDir::new()?;
    for n in [0usize, 51usize] {
        let mut plan = base_plan(PhotoPlanMode::BatchEdit, &tmp.path);
        plan.refs = vec![PathBuf::from("missing-input.png"); n];
        let mut r = RecRunner::new();
        let res = run_photo_series(&mut r, plan, &CancelToken::new(), &mut |_p| {});
        match res {
            Err(Error::Validation { .. }) => {}
            other => {
                return Err(Error::conflict(format!(
                    "expected Validation refusal for count {n}, got {other:?}"
                )))
            }
        }
        assert_eq!(r.calls, 0, "count limit must refuse before calling runner");
    }
    Ok(())
}
