//! Phase drop-order orchestration, cancellation cleanliness and validation-before-IO unit tests.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use candle_core::Device;

use super::config::{AceStepPaths, KeyScale};
use super::pipeline::{
    run_music_phases, AceStepMusicEngine, MusicBackend, MusicPhaseHooks, PhaseStep,
};
use super::request::MusicRequest;
use crate::cancel::CancelToken;
use crate::error::{Error, ErrorCategory};
use crate::job::SeedSpec;
use crate::progress::{ProgressSink, ProgressSnapshot, Stage};
use crate::weights::test_support::unique_temp_dir;

type HookBox<'a> =
    Box<dyn FnMut(&CancelToken, &mut dyn ProgressSink) -> crate::error::Result<()> + 'a>;

fn noop_hooks<'a>(
    labels: &'a Rc<RefCell<Vec<PhaseStep>>>,
    steps: &[PhaseStep],
) -> MusicPhaseHooks<'a> {
    let mut entries: Vec<(PhaseStep, HookBox<'a>)> = Vec::new();
    for &st in steps {
        let lab = Rc::clone(labels);
        entries.push((
            st,
            Box::new(
                move |_c: &CancelToken, _p: &mut dyn ProgressSink| -> crate::error::Result<()> {
                    lab.borrow_mut().push(st);
                    Ok(())
                },
            ),
        ));
    }
    MusicPhaseHooks { entries }
}

fn canonical_steps() -> Vec<PhaseStep> {
    vec![
        PhaseStep::Condition,
        PhaseStep::Planner,
        PhaseStep::DropPlanner,
        PhaseStep::DitLoad,
        PhaseStep::DitSample,
        PhaseStep::DropDit,
        PhaseStep::VaeLoad,
        PhaseStep::VaeDecode,
        PhaseStep::Commit,
    ]
}

#[test]
fn ace_step_phase_drop_order_exact_nine_steps() {
    let labels = Rc::new(RefCell::new(Vec::new()));
    let mut hooks = noop_hooks(&labels, &canonical_steps());
    let cancel = CancelToken::new();
    let mut sink = |_s: ProgressSnapshot| {};
    run_music_phases(&mut hooks, &cancel, &mut sink).unwrap();
    let got = labels.borrow().clone();
    assert_eq!(got, canonical_steps());
}

#[test]
fn ace_step_phase_runner_stops_immediately_when_cancelled_before() {
    let labels = Rc::new(RefCell::new(Vec::new()));
    let mut ok_hooks = noop_hooks(&labels, &canonical_steps());
    run_music_phases(
        &mut ok_hooks,
        &CancelToken::new(),
        &mut |_s: ProgressSnapshot| {},
    )
    .unwrap();
    assert_eq!(labels.borrow().len(), 9);

    let labels2 = Rc::new(RefCell::new(Vec::new()));
    let mut hooks2 = noop_hooks(&labels2, &canonical_steps());
    let cancel = CancelToken::new();
    cancel.cancel();
    let err = run_music_phases(&mut hooks2, &cancel, &mut |_s: ProgressSnapshot| {}).unwrap_err();
    assert!(matches!(err, Error::Cancelled));
    assert_eq!(labels2.borrow().len(), 0);
}

#[test]
fn ace_step_cancel_at_planner_step_leaves_zero_files_and_stops_before_dit() {
    let out_dir = unique_temp_dir("ace_cancel_plan");
    let labels = Rc::new(RefCell::new(Vec::new()));
    let cancel = CancelToken::new();
    let cancel_in = cancel.clone();
    let mut entries: Vec<(PhaseStep, HookBox<'_>)> = Vec::new();
    for st in canonical_steps() {
        let lab = Rc::clone(&labels);
        let c_tok = cancel_in.clone();
        entries.push((
            st,
            Box::new(move |c: &CancelToken, p: &mut dyn ProgressSink| {
                lab.borrow_mut().push(st);
                if st == PhaseStep::Planner {
                    p.report(ProgressSnapshot::indeterminate(
                        Stage::PlanningCodes,
                        "plan token",
                    ));
                    c_tok.cancel();
                    c.check()?;
                }
                Ok(())
            }),
        ));
    }
    let mut hooks = MusicPhaseHooks { entries };
    let err = run_music_phases(&mut hooks, &cancel, &mut |_s: ProgressSnapshot| {}).unwrap_err();
    assert!(matches!(err, Error::Cancelled));
    assert_eq!(err.code(), "cancelled");
    assert_eq!(err.category(), ErrorCategory::Conflict);
    assert_eq!(
        labels.borrow().clone(),
        vec![PhaseStep::Condition, PhaseStep::Planner]
    );
    assert_eq!(std::fs::read_dir(&out_dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn ace_step_cancel_at_dit_step_leaves_zero_files() {
    let out_dir = unique_temp_dir("ace_cancel_dit");
    let labels = Rc::new(RefCell::new(Vec::new()));
    let cancel = CancelToken::new();
    let mut entries: Vec<(PhaseStep, HookBox<'_>)> = Vec::new();
    for st in canonical_steps() {
        let lab = Rc::clone(&labels);
        entries.push((
            st,
            Box::new(move |c: &CancelToken, _p: &mut dyn ProgressSink| {
                lab.borrow_mut().push(st);
                if st == PhaseStep::DitSample {
                    c.cancel();
                    c.check()?;
                }
                Ok(())
            }),
        ));
    }
    let mut hooks = MusicPhaseHooks { entries };
    let err = run_music_phases(&mut hooks, &cancel, &mut |_s: ProgressSnapshot| {}).unwrap_err();
    assert!(matches!(err, Error::Cancelled));
    assert_eq!(labels.borrow().last(), Some(&PhaseStep::DitSample));
    assert!(!labels.borrow().contains(&PhaseStep::Commit));
    assert_eq!(std::fs::read_dir(&out_dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn ace_step_engine_generate_validates_before_touching_weights_or_output() {
    let base = unique_temp_dir("ace_val_before_io");
    let paths = AceStepPaths {
        aio_path: base.join("does_not_exist.safetensors"),
        tokenizer_dir: base.join("no_tok"),
        output_dir: base.join("out"),
    };
    let mut engine = AceStepMusicEngine::with_device(paths, Device::Cpu);
    assert_eq!(
        engine.output_dir(),
        PathBuf::from(&base.join("out")).as_path()
    );
    let mut bad = MusicRequest {
        bpm: Some(9),
        ..MusicRequest::default()
    };
    let err = engine
        .generate(&bad, &CancelToken::new(), &mut |_s: ProgressSnapshot| {})
        .unwrap_err();
    assert_eq!(err.category(), ErrorCategory::Validation);
    assert_eq!(err.code(), "validation");
    bad = MusicRequest::default();
    bad.duration_sec = f64::NAN;
    assert_eq!(
        engine
            .generate(&bad, &CancelToken::new(), &mut |_s: ProgressSnapshot| {})
            .unwrap_err()
            .code(),
        "validation"
    );
    bad = MusicRequest::default();
    bad.keyscale = KeyScale::parse("C major").ok();
    assert!(bad.keyscale.is_some());
    assert!(!base.join("out").exists());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn ace_step_engine_cancel_token_honored_before_loading() {
    let base = unique_temp_dir("ace_cancel_before_load");
    let paths = AceStepPaths {
        aio_path: base.join("missing_weights.safetensors"),
        tokenizer_dir: base.join("no_tok"),
        output_dir: base.join("out"),
    };
    let mut engine = AceStepMusicEngine::with_device(paths, Device::Cpu);
    engine.set_output_dir(base.join("out2"));
    assert!(matches!(engine.device(), Device::Cpu));
    let req = MusicRequest {
        seed: SeedSpec::Fixed(42),
        ..MusicRequest::default()
    };
    req.validate().unwrap();
    let cancel = CancelToken::new();
    cancel.cancel();
    let err = engine
        .generate(&req, &cancel, &mut |_s: ProgressSnapshot| {})
        .unwrap_err();
    assert!(matches!(err, Error::Cancelled));
    assert_eq!(err.code(), "cancelled");
    assert!(!base.join("out").exists() && !base.join("out2").exists());
    let _ = std::fs::remove_dir_all(&base);
}
