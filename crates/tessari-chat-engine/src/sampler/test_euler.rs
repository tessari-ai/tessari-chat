//! Euler solver hand literals, fixture parity, CFG and cancellation tests.

use std::cell::Cell;

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::{apply_cfg, euler_sample, StepProgress};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};

#[derive(Deserialize)]
struct EulerFixture {
    euler: EulerCase,
    #[serde(rename = "cfg_cases")]
    cfg_cases: Vec<CfgCase>,
}
#[derive(Deserialize)]
struct EulerCase {
    shape: Vec<usize>,
    init_x: Vec<f64>,
    sigmas: Vec<f64>,
    calls: Vec<EulerCall>,
    final_x: Vec<f64>,
}
#[derive(Deserialize)]
struct EulerCall {
    input: Vec<f64>,
    sigma: f64,
}
#[derive(Deserialize)]
struct CfgCase {
    scale: f64,
    expected: Vec<f64>,
}

#[test]
fn euler_hand_literal_trajectory_and_progress() {
    let init = Tensor::from_vec(vec![4.0f32], (1, 1), &Device::Cpu).expect("init");
    let sigmas = [2.0, 1.0, 0.0];
    let cancel = CancelToken::new();
    let mut seen_steps = Vec::new();
    let mut model_calls = 0usize;
    let mut model = |x: &Tensor, _s: f64| -> Result<Tensor> {
        model_calls += 1;
        Ok(x.affine(0.5, 0.0)?)
    };
    let mut prog = |p: StepProgress| {
        assert_eq!(p.total_steps, 2);
        seen_steps.push(p.step);
    };
    let y = euler_sample(&mut model, &init, &sigmas, &cancel, &mut prog);
    assert!(y.is_ok(), "euler hand sample failed: {y:?}");
    assert_eq!(y.expect("y").to_vec2::<f32>().expect("v"), vec![vec![1.5]]);
    assert_eq!(model_calls, 2);
    assert_eq!(seen_steps, vec![1, 2]);
}

#[test]
fn euler_fixture_replay_and_cfg_cases() {
    let f: EulerFixture =
        serde_json::from_str(include_str!("fixtures/schedule_and_euler_ref.json")).expect("json");
    let dev = Device::Cpu;
    let init_vals: Vec<f32> = f
        .euler
        .init_x
        .iter()
        .map(|&v| num_traits::ToPrimitive::to_f32(&v).expect("f"))
        .collect();
    let init = Tensor::from_vec(
        init_vals,
        candle_core::Shape::from(f.euler.shape.clone()),
        &dev,
    )
    .expect("init");
    let recorded: std::cell::RefCell<Vec<(Vec<f32>, f64)>> = std::cell::RefCell::new(Vec::new());
    let mut model = |x: &Tensor, s: f64| -> Result<Tensor> {
        recorded
            .borrow_mut()
            .push((x.flatten_all()?.to_vec1::<f32>()?, s));
        Ok(x.affine(0.5, 0.25 * s)?)
    };
    let y = euler_sample(
        &mut model,
        &init,
        &f.euler.sigmas,
        &CancelToken::new(),
        &mut |_| {},
    )
    .expect("euler fixture run");
    assert_eq!(
        recorded.borrow().len(),
        f.euler.calls.len(),
        "model call count mismatch"
    );
    for (rec, exp) in recorded.borrow().iter().zip(f.euler.calls.iter()) {
        assert!((rec.1 - exp.sigma).abs() < 1e-9, "sigma mismatch");
        for (a, b) in rec.0.iter().zip(exp.input.iter()) {
            assert!(
                (f64::from(*a) - b).abs() < 1e-5,
                "euler model input mismatch: {a} vs {b}"
            );
        }
    }
    let got: Vec<f64> = y
        .flatten_all()
        .expect("fl")
        .to_vec1::<f32>()
        .expect("v")
        .iter()
        .map(|v| f64::from(*v))
        .collect();
    for (a, b) in got.iter().zip(f.euler.final_x.iter()) {
        assert!((a - b).abs() < 1e-5, "euler fixture mismatch {a} vs {b}");
    }

    for c in &f.cfg_cases {
        let uncond = Tensor::from_vec(vec![0.5f32, -1.0, 2.0, 0.25], (2, 2), &dev).expect("u");
        let cond = Tensor::from_vec(vec![1.25f32, 0.5, -0.5, 1.0], (2, 2), &dev).expect("c");
        let out = apply_cfg(&uncond, &cond, c.scale);
        assert!(out.is_ok(), "apply_cfg failed: {out:?}");
        let got: Vec<f64> = out
            .expect("out")
            .flatten_all()
            .expect("fl")
            .to_vec1::<f32>()
            .expect("v")
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        for (a, b) in got.iter().zip(c.expected.iter()) {
            assert!((a - b).abs() < 1e-6, "cfg mismatch {a} vs {b}");
        }
    }
    // Hand literal CFG check: uncond=0.5, cond=1.25, scale=1.5 -> 0.5 + 1.5*(0.75) = 1.625
    let u = Tensor::from_vec(vec![0.5f32], 1, &dev).expect("u");
    let c = Tensor::from_vec(vec![1.25f32], 1, &dev).expect("c");
    assert_eq!(
        apply_cfg(&u, &c, 1.5)
            .expect("cfg")
            .to_vec1::<f32>()
            .expect("v"),
        vec![1.625]
    );
}

#[test]
fn euler_cancellation_before_and_between_steps() {
    let init = Tensor::from_vec(vec![4.0f32], 1, &Device::Cpu).expect("init");
    let sigmas = [3.0, 2.0, 1.0, 0.0];

    // Pre-cancelled: zero model calls
    let tok_pre = CancelToken::new();
    tok_pre.cancel();
    let calls = Cell::new(0usize);
    let mut m = |x: &Tensor, _s: f64| -> Result<Tensor> {
        calls.set(calls.get() + 1);
        Ok(x.clone())
    };
    let r_pre = euler_sample(&mut m, &init, &sigmas, &tok_pre, &mut |_| {});
    assert!(
        matches!(r_pre, Err(Error::Cancelled)),
        "expected Cancelled pre-step, got {r_pre:?}"
    );
    assert_eq!(calls.get(), 0, "model must not be called after pre-cancel");

    // Cancel inside progress after step 1 -> stops before step 2 model call
    let tok = CancelToken::new();
    let tok_cb = tok.clone();
    let calls2 = Cell::new(0usize);
    let mut m2 = |x: &Tensor, _s: f64| -> Result<Tensor> {
        calls2.set(calls2.get() + 1);
        Ok(x.clone())
    };
    let mut prog = move |p: StepProgress| {
        if p.step == 1 {
            tok_cb.cancel();
        }
    };
    let r_mid = euler_sample(&mut m2, &init, &sigmas, &tok, &mut prog);
    assert!(
        matches!(r_mid, Err(Error::Cancelled)),
        "expected Cancelled mid-run, got {r_mid:?}"
    );
    assert_eq!(
        calls2.get(),
        1,
        "model must stop after exact 1 call when cancelled in progress"
    );
}
