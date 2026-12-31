//! Cluster SFX-B sampling loop determinism, cancellation and validation tests.

use std::cell::Cell;

use crate::error::Error;

use super::solver::{draw_standard_normal, run_sampler, SamplerRunConfig};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn is_val<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

fn base_run_cfg(steps: usize, guidance: f32, mode: &str) -> SamplerRunConfig {
    SamplerRunConfig {
        steps,
        dims: (1, 4, 2),
        schedule: vec![0.0; steps.saturating_add(1)],
        guidance,
        strength: 1.0,
        apg: true,
        mode: mode.to_string(),
        seed: 777,
        mask: None,
    }
}

#[test]
fn normal_draw_deterministic_and_seed_dependent() -> Res<()> {
    let a = draw_standard_normal(64, 123)?;
    let b = draw_standard_normal(64, 123)?;
    let c = draw_standard_normal(64, 124)?;
    assert_eq!(a.len(), 64);
    assert_eq!(b.len(), 64);
    assert_eq!(c.len(), 64);
    assert!(a.iter().all(|v| v.is_finite()));
    assert!(a.iter().any(|&v| v != 0.0));
    assert_eq!(a, b);
    let max_diff = a
        .iter()
        .zip(&c)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 1e-2, "different seed must change noise draws");
    Ok(())
}

#[test]
fn run_sampler_same_seed_bit_identical_and_different_seed_control() -> Res<()> {
    let mut cfg = base_run_cfg(6, 2.5, "pingpong");
    cfg.schedule = vec![1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0];
    let predict = |x: &[f32],
                   _t: f32,
                   need_neg: bool|
     -> crate::error::Result<(Vec<f32>, Option<Vec<f32>>)> {
        assert_eq!(x.len(), 8);
        let pos: Vec<f32> = x.iter().map(|v| v - 0.5).collect();
        let neg: Vec<f32> = if need_neg {
            x.iter().map(|v| 0.5 * v).collect()
        } else {
            Vec::new()
        };
        Ok((pos, if need_neg { Some(neg) } else { None }))
    };
    let o1 = run_sampler(&cfg, &[0.25; 8], || false, predict)?;
    let o2 = run_sampler(&cfg, &[0.25; 8], || false, predict)?;
    assert_eq!(o1.len(), 8);
    assert_eq!(o2.len(), 8);
    assert!(o1.iter().all(|v| v.is_finite()));
    assert_eq!(o1, o2, "same seed must be bit-identical");

    let mut cfg3 = cfg.clone();
    cfg3.seed = 778;
    let o3 = run_sampler(&cfg3, &[0.25; 8], || false, predict)?;
    assert_eq!(o3.len(), 8);
    let md = o1
        .iter()
        .zip(&o3)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(md > 1e-3, "different seed control arm must differ: {md}");
    Ok(())
}

#[test]
fn run_sampler_single_branch_guidance_one_and_euler_mode() -> Res<()> {
    let mut cfg = base_run_cfg(4, 1.0, "euler");
    cfg.schedule = vec![1.0, 0.75, 0.5, 0.25, 0.0];
    let calls = Cell::new(0usize);
    let out = run_sampler(
        &cfg,
        &[0.0; 8],
        || false,
        |x, _t, need_neg| {
            assert!(!need_neg);
            calls.set(calls.get() + 1);
            Ok((vec![0.5; x.len()], None))
        },
    )?;
    assert_eq!(out.len(), 8);
    assert_eq!(calls.get(), 4);
    let expected = vec![-0.5f32; 8];
    let close = out
        .iter()
        .zip(&expected)
        .all(|(&a, &b)| (a - b).abs() <= 1e-6);
    assert!(close, "Euler constant field drift: {out:?}");
    Ok(())
}

#[test]
fn run_sampler_cancel_stops_before_step_three_and_pre_cancelled() -> Res<()> {
    let mut cfg = base_run_cfg(5, 1.0, "pingpong");
    cfg.schedule = vec![1.0, 0.8, 0.6, 0.4, 0.2, 0.0];
    let cancel = Cell::new(false);
    let calls = Cell::new(0usize);
    let res = run_sampler(
        &cfg,
        &[0.1; 8],
        || cancel.get(),
        |_, _, _| {
            calls.set(calls.get() + 1);
            if calls.get() == 2 {
                cancel.set(true);
            }
            Ok((vec![0.1; 8], None))
        },
    );
    assert!(
        matches!(res, Err(Error::Cancelled)),
        "expected Cancelled, got {res:?}"
    );
    assert_eq!(
        calls.get(),
        2,
        "step 3 must never be predicted after cancel"
    );

    let calls_pre = Cell::new(0usize);
    let res_pre = run_sampler(
        &cfg,
        &[0.1; 8],
        || true,
        |_, _, _| {
            calls_pre.set(calls_pre.get() + 1);
            Ok((vec![0.0; 8], None))
        },
    );
    assert!(matches!(res_pre, Err(Error::Cancelled)));
    assert_eq!(calls_pre.get(), 0);
    Ok(())
}

#[test]
fn run_sampler_schedule_and_config_validation() -> Res<()> {
    let base = base_run_cfg(6, 2.5, "pingpong");
    let mut c0 = base.clone();
    c0.steps = 0;
    c0.schedule = vec![0.0];
    assert!(is_val(run_sampler(
        &c0,
        &[0.0; 8],
        || false,
        |_, _, _| { Ok((vec![0.0; 8], None)) }
    )));

    let mut c_len = base.clone();
    c_len.schedule = vec![1.0, 0.5, 0.0];
    assert!(is_val(run_sampler(
        &c_len,
        &[0.0; 8],
        || false,
        |_, _, _| { Ok((vec![0.0; 8], None)) }
    )));

    let mut c_nan = base.clone();
    c_nan.schedule[1] = f32::NAN;
    assert!(is_val(run_sampler(
        &c_nan,
        &[0.0; 8],
        || false,
        |_, _, _| { Ok((vec![0.0; 8], None)) }
    )));
    let mut c_inf = base.clone();
    c_inf.schedule[2] = f32::INFINITY;
    assert!(is_val(run_sampler(
        &c_inf,
        &[0.0; 8],
        || false,
        |_, _, _| { Ok((vec![0.0; 8], None)) }
    )));

    let mut c_mode = base.clone();
    c_mode.mode = "unknown".to_string();
    assert!(is_val(run_sampler(
        &c_mode,
        &[0.0; 8],
        || false,
        |_, _, _| { Ok((vec![0.0; 8], None)) }
    )));
    assert!(is_val(run_sampler(
        &base,
        &[0.0; 3],
        || false,
        |_, _, _| { Ok((vec![0.0; 8], None)) }
    )));
    assert!(is_val(run_sampler(
        &base,
        &[0.0; 8],
        || false,
        |_, _, _| { Ok((vec![0.0; 3], None)) }
    )));

    let mut c_mask = base.clone();
    c_mask.mask = Some(vec![1.0, 1.0, 1.0, 0.0]);
    let out = run_sampler(
        &c_mask,
        &[0.0; 8],
        || false,
        |x, _t, need_neg| {
            let pos = x.iter().map(|v| v + 0.1).collect();
            Ok((pos, if need_neg { Some(vec![0.0; 8]) } else { None }))
        },
    )?;
    assert_eq!(out.len(), 8);
    Ok(())
}
