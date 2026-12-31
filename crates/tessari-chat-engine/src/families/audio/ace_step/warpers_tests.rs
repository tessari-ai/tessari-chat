//! Planner sampling warper literals, seeded RNG repeatability, sigmas and Euler velocity tests.

use candle_core::{Device, Tensor};
use rand::rngs::StdRng;
use rand::SeedableRng;

use super::ode::{euler_velocity_sample, simple_flow_sigmas};
use super::planner::PlannerGenParams;
use super::sample::{
    apply_sampling_warpers, pick_planner_token, planner_cfg_logits, PlannerSamplingParams,
    TokenIdBands,
};
use crate::cancel::CancelToken;
use crate::error::Error;
use crate::progress::{ProgressSnapshot, Stage};
use crate::ErrorCategory;

fn params(top_k: usize, top_p: f64, min_p: f64) -> PlannerSamplingParams {
    PlannerSamplingParams {
        cfg_scale: 1.5,
        temperature: 0.85,
        top_p,
        top_k,
        min_p,
    }
}

#[test]
fn ace_step_planner_cfg_literal_vector_and_cfg1_branch() {
    let cond = [2.0f32, 4.0, -1.0];
    let uncond = [0.0f32, 1.0, 3.0];
    let got = planner_cfg_logits(&cond, Some(&uncond), 1.5).unwrap();
    for (g, e) in got.iter().zip([3.0f32, 5.5, -3.0]) {
        assert!((g - e).abs() < 1e-6);
    }
    assert_eq!(
        planner_cfg_logits(&cond, Some(&uncond), 1.0).unwrap(),
        cond.to_vec()
    );
    assert_eq!(
        planner_cfg_logits(&cond, Some(&uncond), 0.0).unwrap(),
        uncond.to_vec()
    );
    assert_eq!(planner_cfg_logits(&cond, None, 1.5).unwrap(), cond.to_vec());
}

#[test]
fn ace_step_top_k_warper_keeps_ties_and_threshold() {
    let logits = [1.0f32, 5.0, 5.0, 0.5];
    let got = apply_sampling_warpers(&logits, &params(2, 1.0, 0.0)).unwrap();
    assert_eq!(got[0], f32::MIN);
    assert_eq!(got[1], 5.0);
    assert_eq!(got[2], 5.0);
    assert_eq!(got[3], f32::MIN);
    let off = apply_sampling_warpers(&logits, &params(0, 1.0, 0.0)).unwrap();
    assert_eq!(off, logits.to_vec());
}

#[test]
fn ace_step_min_p_warper_relative_threshold() {
    let l4 = 4.0f32.ln();
    let logits = [0.0f32, l4]; // softmax = [0.2, 0.8]
    let keep = apply_sampling_warpers(&logits, &params(0, 1.0, 0.2)).unwrap();
    assert_ne!(keep[0], f32::MIN);
    assert_ne!(keep[1], f32::MIN);
    let drop_low = apply_sampling_warpers(&logits, &params(0, 1.0, 0.3)).unwrap();
    assert_eq!(drop_low[0], f32::MIN);
    assert_eq!(drop_low[1], l4);
}

#[test]
fn ace_step_top_p_warper_keeps_crossing_token_and_shift() {
    let logits = [2.0f32, 1.0, 0.0]; // softmax approx [0.665, 0.245, 0.09]
    let got = apply_sampling_warpers(&logits, &params(0, 0.7, 0.0)).unwrap();
    assert_ne!(got[0], f32::MIN);
    assert_ne!(got[1], f32::MIN);
    assert_eq!(got[2], f32::MIN);
    let off = apply_sampling_warpers(&logits, &params(0, 1.0, 0.0)).unwrap();
    assert_eq!(off, logits.to_vec());
}

#[test]
fn ace_step_warper_composition_topk_before_topp() {
    let logits = [5.0f32, 4.0, 3.0, 2.0];
    let got = apply_sampling_warpers(&logits, &params(2, 0.99, 0.0)).unwrap();
    assert_ne!(got[0], f32::MIN);
    assert_ne!(got[1], f32::MIN);
    assert_eq!(got[2], f32::MIN);
    assert_eq!(got[3], f32::MIN);
}

#[test]
fn ace_step_greedy_mapping_with_and_without_eos() {
    let bands = TokenIdBands::default();
    let mut rng = StdRng::seed_from_u64(1);
    let t0 = pick_planner_token(&[10.0, 1.0, 9.0], true, 0.0, &bands, &mut rng).unwrap();
    assert_eq!(t0, 151_645);
    let t1 = pick_planner_token(&[1.0, 2.0, 9.0], true, 0.0, &bands, &mut rng).unwrap();
    assert_eq!(t1, 151_670);
    let t2 = pick_planner_token(&[1.0, 2.0, 9.0], false, 0.0, &bands, &mut rng).unwrap();
    assert_eq!(t2, 151_671);
}

#[test]
fn ace_step_seeded_sampling_repeatable_bounds_and_seed_control() {
    let bands = TokenIdBands::default();
    let logits: Vec<f32> = (0..32).map(|i| (i as f32 % 5.0) * 0.8 - 1.0).collect();
    let mut r1 = StdRng::seed_from_u64(42);
    let mut r2 = StdRng::seed_from_u64(42);
    let mut r3 = StdRng::seed_from_u64(43);
    let s1: Vec<u32> = (0..24)
        .map(|_| pick_planner_token(&logits, false, 0.85, &bands, &mut r1).unwrap())
        .collect();
    let s2: Vec<u32> = (0..24)
        .map(|_| pick_planner_token(&logits, false, 0.85, &bands, &mut r2).unwrap())
        .collect();
    let s3: Vec<u32> = (0..24)
        .map(|_| pick_planner_token(&logits, false, 0.85, &bands, &mut r3).unwrap())
        .collect();
    assert_eq!(s1, s2);
    assert_ne!(s1, s3);
    for id in &s1 {
        assert!(*id >= 151_669 && *id < 215_669);
    }
}

#[test]
fn ace_step_planner_defaults_match_c04_frozen_values() {
    planner_cfg_logits(&[1.0], None, 1.0).unwrap();
    let sp = PlannerSamplingParams::default();
    assert!((sp.cfg_scale - 1.5).abs() < 1e-12);
    assert!((sp.temperature - 0.85).abs() < 1e-12);
    assert!((sp.top_p - 0.9).abs() < 1e-12);
    assert_eq!(sp.top_k, 50);
    assert!((sp.min_p - 0.0).abs() < 1e-12);
    let gp = PlannerGenParams::default();
    assert!((gp.cfg_scale - 1.5).abs() < 1e-12);
}

#[test]
fn ace_step_simple_scheduler_sigmas_match_reference_literal() {
    let s8 = simple_flow_sigmas(8, 3.0).unwrap();
    assert_eq!(s8.len(), 9);
    let expected8 = [
        1.0,
        0.9545454382896423,
        0.8999999761581421,
        0.8333333134651184,
        0.75,
        0.6428571343421936,
        0.5,
        0.30000001192092896,
        0.0,
    ];
    for (a, b) in s8.iter().zip(expected8) {
        assert!((a - b).abs() < 1e-5, "got {a} expected {b}");
    }
    assert_eq!(simple_flow_sigmas(4, 3.0).unwrap().len(), 5);
    assert!(simple_flow_sigmas(0, 3.0).is_err());
}

#[test]
fn ace_step_euler_velocity_constant_field_exact_and_progress() {
    let dev = Device::Cpu;
    let init_x = Tensor::ones((1, 2), candle_core::DType::F32, &dev).unwrap();
    let sigmas = [1.0f64, 0.5, 0.0];
    let cancel = CancelToken::new();
    let mut events = Vec::new();
    let mut sink = |snap: ProgressSnapshot| {
        events.push(snap);
    };
    let out = euler_velocity_sample(
        &mut |_x, _t| Ok(Tensor::full(2.5f32, (1, 2), &dev).unwrap()),
        &init_x,
        &sigmas,
        &cancel,
        &mut sink,
    )
    .unwrap();
    let v = out.to_vec2::<f32>().unwrap();
    assert!((v[0][0] - (-1.5)).abs() < 1e-5);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].stage, Stage::Sampling);
    assert_eq!(events[0].step, Some(1));
    assert_eq!(events[0].total_steps, Some(2));
}

#[test]
fn ace_step_euler_velocity_linear_ode_and_timestep_args() {
    let dev = Device::Cpu;
    let init_x = Tensor::from_vec(vec![1.0f32, 4.0], 2, &dev).unwrap();
    let sigmas = [1.0f64, 0.5, 0.0];
    let cancel = CancelToken::new();
    let mut seen_t = Vec::new();
    let mut sink = |_s: ProgressSnapshot| {};
    let out = euler_velocity_sample(
        &mut |x, t| {
            seen_t.push(t);
            x.affine(-1.0, 0.0).map_err(Error::from)
        },
        &init_x,
        &sigmas,
        &cancel,
        &mut sink,
    )
    .unwrap();
    assert_eq!(seen_t, vec![1.0, 0.5]);
    let v = out.to_vec1::<f32>().unwrap();
    assert!((v[0] - 2.25).abs() < 1e-6);
    assert!((v[1] - 9.0).abs() < 1e-6);
}

#[test]
fn ace_step_euler_velocity_cancel_after_progress_stops_and_bad_sigmas() {
    let dev = Device::Cpu;
    let init_x = Tensor::ones((1, 1), candle_core::DType::F32, &dev).unwrap();
    let sigmas = [1.0f64, 0.5, 0.0];
    let cancel = CancelToken::new();
    let mut sink = |_s: ProgressSnapshot| {};
    euler_velocity_sample(
        &mut |_x, _t| Ok(Tensor::zeros((1, 1), candle_core::DType::F32, &dev).unwrap()),
        &init_x,
        &sigmas,
        &cancel,
        &mut sink,
    )
    .unwrap();

    let cancel2 = CancelToken::new();
    let cancel_in_cb = cancel2.clone();
    let mut sink2 = move |_s: ProgressSnapshot| {
        cancel_in_cb.cancel();
    };
    let mut calls = 0usize;
    let err = euler_velocity_sample(
        &mut |_x, _t| {
            calls += 1;
            Ok(Tensor::zeros((1, 1), candle_core::DType::F32, &dev).unwrap())
        },
        &init_x,
        &sigmas,
        &cancel2,
        &mut sink2,
    )
    .unwrap_err();
    assert!(matches!(err, Error::Cancelled));
    assert_eq!(err.code(), "cancelled");
    assert_eq!(err.category(), ErrorCategory::Conflict);
    assert_eq!(calls, 1);
    assert!(euler_velocity_sample(
        &mut |_x, _t| Ok(init_x.clone()),
        &init_x,
        &[0.5],
        &CancelToken::new(),
        &mut |_s: ProgressSnapshot| {}
    )
    .is_err());
}
