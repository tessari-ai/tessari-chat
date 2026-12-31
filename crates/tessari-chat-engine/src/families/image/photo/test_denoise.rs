//! Unit tests for velocity Euler update, CFG denoise loop and cancellation.

use candle_core::{Device, Tensor};

use super::denoise::{flow_euler_velocity_step, run_velocity_denoise};
use crate::error::{Error, Result};
use crate::{sampler::StepProgress, CancelToken};

#[test]
fn flow_euler_velocity_step_matches_hand_literals_and_final_x0() -> Result<()> {
    let x = Tensor::from_vec(vec![2.0f32, -1.0], (1usize, 2usize), &Device::Cpu)?;
    let v = Tensor::from_vec(vec![1.5f32, -2.0], (1usize, 2usize), &Device::Cpu)?;
    let y = flow_euler_velocity_step(&x, &v, 0.8, 0.3)?;
    let yv = y.flatten_all()?.to_vec1::<f32>()?;
    assert!((yv[0] - 1.25).abs() < 1e-6, "y[0]={}", yv[0]);
    assert!(yv[1].abs() < 1e-6, "y[1]={}", yv[1]);

    let last = flow_euler_velocity_step(&x, &v, 0.8, 0.0)?;
    let lv = last.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        (lv[0] - 0.8).abs() < 1e-6 && (lv[1] - 0.6).abs() < 1e-6,
        "last={lv:?}"
    );

    assert!(flow_euler_velocity_step(&x, &v, 0.8, -0.1).is_err());
    assert!(flow_euler_velocity_step(&x, &x.reshape((2, 1))?, 0.8, 0.3).is_err());
    Ok(())
}

fn scalar_ref_run(init: f32, sigmas: &[f32], vel: f32) -> f32 {
    let mut acc = init;
    for w in sigmas.windows(2) {
        acc += (w[1] - w[0]) * vel;
    }
    acc
}

#[test]
fn velocity_denoise_cfg_call_count_and_combination_exact() -> Result<()> {
    let sigmas = [1.0f64, 0.75, 0.5, 0.25, 0.0];
    let init = Tensor::from_vec(vec![0.0f32; 4], (1usize, 4usize), &Device::Cpu)?;

    let mut calls_pos = 0u32;
    let mut prog_pos = Vec::new();
    let mut m_pos = |_x: &Tensor, _s: f64, is_uncond: bool| -> Result<Tensor> {
        calls_pos = calls_pos.saturating_add(1);
        let val = if is_uncond { 0.5f32 } else { 2.0f32 };
        Ok(Tensor::from_vec(
            vec![val; 4],
            (1usize, 4usize),
            &Device::Cpu,
        )?)
    };
    let out1 = run_velocity_denoise(
        &init,
        &sigmas,
        1.0,
        true,
        &mut m_pos,
        &CancelToken::new(),
        &mut |p: StepProgress| prog_pos.push(p),
    )?;
    assert_eq!(calls_pos, 4);
    assert_eq!(prog_pos.len(), 4);
    let o1v = out1.flatten_all()?.to_vec1::<f32>()?;
    let expected_1 = scalar_ref_run(0.0, &[1.0, 0.75, 0.5, 0.25, 0.0], 2.0);
    assert!((o1v[0] - expected_1).abs() < 1e-5 && (o1v[0] - (-2.0)).abs() < 1e-5);

    let mut calls_cfg = 0u32;
    let mut m_cfg = |_x: &Tensor, _s: f64, is_uncond: bool| -> Result<Tensor> {
        calls_cfg = calls_cfg.saturating_add(1);
        let val = if is_uncond { 0.5f32 } else { 2.0f32 };
        Ok(Tensor::from_vec(
            vec![val; 4],
            (1usize, 4usize),
            &Device::Cpu,
        )?)
    };
    let out4 = run_velocity_denoise(
        &init,
        &sigmas,
        4.0,
        true,
        &mut m_cfg,
        &CancelToken::new(),
        &mut |_p| {},
    )?;
    assert_eq!(
        calls_cfg, 8,
        "cfg=4 with negative must call model twice per step"
    );
    let o4v = out4.flatten_all()?.to_vec1::<f32>()?;
    // Combined velocity v_neg + 4*(v_cond - v_neg) = 0.5 + 4*1.5 = 6.5
    assert!((o4v[0] - (-6.5)).abs() < 1e-5, "got {}", o4v[0]);
    let expected_4 = scalar_ref_run(0.0, &[1.0, 0.75, 0.5, 0.25, 0.0], 6.5);
    assert!((o4v[0] - expected_4).abs() < 1e-5);

    let mut calls_no_neg = 0u32;
    let mut m_noneg = |_x: &Tensor, _s: f64, _is_uncond: bool| -> Result<Tensor> {
        calls_no_neg = calls_no_neg.saturating_add(1);
        Ok(Tensor::from_vec(
            vec![2.0f32; 4],
            (1usize, 4usize),
            &Device::Cpu,
        )?)
    };
    let out_noneg = run_velocity_denoise(
        &init,
        &sigmas,
        4.0,
        false,
        &mut m_noneg,
        &CancelToken::new(),
        &mut |_p| {},
    )?;
    assert_eq!(
        calls_no_neg, 4,
        "cfg>1 without negative prompt disables dual CFG calls"
    );
    let onv = out_noneg.flatten_all()?.to_vec1::<f32>()?;
    assert!((onv[0] - (-2.0)).abs() < 1e-5);
    Ok(())
}

#[test]
fn velocity_denoise_cancel_stops_after_exact_model_calls() -> Result<()> {
    let sigmas = [1.0f64, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.0];
    let init = Tensor::from_vec(vec![1.0f32; 4], (1usize, 4usize), &Device::Cpu)?;
    for (cfg, k_expected) in [(1.0f64, 3usize), (4.0f64, 4usize)] {
        let cancel = CancelToken::new();
        let cancel_in = cancel.clone();
        let mut calls = 0usize;
        let mut m = |_x: &Tensor, _s: f64, _u: bool| -> Result<Tensor> {
            calls = calls.saturating_add(1);
            if calls == k_expected {
                cancel_in.cancel();
            }
            Ok(Tensor::from_vec(
                vec![1.0f32; 4],
                (1usize, 4usize),
                &Device::Cpu,
            )?)
        };
        let res = run_velocity_denoise(&init, &sigmas, cfg, true, &mut m, &cancel, &mut |_p| {});
        assert!(
            matches!(res, Err(Error::Cancelled)),
            "expected Cancelled for cfg={cfg}"
        );
        assert_eq!(
            calls, k_expected,
            "model calls after cancel mismatch for cfg={cfg}"
        );
    }
    Ok(())
}

#[test]
fn photo_engine_default_bounds_sdpa_query_chunk() {
    let q = super::Qwen21EngineConfig::default().q_chunk;
    assert!(
        (32..=1024).contains(&q),
        "default q_chunk must be positive and bounded (32..=1024) to cap scores memory, got {q}"
    );
}
