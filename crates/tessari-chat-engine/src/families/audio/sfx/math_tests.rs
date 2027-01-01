//! Cluster SFX-B schedule, guidance and single-step solver math tests.

use crate::error::Error;

use super::config::StableAudioConfig;
use super::guidance::{apg_combine, apg_reference, linear_cfg, ApgConfig};
use super::schedule::{
    make_schedule, shift_timestep, shifted_full_timestep, shifted_logsnr_timestep,
};
use super::solver::{euler_step, pingpong_step};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type ApgFixture = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn is_val<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

fn close64(a: f32, b: f64, tol: f64) -> bool {
    (f64::from(a) - b).abs() <= tol
}

fn close_vec(a: &[f32], expected: &[f32], tol: f32) -> bool {
    a.len() == expected.len() && a.iter().zip(expected).all(|(&x, &e)| close(x, e, tol))
}

fn sa_smoke_test_cfg() -> Res<StableAudioConfig> {
    Ok(StableAudioConfig::from_json_bytes(include_bytes!(
        "fixtures/model_config.json"
    ))?)
}

fn apg_cfg(strength: f32) -> ApgConfig {
    ApgConfig {
        dims: (1, 2, 2),
        guidance: 2.5,
        strength,
    }
}

#[test]
fn shift_logsnr_timestep_matches_python_goldens_and_endpoints() -> Res<()> {
    assert!(close64(
        shifted_logsnr_timestep(0.25, 118),
        0.5124973965,
        1e-6
    ));
    assert!(close64(
        shifted_logsnr_timestep(0.5, 118),
        0.8909031788,
        1e-6
    ));
    assert!(close64(
        shifted_logsnr_timestep(0.75, 118),
        0.9844802434,
        1e-6
    ));
    assert!(close64(shifted_logsnr_timestep(0.5, 0), 0.8909031788, 1e-6));
    assert_eq!(shifted_logsnr_timestep(0.0, 118), 0.0);
    assert_eq!(shifted_logsnr_timestep(1.0, 118), 1.0);
    assert_eq!(shifted_logsnr_timestep(-0.25, 118), 0.0);
    assert_eq!(shifted_logsnr_timestep(1.25, 118), 1.0);
    Ok(())
}

#[test]
fn shift_full_timestep_default_override_sine_and_dispatch() -> Res<()> {
    let cfg = sa_smoke_test_cfg()?;
    assert!(close64(
        shifted_full_timestep(&cfg, 0.5, 200),
        0.6224593312,
        1e-6
    ));
    assert!(close64(
        shifted_full_timestep(&cfg, 0.5, 1024),
        0.6524894622,
        1e-6
    ));
    let mut sine = cfg.clone();
    sine.distribution_shift_use_sine = true;
    assert!(close64(
        shifted_full_timestep(&sine, 0.5, 200),
        0.8292457864,
        1e-6
    ));
    assert!(close64(
        shifted_full_timestep(&sine, 0.5, 1024),
        0.8546768383,
        1e-6
    ));
    let mut over = cfg.clone();
    over.distribution_shift_base_shift = 1.5;
    over.distribution_shift_max_shift = 1.5;
    assert!(close64(
        shifted_full_timestep(&over, 0.5, 1000),
        0.817574501,
        1e-6
    ));

    assert!(close64(shift_timestep(&cfg, 0.5, 118)?, 0.8909031788, 1e-6));
    let mut full = cfg.clone();
    full.distribution_shift_type = "full".to_string();
    assert!(close64(
        shift_timestep(&full, 0.5, 200)?,
        0.6224593312,
        1e-6
    ));
    let mut none = cfg.clone();
    none.distribution_shift_type = "none".to_string();
    assert!(close64(shift_timestep(&none, 0.37, 118)?, 0.37, 1e-6));
    let mut bad = cfg.clone();
    bad.distribution_shift_type = "unsupported".to_string();
    assert!(is_val(shift_timestep(&bad, 0.5, 118)));

    assert_eq!(shifted_full_timestep(&cfg, -0.1, 200), 0.0);
    assert_eq!(shifted_full_timestep(&cfg, 1.1, 200), 1.0);
    assert_eq!(shifted_full_timestep(&cfg, 0.0, 200), 0.0);
    assert_eq!(shifted_full_timestep(&cfg, 1.0, 200), 1.0);
    Ok(())
}

#[test]
fn make_schedule_contract_and_validation() -> Res<()> {
    let cfg = sa_smoke_test_cfg()?;
    let s = make_schedule(&cfg, 8, 118)?;
    assert_eq!(s.len(), 9);
    assert_eq!(s[0], 1.0);
    assert_eq!(s[8], 0.0);
    for i in 0..7 {
        assert!(
            s[i] > s[i + 1],
            "schedule must strictly decrease at {i}: {s:?}"
        );
    }
    assert!(s[7] >= s[8]);
    assert!(is_val(make_schedule(&cfg, 0, 118)));
    Ok(())
}

fn apg_fixture() -> ApgFixture {
    (
        vec![1.0, 2.0, -0.5, 3.0],
        vec![0.4, -0.2, 0.8, 1.2],
        vec![-0.6, 0.1, 0.2, -0.4],
        vec![0.9, 2.05, -0.7, 2.7],
        vec![1.0, 0.0],
    )
}

#[test]
fn apg_reference_and_combine_python_literals() -> Res<()> {
    let (x, pos, neg, expected_ref, mask) = apg_fixture();
    let r = apg_reference(&x, &pos, 0.25)?;
    assert_eq!(r.len(), 4);
    assert!(
        close_vec(&r, &expected_ref, 1e-6),
        "apg_reference mismatch: {r:?}"
    );
    let out = apg_combine(&pos, &neg, &r, Some(&mask), apg_cfg(1.0))?;
    assert_eq!(out.len(), 4);
    assert!(
        close_vec(&out, &[1.8232418, -0.8248379, 0.8, 1.2], 1e-5),
        "apg output mismatch: {out:?}"
    );
    Ok(())
}

#[test]
fn apg_strength_extremes_masked_positions_and_validation() -> Res<()> {
    let (x, pos, neg, _, mask) = apg_fixture();
    let r = vec![0.9, 2.05, -0.7, 2.7];
    let s0 = apg_combine(&pos, &neg, &r, Some(&mask), apg_cfg(0.0))?;
    assert_eq!(s0.len(), 4);
    assert!(
        close_vec(&s0, &[1.9, -0.65, 1.7, 3.6], 1e-5),
        "strength 0 mismatch: {s0:?}"
    );
    let s1 = apg_combine(&pos, &neg, &r, Some(&mask), apg_cfg(1.0))?;
    assert_eq!(s1.len(), 4);
    assert!(close(s1[2], pos[2], 1e-6) && close(s1[3], pos[3], 1e-6));
    assert!(
        !close(s1[0], s0[0], 1e-3),
        "strength must change update direction"
    );
    let nomask = apg_combine(&pos, &neg, &r, None, apg_cfg(1.0))?;
    assert_eq!(nomask.len(), 4);
    assert!(!close(nomask[2], s1[2], 1e-3));

    assert!(is_val(apg_reference(&x[..3], &pos, 0.25)));
    let bad_pos = apg_combine(&pos[..3], &neg, &r, Some(&mask), apg_cfg(1.0));
    assert!(is_val(bad_pos));
    let bad_mask = apg_combine(&pos, &neg, &r, Some(&mask[..1]), apg_cfg(1.0));
    assert!(is_val(bad_mask));
    let zero_c = ApgConfig {
        dims: (1, 0, 2),
        ..apg_cfg(1.0)
    };
    assert!(is_val(apg_combine(&pos, &neg, &r, None, zero_c)));
    Ok(())
}

#[test]
fn linear_cfg_guidance_points_and_validation() -> Res<()> {
    let (_, pos, neg, _, _) = apg_fixture();
    let g = linear_cfg(&pos, &neg, 2.5)?;
    assert_eq!(g.len(), 4);
    assert!(
        close_vec(&g, &[1.9, -0.65, 1.7, 3.6], 1e-5),
        "linear cfg 2.5: {g:?}"
    );
    let g0 = linear_cfg(&pos, &neg, 0.0)?;
    assert!(close_vec(&g0, &[-0.6, 0.1, 0.2, -0.4], 1e-6));
    let g1 = linear_cfg(&pos, &neg, 1.0)?;
    assert!(close_vec(&g1, &[0.4, -0.2, 0.8, 1.2], 1e-6));
    assert!(is_val(linear_cfg(&pos[..2], &neg, 2.5)));
    Ok(())
}

#[test]
fn solver_steps_pingpong_and_euler_exact_literals() -> Res<()> {
    let pp = pingpong_step(&[1.5, -2.0], &[0.5, 1.0], &[0.25, -0.5], 0.5, 0.25)?;
    assert_eq!(pp, vec![1.0, -2.0]);
    let eu = euler_step(&[1.5, -2.0], &[0.5, -0.25], 0.5, 0.25)?;
    assert_eq!(eu, vec![1.375, -1.9375]);
    let bad_pp = pingpong_step(&[1.5, -2.0], &[0.5, 1.0], &[0.25], 0.5, 0.25);
    assert!(is_val(bad_pp));
    let bad_eu = euler_step(&[1.5], &[0.5, -0.25], 0.5, 0.25);
    assert!(is_val(bad_eu));
    Ok(())
}
