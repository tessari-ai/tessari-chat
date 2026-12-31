//! Cluster SFX-E DiT pure math parity tests against pinned reference literals.

use candle_core::{Device, Tensor};

use super::ditmath::{
    adaln_plain_rmsnorm, gate_sigmoid_1_minus, modulation_plane, packed_swiglu, partial_neox_rope,
    value_mask_attention,
};
use crate::nn::math::{apply_rope_half, rotary_cos_sin};

use super::testkit::{close_vec64, is_val, tf};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
fn mod_planes_permutation_exact_mapping() -> Res<()> {
    let dev = Device::Cpu;
    let mut cols = Vec::new();
    for v in [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0] {
        cols.push(tf(&[v, v], &[1, 1, 2], &dev)?);
    }
    let refs: Vec<&Tensor> = cols.iter().collect();
    let m = Tensor::cat(&refs, 1)?;
    let expected = [20.0f32, 10.0, 30.0, 50.0, 40.0, 60.0];
    for (role, &exp) in expected.iter().enumerate() {
        let p = modulation_plane(&m, role)?;
        assert_eq!(p.dims(), &[1, 1, 2]);
        let pv = p.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(pv, vec![exp, exp], "plane({role}) mismatch");
    }
    assert!(is_val(modulation_plane(&m, 6)));
    Ok(())
}

#[test]
fn gate_sigmoid_one_minus_not_inverted() -> Res<()> {
    let dev = Device::Cpu;
    let p0 = tf(&[0.0, 0.0], &[1, 1, 2], &dev)?;
    let g0 = gate_sigmoid_1_minus(&p0)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(g0.len(), 2);
    assert!(close_vec64(
        &g0,
        &[0.7310585786300049, 0.7310585786300049],
        1e-6
    ));
    let p2 = tf(&[-1.0, 1.0], &[1, 1, 2], &dev)?;
    let g2 = gate_sigmoid_1_minus(&p2)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(close_vec64(&g2, &[0.8807970779778823, 0.5], 1e-6));
    Ok(())
}

#[test]
fn adaln_norm_times_one_plus_scale_plus_shift() -> Res<()> {
    let dev = Device::Cpu;
    let x = tf(&[1.0, -1.0], &[1, 1, 2], &dev)?;
    let gamma = tf(&[1.0, 2.0], &[2], &dev)?;
    let scale = tf(&[0.5, -0.25], &[1, 1, 2], &dev)?;
    let shift = tf(&[1.0, 2.0], &[1, 1, 2], &dev)?;
    let y = adaln_plain_rmsnorm(&x, &gamma, &scale, &shift, 1e-5)?;
    let yv = y.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(yv.len(), 2);
    assert!(close_vec64(
        &yv,
        &[2.4999925000562495, 0.5000074999437505],
        1e-6
    ));
    let wrong = [1.49999750001875, 2.49999750001875];
    assert!(
        (f64::from(yv[0]) - wrong[0]).abs() > 0.5,
        "must use 1+scale not raw scale"
    );
    let bad_s = tf(&[0.5], &[1, 1, 1], &dev)?;
    assert!(is_val(adaln_plain_rmsnorm(
        &x, &gamma, &bad_s, &shift, 1e-5
    )));
    Ok(())
}

#[test]
fn partial_neox_rope_rotates_prefix_leaves_tail_bit_exact() -> Res<()> {
    let dev = Device::Cpu;
    let x = tf(
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, 2.5, -1.5, 3.5, -2.5,
            0.5, 4.5,
        ],
        &[1, 1, 3, 6],
        &dev,
    )?;
    let rotary_dims = 4;
    let start_pos = 2;
    let theta = 10000.0;
    let out = partial_neox_rope(&x, rotary_dims, start_pos, theta)?;
    assert_eq!(out.dims(), &[1, 1, 3, 6]);

    let tail_out = out.narrow(3, 4, 2)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        tail_out,
        vec![5.0, 6.0, -5.0, -6.0, 0.5, 4.5],
        "tail must be bit-unchanged"
    );

    let head0 = out
        .narrow(3, 0, 4)?
        .narrow(2, 0, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(head0.len(), 4);
    assert!(close_vec64(
        &head0,
        &[
            -3.1440391170241875,
            1.9196053465598233,
            -0.33914308281574557,
            4.039197360052977
        ],
        1e-5
    ));

    let (cos4, sin4) = rotary_cos_sin(start_pos, 3, 4, theta, &dev)?;
    let expect_h = apply_rope_half(&x.narrow(3, 0, 4)?, &cos4, &sin4)?;
    let e_all = out.narrow(3, 0, 4)?.flatten_all()?.to_vec1::<f32>()?;
    let ex_all = expect_h.flatten_all()?.to_vec1::<f32>()?;
    assert!(close_vec64(
        &e_all,
        &ex_all.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>(),
        1e-6
    ));

    let (cos6, sin6) = rotary_cos_sin(start_pos, 3, 6, theta, &dev)?;
    let full = apply_rope_half(&x, &cos6, &sin6)?;
    let full_tail = full.narrow(3, 4, 2)?.flatten_all()?.to_vec1::<f32>()?;
    let tail_diff = tail_out
        .iter()
        .zip(&full_tail)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        tail_diff > 1e-3,
        "control arm: full-dim rotation must change tail"
    );

    let zero_rot = partial_neox_rope(&x, 0, start_pos, theta)?;
    assert_eq!(
        zero_rot.flatten_all()?.to_vec1::<f32>()?,
        x.flatten_all()?.to_vec1::<f32>()?
    );
    assert!(is_val(partial_neox_rope(&x, 8, start_pos, theta)));
    Ok(())
}

#[test]
fn packed_swiglu_up_first_gate_second_and_bias() -> Res<()> {
    let dev = Device::Cpu;
    let input = tf(&[1.0, 0.0], &[1, 1, 2], &dev)?;
    let w = tf(&[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0], &[4, 2], &dev)?;
    let w_out = tf(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &dev)?;
    let o0 = packed_swiglu(&input, &w, None, &w_out, None)?;
    assert_eq!(o0.dims(), &[1, 1, 2]);
    let v0 = o0.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        close_vec64(&v0, &[2.8577223804672998, 7.856110320303268], 1e-5),
        "swiglu no-bias mismatch: {v0:?}"
    );

    let b = tf(&[0.5, -0.5, 1.0, -2.0], &[4], &dev)?;
    let o1 = packed_swiglu(&input, &w, Some(&b), &w_out, None)?;
    let v1 = o1.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        close_vec64(&v1, &[5.892082740227451, 2.642391233933647], 1e-5),
        "swiglu with-bias mismatch: {v1:?}"
    );

    let w_odd = tf(&[1.0; 6], &[3, 2], &dev)?;
    assert!(is_val(packed_swiglu(&input, &w_odd, None, &w_out, None)));
    Ok(())
}

#[test]
fn value_mask_multiplies_v_after_softmax_reference() -> Res<()> {
    let dev = Device::Cpu;
    let q = tf(&[1.0, 0.0, 1.0, 0.0], &[1, 1, 2, 2], &dev)?;
    let k = tf(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2], &dev)?;
    let v = tf(&[10.0, 20.0, 50.0, 60.0], &[1, 1, 2, 2], &dev)?;
    let vm = tf(&[1.0, 0.0], &[1, 1, 2, 1], &dev)?;

    let out = value_mask_attention(&q, &k, &v, Some(&vm), 1.0)?;
    assert_eq!(out.dims(), &[1, 1, 2, 2]);
    let flat = out.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(flat.len(), 4);
    assert!(
        close_vec64(&flat[..2], &[7.310585786300049, 14.621171572600097], 1e-5),
        "masked v out: {flat:?}"
    );
    assert!(close_vec64(
        &flat[2..],
        &[7.310585786300049, 14.621171572600097],
        1e-5
    ));
    assert!(
        (f64::from(flat[0]) - 10.0).abs() > 1.0,
        "output must NOT be renormalized by masked prob mass"
    );

    let nomask = value_mask_attention(&q, &k, &v, None, 1.0)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(close_vec64(
        &nomask[..2],
        &[20.757656854799805, 30.757656854799805],
        1e-5
    ));
    Ok(())
}
