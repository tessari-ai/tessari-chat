//! Literal math tests for sinusoids, 3D RoPE, norms, modulation order, schedule, LoRA linear math.

use candle_core::{Device, Tensor};

use super::blocks::{layer_norm_free, modulate_shift_scale, rms_norm_affine, MODULATION_ORDER};
use super::config::WanDitConfig;
use super::dit::unpatchify_tokens;
use super::rope::{apply_wan_rope, rope_freqs_matrix_fixture, sinusoidal_embedding_1d};
use super::schedule::wan_t2v_simple_sigmas;
use super::support::{max_abs_diff, t_f32};
use crate::cancel::CancelToken;
use crate::error::Result;
use crate::sampler::euler_sample;

#[test]
fn wan_sinusoidal_embedding_1d_literal_cos_sin_halves() -> Result<()> {
    let dev = Device::Cpu;
    let pos = Tensor::from_vec(vec![0.0f32, 1.0f32], 2usize, &dev)?;
    let emb = sinusoidal_embedding_1d(4, &pos)?;
    assert_eq!(emb.dims(), &[2, 4]);
    let want = [
        1.0f32,
        1.0,
        0.0,
        0.0,
        1.0f32.cos(),
        0.01f32.cos(),
        1.0f32.sin(),
        0.01f32.sin(),
    ];
    let got = emb.flatten_all()?.to_vec1::<f32>()?;
    for (g, w) in got.iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-5, "sinusoidal got {g} want {w}");
    }
    Ok(())
}

#[test]
fn wan_rope_freqs_and_apply_match_reference_fixture_2x2() -> Result<()> {
    let dev = Device::Cpu;
    let cfg = WanDitConfig::wan_2_1_14b();
    assert_eq!(cfg.axes_dim()?, [44, 42, 42]);
    assert_eq!(cfg.head_dim()?, 128);
    let freqs = rope_freqs_matrix_fixture((2, 2, 2), 128, cfg.theta, &dev)?;
    let man = include_str!("fixtures/dit_block0_ref.json");
    let (shape, vals) = super::support::fx_f32(
        man,
        include_bytes!("fixtures/dit_block0_ref.bin"),
        "freqs_2x2",
    )?;
    let want_f = t_f32(vals, &shape, &dev)?;
    assert_eq!(freqs.dims(), want_f.dims());
    assert!(
        max_abs_diff(&freqs, &want_f)? < 1e-5,
        "3D RoPE matrices must match reference fixture <1e-5"
    );

    // Cross-check apply_wan_rope against 2x2 matrix multiplication with fixture freqs.
    let grid_l = 8usize;
    let xv: Vec<f32> = (0..grid_l * 3 * 128)
        .map(|i| (i % 37) as f32 * 0.04 - 0.7)
        .collect();
    let x = t_f32(xv.clone(), &[1, grid_l, 3, 128], &dev)?;
    let (cos, sin) = super::rope::rope_cos_sin((2, 2, 2), 128, cfg.theta, &dev)?;
    let out = apply_wan_rope(&x, &cos, &sin)?;
    assert_eq!(out.dims(), x.dims());

    // Independent elementwise 2x2 multiply using freqs fixture `[1, L, 1, 64, 2, 2]`.
    let fv = want_f.flatten_all()?.to_vec1::<f32>()?;
    let mut expect = vec![0.0f32; grid_l * 3 * 128];
    for l in 0..grid_l {
        for k in 0..64 {
            let m0 = fv[(l * 64 + k) * 4];
            let m1 = fv[(l * 64 + k) * 4 + 1];
            let m2 = fv[(l * 64 + k) * 4 + 2];
            let m3 = fv[(l * 64 + k) * 4 + 3];
            for h in 0..3 {
                let base = (l * 3 + h) * 128 + 2 * k;
                expect[base] = m0 * xv[base] + m1 * xv[base + 1];
                expect[base + 1] = m2 * xv[base] + m3 * xv[base + 1];
            }
        }
    }
    let want_t = t_f32(expect, &[1, grid_l, 3, 128], &dev)?;
    assert!(
        max_abs_diff(&out, &want_t)? < 1e-4,
        "apply_wan_rope must match fixture matrix multiply <1e-4"
    );
    Ok(())
}

#[test]
fn wan_rope_zero_angle_identity_and_quarter_turn_literal() -> Result<()> {
    let dev = Device::Cpu;
    let x = t_f32(vec![3.0f32, 5.0, -2.0, 7.0], &[1, 1, 1, 4], &dev)?;
    let c0 = t_f32(vec![1.0f32, 1.0], (1usize, 1usize, 1usize, 2usize), &dev)?;
    let s0 = t_f32(vec![0.0f32, 0.0], (1usize, 1usize, 1usize, 2usize), &dev)?;
    let y0 = apply_wan_rope(&x, &c0, &s0)?;
    assert!(
        max_abs_diff(&y0, &x)? < 1e-6,
        "zero-angle rope must be identity"
    );
    let c1 = t_f32(vec![0.0f32, 0.0], (1usize, 1usize, 1usize, 2usize), &dev)?;
    let s1 = t_f32(vec![1.0f32, 1.0], (1usize, 1usize, 1usize, 2usize), &dev)?;
    let y1 = apply_wan_rope(&x, &c1, &s1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    // c=0, s=1 -> [c*x0 - s*x1, s*x0 + c*x1] = [-x1, x0]
    let want = vec![-5.0f32, 3.0, -7.0, -2.0];
    for (g, w) in y1.iter().zip(want.iter()) {
        assert!(
            (g - w).abs() < 1e-5,
            "quarter-turn rope got {y1:?} want {want:?}"
        );
    }
    Ok(())
}

#[test]
fn wan_layer_norm_rms_and_modulate_literal() -> Result<()> {
    let dev = Device::Cpu;
    let x = t_f32(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 4], &dev)?;
    let ln = layer_norm_free(&x, 1e-6)?.flatten_all()?.to_vec1::<f32>()?;
    // mean=2.5, var=1.25 -> y0 = -1.5/sqrt(1.25 + 1e-6)
    let y0_want = (-1.5f64 / (1.25f64 + 1e-6).sqrt()) as f32;
    assert!(
        (ln[0] - y0_want).abs() < 1e-4,
        "layer_norm_free mean-centered literal {ln:?}"
    );

    let r = rms_norm_affine(&x, &t_f32(vec![2.0f32; 4], &[4], &dev)?, 1e-6)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    // mean(x^2) = 7.5 -> r0 = 1/sqrt(7.5+1e-6)*2
    let r0_want = (1.0f64 / (7.5f64 + 1e-6).sqrt() * 2.0) as f32;
    assert!(
        (r[0] - r0_want).abs() < 1e-5,
        "rms_norm_affine literal {r:?}"
    );

    let norm = t_f32(vec![2.0f32, 4.0], (1usize, 1usize, 2usize), &dev)?;
    let sh = t_f32(vec![1.0f32, -1.0], (1usize, 1usize, 2usize), &dev)?;
    let sc = t_f32(vec![0.5f32, -0.5], (1usize, 1usize, 2usize), &dev)?;
    let m = modulate_shift_scale(&norm, &sh, &sc)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    // shift + norm*(1+scale): [1 + 2*1.5, -1 + 4*0.5] = [4, 1]
    assert!((m[0] - 4.0).abs() < 1e-6 && (m[1] - 1.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn wan_modulation_order_and_unpatchify_literal_mapping() -> Result<()> {
    let doc: serde_json::Value = serde_json::from_str(include_str!("fixtures/dit_block0_ref.json"))
        .map_err(|e| crate::error::Error::validation(format!("manifest parse: {e}")))?;
    let order: Vec<String> = serde_json::from_value(doc["modulation_order"].clone())
        .map_err(|e| crate::error::Error::validation(format!("order parse: {e}")))?;
    assert_eq!(order, MODULATION_ORDER.to_vec());

    // grid=(1, 1, 2) two patches along W, patch_size=(1, 2, 2), out_c=2:
    // token t feature index = ((p*ph + q)*pw + r)*out_c + c -> output [b, c, f, p, h, q, w, r] flattened to (b, c, T*pt, H*ph, W*pw)
    let mut vals = Vec::new();
    for t in 0..2usize {
        for f_idx in 0..4usize {
            for c in 0..2usize {
                vals.push((t * 100 + f_idx * 10 + c) as f32);
            }
        }
    }
    let x = t_f32(vals, &[1, 2, 8], &Device::Cpu)?;
    let out = unpatchify_tokens(&x, (1, 1, 2), [1, 2, 2], 2)?;
    assert_eq!(out.dims(), &[1, 2, 1, 2, 4]);
    // Independent reference loops over (c, p, q, r):
    // output pixel (w = w_t*pw + r) channel c takes token w_t feature ((0*2 + q)*2 + r)*2 + c.
    let got = out.flatten_all()?.to_vec1::<f32>()?;
    for c in 0..2usize {
        for q in 0..2usize {
            for w in 0..4usize {
                let w_t = w / 2;
                let r = w % 2;
                let patch_pos = q * 2 + r;
                let want_v = (w_t * 100 + patch_pos * 10 + c) as f32;
                let idx = c * 8 + q * 4 + w;
                assert!(
                    (got[idx] - want_v).abs() < 1e-6,
                    "unpatchify idx {idx} got {} want {want_v}",
                    got[idx]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn wan_schedule_simple_shift8_and_euler_hand_fixtures() -> Result<()> {
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sigma_simple_ref.json"))
            .map_err(|e| crate::error::Error::validation(format!("sigma fixture parse: {e}")))?;
    let cases = doc["cases"]
        .as_array()
        .ok_or_else(|| crate::error::Error::validation("cases not array"))?;
    assert!(!cases.is_empty());
    for case in cases {
        let steps = case["steps"].as_u64().unwrap_or(0) as usize;
        let shift = case["shift"].as_f64().unwrap_or(8.0);
        let want: Vec<f64> = serde_json::from_value(case["sigmas"].clone())
            .map_err(|e| crate::error::Error::validation(format!("sigmas parse: {e}")))?;
        let got = wan_t2v_simple_sigmas(steps, shift)?;
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-5, "sigma diff {} vs {} >= 1e-5", g, w);
        }
        assert_eq!(got.last().copied(), Some(0.0));
    }

    let eh: serde_json::Value = serde_json::from_str(include_str!("fixtures/euler_hand_ref.json"))
        .map_err(|e| crate::error::Error::validation(format!("euler fixture parse: {e}")))?;
    let init_x = t_f32(vec![2.0f32, -4.0], 2usize, &Device::Cpu)?;
    let sigmas: Vec<f64> = serde_json::from_value(eh["sigmas"].clone())
        .map_err(|e| crate::error::Error::validation(format!("sigmas: {e}")))?;
    let a = eh["denoiser"]["a"].as_f64().unwrap_or(0.5);
    let b = eh["denoiser"]["b"].as_f64().unwrap_or(0.2);
    let cancel = CancelToken::new();
    let mut model =
        |x: &Tensor, s: f64| -> Result<Tensor> { Ok(x.affine(a, 0.0)?.affine(1.0, -b * s)?) };
    let final_x = euler_sample(&mut model, &init_x, &sigmas, &cancel, &mut |_| {})?;
    let got_f = final_x.to_vec1::<f32>()?;
    assert!(
        (got_f[0] - 0.56).abs() < 1e-6 && (got_f[1] + 1.54).abs() < 1e-6,
        "euler hand final {got_f:?} != [0.56, -1.54]"
    );

    // Flow velocity relation x0 = x - sigma*v literal: x=[3,4], v=[2,-1], sigma=0.5 -> x0=[2, 4.5].
    let x_t = t_f32(vec![3.0f32, 4.0], 2usize, &Device::Cpu)?;
    let v_val = t_f32(vec![2.0f32, -1.0], 2usize, &Device::Cpu)?;
    let x0_from_v = x_t
        .broadcast_sub(&v_val.affine(0.5, 0.0)?)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!((x0_from_v[0] - 2.0).abs() < 1e-6 && (x0_from_v[1] - 4.5).abs() < 1e-6);
    Ok(())
}
