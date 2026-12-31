//! GPU/device INT8 dequant exactness and pooled Metal buffer reuse safety tests.

use std::io::Write as _;

use candle_core::{DType, Device};

use super::dequantize_int8_weight_rows;
use crate::error::{Error, Result};
use crate::metal_device;

fn assert_dequant_matches(
    q_bytes: &[u8],
    scales: &[f32],
    out_features: usize,
    in_features: usize,
    got: &[f32],
) -> Result<f32> {
    let expected_len = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::validation("expected len overflow"))?;
    if got.len() != expected_len {
        return Err(Error::validation(format!(
            "output len {} != expected {expected_len}",
            got.len()
        )));
    }
    let mut max_err = 0.0f32;
    for (r, &s) in scales.iter().enumerate() {
        let row = &q_bytes[r * in_features..(r + 1) * in_features];
        let grow = &got[r * in_features..(r + 1) * in_features];
        for (&b, &g) in row.iter().zip(grow.iter()) {
            let exp = f32::from(i8::from_le_bytes([b])) * s;
            max_err = max_err.max((g - exp).abs());
        }
    }
    Ok(max_err)
}

#[test]
fn int8_dequant_all_256_bytes_and_shapes_exact_on_cpu_and_metal() -> Result<()> {
    let out_features = 32usize;
    let in_features = 256usize;
    let mut q_bytes = Vec::with_capacity(out_features * in_features);
    for r in 0..out_features {
        for c in 0..in_features {
            let b = (r + c) % 256;
            q_bytes.push(u8::try_from(b).map_err(|_| Error::validation("byte u8"))?);
        }
    }
    let mut seen = [false; 256];
    for &b in &q_bytes {
        if let Some(slot) = seen.get_mut(usize::from(b)) {
            *slot = true;
        }
    }
    assert!(
        seen.iter().all(|&s| s),
        "corpus must cover all 256 byte values"
    );

    let scales: Vec<f32> = (0..out_features)
        .map(|r| {
            let rf = f32::from(u16::try_from(r).unwrap_or(0));
            (rf - 31.0) * 0.03125
        })
        .collect();

    let cpu_w = dequantize_int8_weight_rows(
        &q_bytes,
        &scales,
        out_features,
        in_features,
        DType::F32,
        &Device::Cpu,
    )?;
    assert_eq!(cpu_w.dims(), &[out_features, in_features]);
    let cpu_vec = cpu_w.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(
        assert_dequant_matches(&q_bytes, &scales, out_features, in_features, &cpu_vec)?,
        0.0,
        "CPU dequant must be bit-exact"
    );

    let mdev = metal_device(0)?;
    let m_w = dequantize_int8_weight_rows(
        &q_bytes,
        &scales,
        out_features,
        in_features,
        DType::F32,
        &mdev,
    )?;
    assert_eq!(m_w.dims(), &[out_features, in_features]);
    let m_vec = m_w
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_err = assert_dequant_matches(&q_bytes, &scales, out_features, in_features, &m_vec)?;
    assert!(
        max_err < 1e-6,
        "Metal dequant max_abs_err {max_err} >= 1e-6"
    );

    // Control arm: perturbing output element 0 by +5.0 must be rejected by the 1e-6 predicate.
    let mut perturbed_out = m_vec.clone();
    if let Some(first) = perturbed_out.first_mut() {
        *first += 5.0;
    }
    let pert_err =
        assert_dequant_matches(&q_bytes, &scales, out_features, in_features, &perturbed_out)?;
    assert!(pert_err > 4.9, "control arm did not perturb ({pert_err})");

    let bf_w = dequantize_int8_weight_rows(
        &q_bytes,
        &scales,
        out_features,
        in_features,
        DType::BF16,
        &mdev,
    )?;
    assert_eq!(bf_w.dtype(), DType::BF16);
    assert_eq!(bf_w.dims(), &[out_features, in_features]);
    let bf_f = bf_w
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bf_ulp_ok = |got: &[f32]| -> bool {
        got.iter()
            .zip(cpu_vec.iter())
            .all(|(&g, &e)| (g - e).abs() <= 1e-4 + 0.01 * e.abs())
    };
    assert!(
        bf_ulp_ok(&bf_f),
        "BF16 dequant exceeds 1-ULP BF16 bound vs exact F32 ref"
    );
    let mut bf_pert = bf_f.clone();
    if let Some(first) = bf_pert.first_mut() {
        *first += 5.0;
    }
    assert!(
        !bf_ulp_ok(&bf_pert),
        "BF16 control arm failed to reject +5.0 perturbation"
    );
    Ok(())
}

#[test]
fn metal_dequant_repeated_calls_exact_and_cache_stable() -> Result<()> {
    let out_features = 2048usize;
    let in_features = 2048usize;
    let mdev = metal_device(0)?;

    // 12 iterations with different byte patterns & scales: checks pooled buffers never alias stale data.
    for iter in 0..12usize {
        let shift = iter.wrapping_mul(37) % 256;
        let q_bytes: Vec<u8> = (0..out_features * in_features)
            .map(|i| {
                let v = (i % 256 + shift) % 256;
                u8::try_from(v).unwrap_or(0)
            })
            .collect();
        let iter_f = f32::from(u16::try_from(iter).unwrap_or(0));
        let scales: Vec<f32> = (0..out_features)
            .map(|r| 0.001 * f32::from(u16::try_from(r % 97 + 1).unwrap_or(1)) + iter_f * 1e-4)
            .collect();
        let w = dequantize_int8_weight_rows(
            &q_bytes,
            &scales,
            out_features,
            in_features,
            DType::F32,
            &mdev,
        )?;
        assert_eq!(w.dims(), &[out_features, in_features]);
        let got = w.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let err = assert_dequant_matches(&q_bytes, &scales, out_features, in_features, &got)?;
        assert!(err < 1e-6, "iter {iter} dequant max err {err} >= 1e-6");
        println!("CACHE_PROBE_ITER {iter}");
        let _ = std::io::stdout().flush();
    }
    mdev.synchronize()?;
    Ok(())
}
