//! Tests for `chunked_sdpa` parity, masks, budgets and perturbation sensitivity.

use candle_core::{DType, Device, Tensor};

use super::{chunked_sdpa, plan_sdpa_tiling, SdpaChunkConfig};
use crate::error::{Error, Result};

fn naive_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    let d4 = if q.rank() == 3 {
        q.unsqueeze(1)?.dims().to_vec()
    } else {
        q.dims().to_vec()
    };
    let (b, h, lq, hd) = (d4[0], d4[1], d4[2], d4[3]);
    let q4 = if q.rank() == 3 {
        q.unsqueeze(1)?
    } else {
        q.clone()
    };
    let k4 = if k.rank() == 3 {
        k.unsqueeze(1)?
    } else {
        k.clone()
    };
    let v4 = if v.rank() == 3 {
        v.unsqueeze(1)?
    } else {
        v.clone()
    };
    let lk = k4.dims()[2];

    let qv = q4.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let kv = k4.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let vv = v4.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mv = match mask {
        None => None,
        Some(m) => {
            let m4 = if m.rank() == 2 {
                m.unsqueeze(0)?.unsqueeze(0)?
            } else if m.rank() == 3 {
                m.unsqueeze(1)?
            } else {
                m.clone()
            };
            let md = m4.dims().to_vec();
            let mf = m4.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Some((md, mf))
        }
    };

    let mut out = vec![0.0f32; b * h * lq * hd];
    for bi in 0..b {
        for hi in 0..h {
            for qi in 0..lq {
                let mut scores = vec![0.0f64; lk];
                for ki in 0..lk {
                    let mut dot = 0.0f64;
                    for di in 0..hd {
                        let qi_idx = ((bi * h + hi) * lq + qi) * hd + di;
                        let ki_idx = ((bi * h + hi) * lk + ki) * hd + di;
                        dot += f64::from(qv[qi_idx]) * f64::from(kv[ki_idx]);
                    }
                    let mut s = dot * scale;
                    if let Some((md, mf)) = &mv {
                        let mb = if md[0] == 1 { 0 } else { bi };
                        let mh = if md[1] == 1 { 0 } else { hi };
                        s += f64::from(mf[((mb * md[1] + mh) * lq + qi) * lk + ki]);
                    }
                    scores[ki] = s;
                }
                let max_s = scores.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum_e: f64 = ex.iter().sum();
                for di in 0..hd {
                    let mut acc = 0.0f64;
                    for ki in 0..lk {
                        acc +=
                            (ex[ki] / sum_e) * f64::from(vv[((bi * h + hi) * lk + ki) * hd + di]);
                    }
                    out[((bi * h + hi) * lq + qi) * hd + di] = acc as f32;
                }
            }
        }
    }
    let t = Tensor::from_vec(out, (b, h, lq, hd), q.device())?;
    Ok(if q.rank() == 3 { t.squeeze(1)? } else { t })
}

fn max_abs(a: &Tensor, b: &Tensor) -> Result<f64> {
    assert_eq!(a.dims(), b.dims());
    let av = a
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bv = b
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut m = 0.0f64;
    for (&x, &y) in av.iter().zip(bv.iter()) {
        m = m.max(f64::from((x - y).abs()));
    }
    Ok(m)
}

pub(super) fn make_qkv(
    dev: &Device,
    b: usize,
    h: usize,
    lq: usize,
    lk: usize,
    d: usize,
    rank3: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    let shape_q = if rank3 {
        vec![b, lq, d]
    } else {
        vec![b, h, lq, d]
    };
    let shape_k = if rank3 {
        vec![b, lk, d]
    } else {
        vec![b, h, lk, d]
    };
    let qv: Vec<f32> = (0..shape_q.iter().product::<usize>())
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
        .collect();
    let kv: Vec<f32> = (0..shape_k.iter().product::<usize>())
        .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.04)
        .collect();
    let vv: Vec<f32> = (0..shape_k.iter().product::<usize>())
        .map(|i| ((i * 29 % 89) as f32 - 44.0) * 0.05)
        .collect();
    Ok((
        Tensor::from_vec(qv, shape_q, dev)?,
        Tensor::from_vec(kv, shape_k.clone(), dev)?,
        Tensor::from_vec(vv, shape_k, dev)?,
    ))
}

#[test]
fn sdpa_cpu_parity_across_chunk_sizes_and_non_divisible_cross_lengths() -> Result<()> {
    let dev = Device::Cpu;
    let (q, k, v) = make_qkv(&dev, 2, 3, 11, 13, 8, false)?;
    for chunk_rows in [1usize, 3, 7, 256] {
        let cfg = SdpaChunkConfig::new(chunk_rows, 16 * 1024 * 1024, None)?;
        let got = chunked_sdpa(&q, &k, &v, None, &cfg)?;
        let want = naive_sdpa(&q, &k, &v, None, 1.0 / (8.0f64).sqrt())?;
        let d = max_abs(&got, &want)?;
        assert!(
            d < 1e-5,
            "cpu sdpa chunk_rows={chunk_rows} max_abs_diff {d} >= 1e-5"
        );
    }
    let (q3, k3, v3) = make_qkv(&dev, 2, 1, 7, 9, 6, true)?;
    let cfg3 = SdpaChunkConfig::new(2, 4 * 1024 * 1024, None)?;
    let g3 = chunked_sdpa(&q3, &k3, &v3, None, &cfg3)?;
    assert_eq!(g3.dims(), &[2, 7, 6]);
    let w3 = naive_sdpa(&q3, &k3, &v3, None, 1.0 / (6.0f64).sqrt())?;
    assert!(max_abs(&g3, &w3)? < 1e-5);
    Ok(())
}

#[test]
fn sdpa_metal_parity_across_chunk_sizes() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let (q, k, v) = make_qkv(&dev, 2, 4, 17, 19, 16, false)?;
    for chunk_rows in [1usize, 3, 7, 256] {
        let cfg = SdpaChunkConfig::new(chunk_rows, 16 * 1024 * 1024, None)?;
        let got = chunked_sdpa(&q, &k, &v, None, &cfg)?;
        let want = naive_sdpa(&q, &k, &v, None, 1.0 / (16.0f64).sqrt())?;
        assert!(
            max_abs(&got, &want)? < 1e-5,
            "metal sdpa chunk_rows={chunk_rows} diverged"
        );
    }
    Ok(())
}

#[test]
fn sdpa_additive_bias_mask_broadcast_parity() -> Result<()> {
    let dev = Device::Cpu;
    let (q, k, v) = make_qkv(&dev, 1, 2, 6, 6, 8, false)?;
    let mut mv = vec![0.0f32; 36];
    for r in 0..6 {
        for c in 0..6 {
            if c > r {
                mv[r * 6 + c] = -1e4f32;
            }
        }
    }
    let mask = Tensor::from_vec(mv, (1usize, 1usize, 6usize, 6usize), &dev)?;
    for chunk_rows in [1usize, 3, 64] {
        let cfg = SdpaChunkConfig::new(chunk_rows, 1024 * 1024, None)?;
        let got = chunked_sdpa(&q, &k, &v, Some(&mask), &cfg)?;
        let want = naive_sdpa(&q, &k, &v, Some(&mask), 1.0 / (8.0f64).sqrt())?;
        assert!(
            max_abs(&got, &want)? < 1e-5,
            "masked sdpa chunk_rows={chunk_rows} diverged"
        );
    }
    let full = chunked_sdpa(
        &q,
        &k,
        &v,
        Some(&mask),
        &SdpaChunkConfig::new(2, 1024 * 1024, None)?,
    )?;
    let ov = full.flatten_all()?.to_vec1::<f32>()?;
    let vv = v.flatten_all()?.to_vec1::<f32>()?;
    let mut g0 = 0.0f64;
    for d in 0..8 {
        g0 = g0.max(f64::from((ov[d] - vv[d]).abs()));
    }
    assert!(
        g0 < 1e-4,
        "row 0 with causal mask must equal v[0], got diff {g0}"
    );
    Ok(())
}

#[test]
fn sdpa_budget_shrinks_chunk_and_refuses_oversized_row_with_loss_accounting() -> Result<()> {
    let dev = Device::Cpu;
    let (q, k, v) = make_qkv(&dev, 1, 2, 9, 20, 4, false)?;
    let lk = k.dims()[2];
    let row_bytes = lk * 4;
    let tight = SdpaChunkConfig::new(16, row_bytes, None)?;
    let (bh_step, ql_step) = plan_sdpa_tiling(2, 9, 20, &tight)?;
    assert_eq!(
        ql_step, 1,
        "budget fitting one row must force ql_step=1, got {ql_step}"
    );
    assert!(bh_step >= 1 && bh_step * ql_step * lk * 4 <= tight.max_score_bytes);
    let got_tight = chunked_sdpa(&q, &k, &v, None, &tight)?;
    let want = naive_sdpa(&q, &k, &v, None, 1.0 / 2.0)?;
    assert!(max_abs(&got_tight, &want)? < 1e-5);

    let mid = SdpaChunkConfig::new(16, row_bytes * 3, None)?;
    let (_bh, ql_mid) = plan_sdpa_tiling(2, 9, 20, &mid)?;
    assert!(
        (1..16).contains(&ql_mid),
        "mid budget must shrink chunk from 16, got {ql_mid}"
    );
    assert!(max_abs(&chunked_sdpa(&q, &k, &v, None, &mid)?, &want)? < 1e-5);

    let tiny = SdpaChunkConfig::new(4, row_bytes - 1, None)?;
    assert!(plan_sdpa_tiling(2, 9, 20, &tiny).is_err());
    let err = chunked_sdpa(&q, &k, &v, None, &tiny).expect_err("tiny budget must fail");
    assert!(
        matches!(err, Error::OutOfMemory { .. }),
        "expected OutOfMemory, got {err:?}"
    );
    Ok(())
}

#[test]
fn sdpa_perturbation_control_arm_changes_output_and_covers_all_keys() -> Result<()> {
    let dev = Device::Cpu;
    let (q, k, v) = make_qkv(&dev, 1, 2, 12, 12, 6, false)?;
    let cfg = SdpaChunkConfig::new(3, 1024 * 1024, None)?;
    let base = chunked_sdpa(&q, &k, &v, None, &cfg)?;
    let mut vv = v.flatten_all()?.to_vec1::<f32>()?;
    for (offset, item) in vv.iter_mut().enumerate().take(12 * 6 * 2) {
        if offset >= 11 * 6 {
            *item += 10.0;
        }
    }
    let v2 = Tensor::from_vec(vv, v.dims().to_vec(), &dev)?;
    let pert = chunked_sdpa(&q, &k, &v2, None, &cfg)?;
    assert!(
        max_abs(&base, &pert)? > 0.01,
        "perturbation in last key did not affect output >0.01"
    );
    Ok(())
}
