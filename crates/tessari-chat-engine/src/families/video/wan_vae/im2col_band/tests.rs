//! Unit tests for im2col band planning and budgeted conv parity.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::ops::{conv3d, Conv3dParams};

use super::plan::plan_im2col_band_windows;
use super::{conv2d_im2col_bounded, conv3d_budgeted, VAE_IM2COL_BUDGET_BYTES};

fn max_abs(a: &Tensor, b: &Tensor) -> Result<f32> {
    let av = a.flatten_all()?.to_vec1::<f32>()?;
    let bv = b.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(av.len(), bv.len());
    let mut m = 0.0f32;
    for (x, y) in av.iter().zip(bv.iter()) {
        m = m.max((x - y).abs());
    }
    Ok(m)
}

#[test]
fn wan_vae_im2col_band_windows_cover_and_stay_in_budget() -> Result<()> {
    let budget = 100_000usize;
    let row_bytes = 2_048usize;
    let wins = plan_im2col_band_windows(5, 37, row_bytes, budget)?;
    assert!(!wins.is_empty());
    let mut per_b = vec![0usize; 5];
    for &(b0, bl, y0, yl) in &wins {
        assert!(bl >= 1 && yl >= 1);
        assert!(b0 + bl <= 5 && y0 + yl <= 37);
        let used = bl * yl * row_bytes;
        assert!(used <= budget, "window im2col {used} > budget {budget}");
    }
    for (bi, slot) in per_b.iter_mut().enumerate() {
        let mut rows: Vec<usize> = Vec::new();
        for &(b0, bl, y0, yl) in &wins {
            if b0 <= bi && bi < b0 + bl {
                for r in y0..(y0 + yl) {
                    rows.push(r);
                }
            }
        }
        rows.sort_unstable();
        assert_eq!(
            rows,
            (0..37).collect::<Vec<usize>>(),
            "batch {bi} uncovered rows"
        );
        *slot = rows.len();
    }
    assert_eq!(per_b, vec![37usize; 5]);
    let tiny = plan_im2col_band_windows(1, 4, row_bytes, row_bytes - 1);
    assert!(
        matches!(tiny, Err(Error::OutOfMemory { .. })),
        "oversized single row must refuse with Error::OutOfMemory, got {tiny:?}"
    );
    Ok(())
}

#[test]
fn wan_vae_conv2d_im2col_bounded_matches_native_conv2d_tiles() -> Result<()> {
    let dev = Device::Cpu;
    for stride in [1usize, 2usize] {
        let x = Tensor::randn(0f32, 1f32, (3usize, 8usize, 45usize, 38usize), &dev)?;
        let w = Tensor::randn(0f32, 1f32, (7usize, 8usize, 3usize, 3usize), &dev)?;
        let want = x.conv2d(&w, 0, stride, 1, 1)?;
        let row_b = want.dims()[3] * (8 * 3 * 3) * 4;
        for budget in [VAE_IM2COL_BUDGET_BYTES, row_b * 2, row_b * 5] {
            let got = conv2d_im2col_bounded(&x, &w, stride, budget)?;
            assert_eq!(got.dims(), want.dims(), "stride={stride} budget={budget}");
            let d = max_abs(&got, &want)?;
            assert!(d < 1e-5, "budget={budget} stride={stride} max_abs={d}");
        }
    }
    Ok(())
}

#[test]
fn wan_vae_conv3d_budgeted_matches_ops_conv3d() -> Result<()> {
    let dev = Device::Cpu;
    let x = Tensor::randn(0f32, 1f32, (1usize, 6usize, 5usize, 34usize, 32usize), &dev)?;
    let w = Tensor::randn(0f32, 1f32, (8usize, 6usize, 3usize, 3usize, 3usize), &dev)?;
    let bias = Tensor::from_vec(vec![0.25f32; 8], (8usize,), &dev)?;
    for (st, sh) in [(1usize, 1usize), (2usize, 2usize)] {
        let params = Conv3dParams::new(st, sh, 2, 1, 1);
        let want = conv3d(&x, &w, Some(&bias), &params)?;
        let got_small = conv3d_budgeted(&x, &w, Some(&bias), &params, 8192)?;
        assert_eq!(got_small.dims(), want.dims(), "st={st} sh={sh}");
        let d1 = max_abs(&got_small, &want)?;
        assert!(d1 < 1e-5, "small budget conv3d max_abs={d1}");
        let got_big = conv3d_budgeted(&x, &w, Some(&bias), &params, VAE_IM2COL_BUDGET_BYTES)?;
        let d2 = max_abs(&got_big, &want)?;
        assert!(d2 < 1e-5, "big budget conv3d max_abs={d2}");
        assert_eq!(got_small.dtype(), DType::F32);
    }
    Ok(())
}
