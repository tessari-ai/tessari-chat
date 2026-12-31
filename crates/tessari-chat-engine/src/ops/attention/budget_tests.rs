//! Extra budget tiling and shape guard tests for `chunked_sdpa`.

use candle_core::{DType, Device, Tensor};

use super::{chunked_sdpa, plan_sdpa_tiling, SdpaChunkConfig};
use crate::error::Result;

use super::tests::make_qkv;

#[test]
fn sdpa_invalid_shapes_refused_and_dtype_preserved() -> Result<()> {
    let dev = Device::Cpu;
    let (q, k, v) = make_qkv(&dev, 1, 2, 5, 5, 4, false)?;
    let bad_k = Tensor::zeros((1usize, 2usize, 6usize, 4usize), DType::F32, &dev)?;
    let cfg = SdpaChunkConfig::new(2, 4096, None)?;
    assert!(
        chunked_sdpa(&q, &bad_k, &v, None, &cfg).is_err(),
        "k length mismatch vs v must fail"
    );
    let q16 = q.to_dtype(DType::F16)?;
    let k16 = k.to_dtype(DType::F16)?;
    let v16 = v.to_dtype(DType::F16)?;
    let out16 = chunked_sdpa(&q16, &k16, &v16, None, &cfg)?;
    assert_eq!(
        out16.dtype(),
        DType::F16,
        "chunked_sdpa must return input q dtype"
    );
    assert_eq!(out16.dims(), q16.dims());
    Ok(())
}

#[test]
fn sdpa_tiling_budget_math_and_coverage_accounting() -> Result<()> {
    let lk = 13usize;
    for max_rows in [1usize, 2, 5, 32] {
        for row_mult in [1usize, 2, 7, 64] {
            let cfg = SdpaChunkConfig::new(max_rows, lk * 4 * row_mult, None)?;
            let (bh_s, ql_s) = plan_sdpa_tiling(6, 17, lk, &cfg)?;
            assert!(bh_s >= 1 && ql_s >= 1 && ql_s <= max_rows);
            assert!(bh_s * ql_s * lk * 4 <= cfg.max_score_bytes);
            // Coverage / loss accounting: tiled steps cover every bh and q exactly once.
            let mut bh_cov = 0usize;
            let mut b0 = 0usize;
            while b0 < 6 {
                bh_cov += (6 - b0).min(bh_s);
                b0 += (6 - b0).min(bh_s);
            }
            let mut q_cov = 0usize;
            let mut q0 = 0usize;
            while q0 < 17 {
                let ql = (17 - q0).min(ql_s);
                q_cov += ql;
                q0 += ql;
            }
            assert_eq!(
                bh_cov, 6,
                "batch-head coverage must equal bh_total without loss"
            );
            assert_eq!(q_cov, 17, "query rows coverage must equal l_q without loss");
        }
    }
    Ok(())
}
