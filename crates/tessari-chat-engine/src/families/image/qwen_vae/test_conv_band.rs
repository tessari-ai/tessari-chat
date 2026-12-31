//! Row-band convolution planner and numerical equivalence tests with native candle `conv2d`.

use candle_core::{DType, Device, Tensor};

use super::norm::{conv2d_4d_bias_with_budget, plan_conv_row_bands};
use crate::error::Result;

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(av.len(), bv.len(), "tensor element counts differ");
    let mut m = 0.0f32;
    for (x, y) in av.iter().zip(bv.iter()) {
        m = m.max((x - y).abs());
    }
    Ok(m)
}

fn native_conv_ref(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    stride: usize,
) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let w4 = if weight.rank() == 5 {
        weight.squeeze(2usize)?
    } else {
        weight.clone()
    };
    let w4f = w4.to_dtype(DType::F32)?;
    let mut y = xf.conv2d(&w4f, padding, stride, 1, 1)?;
    if let Some(b) = bias {
        let b4 = b
            .to_dtype(DType::F32)?
            .reshape((1usize, b.elem_count(), 1usize, 1usize))?;
        y = y.broadcast_add(&b4)?;
    }
    Ok(y)
}

#[test]
fn conv_row_band_plan_partitions_exactly_within_budget() -> Result<()> {
    // Literal expected partition (pinned content, not derived self-agreement).
    let lit = plan_conv_row_bands(10, 10, 30)?;
    assert_eq!(lit, vec![(0, 3), (3, 6), (6, 9), (9, 10)]);

    let full = plan_conv_row_bands(1000, 50, 100_000)?;
    assert_eq!(full, vec![(0, 50)]);

    // Single-row minimum clamp when one row alone exceeds budget.
    let single = plan_conv_row_bands(10_000_000, 5, 64 * 1024)?;
    assert_eq!(single, vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);

    // Property sweep: exact cover, no overlaps/gaps, budget respected where rows_per_band >= 1.
    for &(per_row, h, budget) in &[
        (1_000_000usize, 257usize, 3 * 1024 * 1024usize),
        (37usize, 129usize, 500usize),
        (12_345usize, 1024usize, 2 * 1024 * 1024usize),
    ] {
        let bands = plan_conv_row_bands(per_row, h, budget)?;
        assert_eq!(bands.first().map(|b| b.0), Some(0));
        assert_eq!(bands.last().map(|b| b.1), Some(h));
        for i in 0..bands.len() {
            assert!(bands[i].1 > bands[i].0);
            if i + 1 < bands.len() {
                assert_eq!(bands[i].1, bands[i + 1].0, "gap/overlap between bands");
            }
            let bh = bands[i].1 - bands[i].0;
            assert!(
                bh * per_row <= budget || bh == 1,
                "band exceeds budget with height > 1"
            );
        }
    }

    assert!(plan_conv_row_bands(0, 10, 100).is_err());
    assert!(plan_conv_row_bands(10, 0, 100).is_err());
    assert!(plan_conv_row_bands(10, 10, 0).is_err());
    Ok(())
}

#[test]
fn banded_conv2d_4d_matches_native_candle_across_shapes() -> Result<()> {
    let dev = Device::Cpu;
    // (h, w, cin, cout, kh, kw, pad, stride, weight_5d)
    let cases = [
        (
            37usize, 29usize, 6usize, 5usize, 3usize, 3usize, 1usize, 1usize, false,
        ),
        (41, 33, 5, 7, 3, 3, 0, 1, true),
        (31, 27, 4, 4, 1, 1, 0, 1, false),
        (40, 28, 4, 6, 3, 3, 1, 2, false),
    ];
    let tiny_budget = 2048usize;
    for (idx, &(h, w, cin, cout, kh, kw, pad, stride, w5)) in cases.iter().enumerate() {
        let x = Tensor::from_vec(
            (0..(cin * h * w))
                .map(|i| {
                    f32::from(num_traits::ToPrimitive::to_u8(&((i * 17 + 5) % 41)).unwrap_or(0))
                        * 0.07
                        - 1.1
                })
                .collect::<Vec<f32>>(),
            (1usize, cin, h, w),
            &dev,
        )?;
        let w_t = if w5 {
            Tensor::from_vec(
                (0..(cout * cin * kh * kw))
                    .map(|i| {
                        f32::from(num_traits::ToPrimitive::to_u8(&((i * 11 + 3) % 29)).unwrap_or(0))
                            * 0.03
                            - 0.4
                    })
                    .collect::<Vec<f32>>(),
                (cout, cin, 1usize, kh, kw),
                &dev,
            )?
        } else {
            Tensor::from_vec(
                (0..(cout * cin * kh * kw))
                    .map(|i| {
                        f32::from(num_traits::ToPrimitive::to_u8(&((i * 11 + 3) % 29)).unwrap_or(0))
                            * 0.03
                            - 0.4
                    })
                    .collect::<Vec<f32>>(),
                (cout, cin, kh, kw),
                &dev,
            )?
        };
        let b = Tensor::from_vec(
            (0..cout)
                .map(|i| num_traits::ToPrimitive::to_f32(&i).unwrap_or(0.0) * 0.13 - 0.2)
                .collect::<Vec<f32>>(),
            (cout,),
            &dev,
        )?;
        let bias = if idx == 2 { None } else { Some(&b) };

        let ref_y = native_conv_ref(&x, &w_t, bias, pad, stride)?;
        let band_y = conv2d_4d_bias_with_budget(&x, &w_t, bias, pad, stride, tiny_budget)?;
        assert_eq!(ref_y.dims(), band_y.dims(), "dims mismatch case {idx}");
        let d = max_diff(&ref_y, &band_y)?;
        assert!(
            d < 1e-4,
            "case {idx} banded vs native max diff {d} too large"
        );

        // Control: verify this case genuinely exercised multiple bands (not unbanded shortcut).
        let w_out = (w + 2 * pad - kw) / stride + 1;
        let per_row = cin * kh * kw * w_out * 4;
        let h_out = (h + 2 * pad - kh) / stride + 1;
        let planned = plan_conv_row_bands(per_row, h_out, tiny_budget)?;
        assert!(
            planned.len() >= 2,
            "control case {idx} must genuinely exercise multi-band path"
        );
    }
    Ok(())
}
