//! Unit tests for 12 Hz codec primitives, quantizer decode and tiny offline decoder graph.

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};

use super::convs::{
    causal_conv1d, causal_conv_transpose1d, depthwise_causal_conv1d, layer_norm_last_dim,
    sliding_window_mask, snake_beta,
};
use super::fixtures::{quant_tables, tiny_st_cfg, tiny_weights, u32i, vec1, Res};
use super::Qwen3CodecDecoder;

fn qt_or<T>(r: candle_core::Result<T>) -> Result<T> {
    r.map_err(Error::from)
}

fn is_val<T: std::fmt::Debug>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

#[test]
fn decode_causal_conv1d_and_depthwise_exact_naive() -> Res<()> {
    let dev = Device::Cpu;
    let x = qt_or(Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0],
        (1, 1, 4),
        &dev,
    ))?;
    let w = qt_or(Tensor::from_vec(vec![1.0f32, 2.0, 1.0], (1, 1, 3), &dev))?;
    let b = qt_or(Tensor::from_vec(vec![0.5f32], (1,), &dev))?;
    let y = causal_conv1d(&x, &w, Some(&b), 1)?;
    assert_eq!(y.dims(), &[1, 1, 4]);
    let got = y.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        (got[0] - 1.5).abs() < 1e-5,
        "out[0] literal 1.5, got {got:?}"
    );
    assert!(
        (got[1] - 4.5).abs() < 1e-5,
        "out[1] literal 4.5, got {got:?}"
    );

    let xd = qt_or(Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0],
        (1, 2, 3),
        &dev,
    ))?;
    let wd = qt_or(Tensor::from_vec(
        vec![1.0f32, 1.0, 1.0, 1.0],
        (2, 1, 2),
        &dev,
    ))?;
    let bd = qt_or(Tensor::from_vec(vec![0.0f32, 100.0], (2,), &dev))?;
    let yd = depthwise_causal_conv1d(&xd, &wd, Some(&bd), 1)?;
    assert_eq!(
        yd.flatten_all()?.to_vec1::<f32>()?,
        vec![1.0, 3.0, 5.0, 110.0, 130.0, 150.0]
    );

    if let Ok(mdev) = Device::new_metal(0) {
        let ym = causal_conv1d(
            &x.to_device(&mdev)?,
            &w.to_device(&mdev)?,
            Some(&b.to_device(&mdev)?),
            1,
        )?
        .to_device(&dev)?;
        let gm = ym.flatten_all()?.to_vec1::<f32>()?;
        for (a, c) in got.iter().zip(gm.iter()) {
            assert!((a - c).abs() < 1e-5);
        }
        let ydm = depthwise_causal_conv1d(
            &xd.to_device(&mdev)?,
            &wd.to_device(&mdev)?,
            Some(&bd.to_device(&mdev)?),
            1,
        )?
        .to_device(&dev)?;
        let gdm = ydm.flatten_all()?.to_vec1::<f32>()?;
        for (a, c) in [1.0f32, 3.0, 5.0, 110.0, 130.0, 150.0]
            .iter()
            .zip(gdm.iter())
        {
            assert!((a - c).abs() < 1e-5, "depthwise Metal==CPU <1e-5");
        }
    }
    Ok(())
}

#[test]
fn decode_conv_transpose_layout_and_right_trim_literals() -> Res<()> {
    let dev = Device::Cpu;
    let x1 = qt_or(Tensor::from_vec(vec![3.0f32, 5.0], (1, 1, 2), &dev))?;
    let w1 = qt_or(Tensor::from_vec(vec![1.0f32, 2.0], (1, 1, 2), &dev))?;
    let y1 = causal_conv_transpose1d(&x1, &w1, None, 2)?;
    assert_eq!(y1.dims(), &[1, 1, 4]);
    assert_eq!(
        y1.flatten_all()?.to_vec1::<f32>()?,
        vec![3.0, 6.0, 5.0, 10.0]
    );

    let x2 = qt_or(Tensor::from_vec(vec![1.0f32, 2.0], (1, 1, 2), &dev))?;
    let w2 = qt_or(Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0],
        (1, 1, 4),
        &dev,
    ))?;
    let y2 = causal_conv_transpose1d(&x2, &w2, None, 2)?;
    assert_eq!(
        y2.dims(),
        &[1, 1, 4],
        "right trim k-stride=2 gives T_in*stride=4"
    );
    assert_eq!(
        y2.flatten_all()?.to_vec1::<f32>()?,
        vec![1.0, 2.0, 5.0, 8.0]
    );

    let (in_c, out_c, k, stride) = (2usize, 3usize, 3usize, 2usize);
    let mut wv = Vec::new();
    for i in 0..in_c * out_c * k {
        wv.push(((i % 7) as f32) * 0.5 - 1.0);
    }
    let wm = qt_or(Tensor::from_vec(wv.clone(), (in_c, out_c, k), &dev))?;
    let xvals = [1.0f32, 2.0, -1.0, 0.5, 3.0, 1.0];
    let xm = qt_or(Tensor::from_vec(xvals.to_vec(), (1, in_c, 3), &dev))?;
    let ym = causal_conv_transpose1d(&xm, &wm, None, stride)?;
    assert_eq!(ym.dims(), &[1, out_c, 6]);
    let got = ym.to_vec3::<f32>()?;
    for (oc, row) in got[0].iter().enumerate() {
        for (t_out, cell) in row.iter().enumerate() {
            let mut acc = 0.0f32;
            for ic in 0..in_c {
                for ti in 0..3usize {
                    if ti * stride <= t_out && t_out < ti * stride + k {
                        let ki = t_out - ti * stride;
                        acc += xvals[ic * 3 + ti] * wv[(ic * out_c + oc) * k + ki];
                    }
                }
            }
            assert!(
                (*cell - acc).abs() < 1e-6,
                "naive transposed mismatch oc={oc} t={t_out}"
            );
        }
    }
    Ok(())
}

#[test]
fn decode_layer_norm_and_snake_beta_hand_values() -> Res<()> {
    let dev = Device::Cpu;
    let x = qt_or(Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0],
        (1, 1, 4),
        &dev,
    ))?;
    let w = qt_or(Tensor::from_vec(vec![2.0f32; 4], (4,), &dev))?;
    let b = qt_or(Tensor::from_vec(vec![0.5f32; 4], (4,), &dev))?;
    let y = layer_norm_last_dim(&x, &w, &b, 1e-6)?;
    let got = y.flatten_all()?.to_vec1::<f32>()?;
    for (i, xv) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        let exp = (xv - 2.5) / (1.25f32 + 1e-6).sqrt() * 2.0 + 0.5;
        assert!(
            (got[i] - exp).abs() < 1e-5,
            "LN mismatch at {i}: {} vs {exp}",
            got[i]
        );
    }

    let xs = qt_or(Tensor::from_vec(
        vec![-1.0f32, -0.5, 0.5, 1.0],
        (1, 1, 4),
        &dev,
    ))?;
    let ys = snake_beta(&xs, &vec1(1, 0.0, &dev)?, &vec1(1, 0.0, &dev)?)?;
    let sv = ys.flatten_all()?.to_vec1::<f32>()?;
    let ref0 = crate::families::audio::ace_step::math::snake_beta_value(0.5, 0.0, 0.0)?;
    assert!((sv[2] - ref0).abs() < 1e-6);
    assert!(
        (sv[2] - 0.5).abs() > 1e-3,
        "snake must differ from identity"
    );
    Ok(())
}

#[test]
fn decode_sliding_window_mask_and_codebook_norm() -> Res<()> {
    let dev = Device::Cpu;
    let m = sliding_window_mask(4, 3, &dev)?;
    let mv = m.to_vec2::<f32>()?;
    assert_eq!(
        mv[0],
        vec![0.0, -1.0e9, -1.0e9, -1.0e9],
        "q=0 only k=0 allowed"
    );
    assert_eq!(mv[1], vec![0.0, 0.0, -1.0e9, -1.0e9], "q=1 allows k=0,1");
    assert_eq!(
        mv[3],
        vec![-1.0e9, 0.0, 0.0, 0.0],
        "q=window=3 allows window keys k=1..3"
    );

    let es = qt_or(Tensor::from_vec(vec![4.0f32, 6.0, 2.0, 4.0], (2, 2), &dev))?;
    let cu = qt_or(Tensor::from_vec(vec![0.0f32, 2.0], (2, 1), &dev))?;
    let norm = super::layers::normalize_codebook(&es, &cu)?;
    let nv = norm.to_vec2::<f32>()?;
    assert!(nv.iter().flatten().all(|v| v.is_finite()));
    assert_eq!(nv[1], vec![1.0, 2.0]);
    assert!(nv[0][0] > 1000.0, "zero cluster usage divided by eps 1e-5");
    Ok(())
}

#[test]
fn decode_quantizer_sums_semantic_and_acoustic_exact() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = tiny_st_cfg();
    let qt = quant_tables(&dev)?;
    let codes = [2u32, 3, 4, 5, 6, 1, 2, 0];
    let t = qt.decode(&codes, 2, &cfg)?;
    assert_eq!(t.dims(), &[2, 4]);
    let got = t.to_vec2::<f32>()?;

    let sem0 = [3.0f32, 6.0];
    let ac0 = [4.0 + 10.0 + 18.0, -1.0 - 2.0 - 3.0];
    let wf = [[1.0f32, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]];
    let wr = [[0.0f32, 1.0], [1.0, 0.0], [2.0, -1.0], [1.0, -2.0]];
    for r in 0..4 {
        let exp = wf[r][0] * sem0[0] + wf[r][1] * sem0[1] + wr[r][0] * ac0[0] + wr[r][1] * ac0[1];
        assert!(
            (got[0][r] - exp).abs() < 1e-5,
            "t0 r{r} got {} exp {exp}",
            got[0][r]
        );
    }
    Ok(())
}

#[test]
fn decode_refuses_out_of_range_codes_window_and_pre_cancel() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = tiny_st_cfg();
    let qt = quant_tables(&dev)?;
    assert!(
        is_val(qt.decode(&[8, 0, 0, 0], 1, &cfg)),
        "code >= codebook_size 8 refused"
    );
    assert!(
        is_val(qt.decode(&[1, 2], 1, &cfg)),
        "wrong flat codes length refused"
    );
    assert!(is_val(sliding_window_mask(4, 0, &dev)));

    let dec = Qwen3CodecDecoder::new(cfg, tiny_weights(&dev)?);
    let good_codes = vec![1u32; 2 * 4];
    let r = dec.decode_codes(&good_codes, 2, &|| Err(Error::Cancelled));
    assert!(
        matches!(r, Err(Error::Cancelled)),
        "pre-cancelled Error::Cancelled, got {r:?}"
    );
    Ok(())
}

#[test]
fn decode_full_tiny_12hz_decoder_cpu_and_metal_shapes_clamp_determinism() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = tiny_st_cfg();
    let dec = Qwen3CodecDecoder::new(cfg.clone(), tiny_weights(&dev)?);
    let codes: Vec<u32> = (0..5 * 4).map(|i| u32i(i % 8)).collect();
    let y1 = dec.decode_codes(&codes, 5, &|| Ok(()))?;
    let y2 = dec.decode_codes(&codes, 5, &|| Ok(()))?;
    assert_eq!(
        y1.len(),
        5 * 8,
        "T * prod(rates) * prod(ratios) = 40 samples"
    );
    assert_eq!(y1, y2, "deterministic across two runs on CPU");
    assert!(y1.iter().all(|s| s.is_finite() && *s >= -1.0 && *s <= 1.0));

    let y_one = dec.decode_codes(&codes[..4], 1, &|| Ok(()))?;
    assert_eq!(y_one.len(), 8);

    if let Ok(mdev) = Device::new_metal(0) {
        let mdec = Qwen3CodecDecoder::new(cfg, tiny_weights(&mdev)?);
        let ym = mdec.decode_codes(&codes, 5, &|| Ok(()))?;
        assert_eq!(ym.len(), 40);
        assert!(ym.iter().all(|s| s.is_finite() && *s >= -1.0 && *s <= 1.0));
        let max_diff = y1
            .iter()
            .zip(ym.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "Metal vs CPU tiny decoder max_abs {max_diff} < 1e-3"
        );
    }
    Ok(())
}
