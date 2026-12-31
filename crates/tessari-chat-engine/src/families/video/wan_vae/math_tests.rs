//! Pure literal math tests: causal conv parity with naive loops, norm, interleave, windows, attention.

use std::collections::HashMap;

use candle_core::{Device, Tensor};

use super::blocks::{conv3d_causal_raw, rms_norm, slice_attention, CACHE_T};
use super::plan::CausalConvSpec;
use super::resample::interleave_time_halves;
use super::weights::WanVaeWeights;
use super::{decode_chunk_slices, encode_chunk_slices, MAX_CHUNK_LATENT_FRAMES};
use crate::error::Result;

fn naive_conv3d(
    xv: &[f32],
    wv: &[f32],
    bv: &[f32],
    dims: (usize, usize, usize, usize, usize),
    conv: (usize, usize, usize, usize),
) -> (Vec<usize>, Vec<f32>) {
    let (ic, oc, t, h, w) = dims;
    let (kt, st, left_pad_t, pad_hw) = conv;
    let tp = t + left_pad_t;
    let to = (tp - kt) / st + 1;
    let ho = h + 2 * pad_hw - kt + 1;
    let wo = w + 2 * pad_hw - kt + 1;
    let mut out = vec![0.0f32; oc * to * ho * wo];
    for o in 0..oc {
        for ti in 0..to {
            for y in 0..ho {
                for x in 0..wo {
                    let mut acc = bv[o];
                    for i in 0..ic {
                        for a in 0..kt {
                            let t_idx = ti * st + a;
                            if t_idx < left_pad_t {
                                continue;
                            }
                            let t_src = t_idx - left_pad_t;
                            for b in 0..kt {
                                let y_s = y + b;
                                if y_s < pad_hw || y_s >= h + pad_hw {
                                    continue;
                                }
                                for c in 0..kt {
                                    let x_s = x + c;
                                    if x_s < pad_hw || x_s >= w + pad_hw {
                                        continue;
                                    }
                                    let xi =
                                        ((i * t + t_src) * h + (y_s - pad_hw)) * w + (x_s - pad_hw);
                                    let wi = (((o * ic + i) * kt + a) * kt + b) * kt + c;
                                    acc += xv[xi] * wv[wi];
                                }
                            }
                        }
                    }
                    out[((o * to + ti) * ho + y) * wo + x] = acc;
                }
            }
        }
    }
    (vec![1, oc, to, ho, wo], out)
}

fn vec_diff(a: &Tensor, want: &[f32], shape: &[usize]) -> Result<f64> {
    assert_eq!(a.dims(), shape, "tensor shape mismatch");
    let got = a.flatten_all()?.to_vec1::<f32>()?;
    let mut m = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        m = m.max(f64::from((g - w).abs()));
    }
    Ok(m)
}

#[test]
fn wan_vae_time_conv_interleave_halves_literal_order() -> Result<()> {
    let dev = Device::Cpu;
    let vals: Vec<f32> = vec![
        1.0, 2.0, 3.0, 11.0, 12.0, 13.0, 101.0, 102.0, 103.0, 111.0, 112.0, 113.0,
    ];
    let tc = Tensor::from_vec(vals, (1usize, 4usize, 3usize, 1usize, 1usize), &dev)?;
    let out = interleave_time_halves(&tc)?;
    assert_eq!(out.dims(), &[1, 2, 6, 1, 1]);
    let want = [
        1.0, 101.0, 2.0, 102.0, 3.0, 103.0, 11.0, 111.0, 12.0, 112.0, 13.0, 113.0,
    ];
    assert!(vec_diff(&out, &want, &[1, 2, 6, 1, 1])? < 1e-6);
    Ok(())
}

#[test]
fn wan_vae_causal_conv3d_left_pad_and_stride_parity_with_naive() -> Result<()> {
    let dev = Device::Cpu;
    let (ic, oc, t, h, w) = (3usize, 4usize, 7usize, 6usize, 5usize);
    let xv: Vec<f32> = (0..ic * t * h * w)
        .map(|i| (i % 23) as f32 * 0.05 - 0.5)
        .collect();
    let wv: Vec<f32> = (0..oc * ic * 27)
        .map(|i| (i % 19) as f32 * 0.02 - 0.18)
        .collect();
    let bv: Vec<f32> = vec![0.1, -0.2, 0.3, -0.05];
    let x = Tensor::from_vec(xv.clone(), (1usize, ic, t, h, w), &dev)?;
    let w_t = Tensor::from_vec(wv.clone(), (oc, ic, 3usize, 3usize, 3usize), &dev)?;
    let b_t = Tensor::from_vec(bv.clone(), oc, &dev)?;
    let mut map = HashMap::new();
    map.insert("c0.weight".to_string(), w_t.clone());
    map.insert("c0.bias".to_string(), b_t.clone());
    let wt = WanVaeWeights::new(map);

    let spec = CausalConvSpec {
        prefix: "c0".to_string(),
        in_c: ic,
        out_c: oc,
        kt: 3,
        stride_t: 1,
        stride_hw: 1,
        pad_hw: 1,
        causal_left_pad: 2,
    };
    let got = conv3d_causal_raw(&x, None, &wt, &spec)?;
    let (shape, want) = naive_conv3d(&xv, &wv, &bv, (ic, oc, t, h, w), (3, 1, 2, 1));
    assert!(
        vec_diff(&got, &want, &shape)? < 1e-4,
        "naive causal conv3d parity <1e-4 failed"
    );

    let p = crate::ops::Conv3dParams::new(1, 1, 2, 0, 1);
    let direct = crate::ops::conv3d(&x, &w_t, Some(&b_t), &p)?;
    assert!(vec_diff(&direct, &want, &shape)? < 1e-4);

    // Strided time_conv fed by explicit prev frame concat (causal_left_pad = 0 on spec).
    let prev = x.narrow(2, t - CACHE_T, 1)?;
    let x_tail = x.narrow(2, t - 2, 2)?;
    let spec2 = CausalConvSpec {
        prefix: "c0".to_string(),
        in_c: ic,
        out_c: oc,
        kt: 3,
        stride_t: 2,
        stride_hw: 1,
        pad_hw: 0,
        causal_left_pad: 0,
    };
    let pflat = prev.flatten_all()?.to_vec1::<f32>()?;
    let x2flat = x_tail.flatten_all()?.to_vec1::<f32>()?;
    let mut planar = vec![0.0f32; ic * 3 * h * w];
    for c in 0..ic {
        for tt in 0..3 {
            for s in 0..h * w {
                let val = if tt == 0 {
                    pflat[c * h * w + s]
                } else {
                    x2flat[c * 2 * h * w + (tt - 1) * h * w + s]
                };
                planar[(c * 3 + tt) * h * w + s] = val;
            }
        }
    }
    let cat_in = Tensor::cat(&[&prev, &x_tail], 2)?;
    let got2 = conv3d_causal_raw(&cat_in, None, &wt, &spec2)?;
    let (sh2, want2) = naive_conv3d(&planar, &wv, &bv, (ic, oc, 3, h, w), (3, 2, 0, 0));
    assert!(vec_diff(&got2, &want2, &sh2)? < 1e-4);
    Ok(())
}

#[test]
fn wan_vae_rms_norm_channel_l2_not_mean_centered_literal() -> Result<()> {
    let dev = Device::Cpu;
    let x = Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0],
        (1usize, 4usize, 1usize, 1usize, 1usize),
        &dev,
    )?;
    let g = Tensor::from_vec(
        vec![1.0f32, 2.0, 0.5, -1.0],
        (4usize, 1usize, 1usize, 1usize),
        &dev,
    )?;
    let y = rms_norm(&x, &g)?.flatten_all()?.to_vec1::<f32>()?;
    let l2 = 30.0f32.sqrt();
    let want = [
        1.0 / l2 * 2.0,
        2.0 / l2 * 2.0 * 2.0,
        3.0 / l2 * 2.0 * 0.5,
        -(4.0 / l2 * 2.0),
    ];
    for i in 0..4 {
        assert!(
            (y[i] - want[i]).abs() < 1e-5,
            "rms_norm[{i}] got {} want {}",
            y[i],
            want[i]
        );
    }
    let x4 = Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0],
        (1usize, 4usize, 1usize, 1usize),
        &dev,
    )?;
    let g3 = Tensor::from_vec(vec![1.0f32, 2.0, 0.5, -1.0], (4usize, 1usize, 1usize), &dev)?;
    let y4 = rms_norm(&x4, &g3)?.flatten_all()?.to_vec1::<f32>()?;
    for i in 0..4 {
        assert!((y4[i] - want[i]).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn wan_vae_chunk_window_schedule_and_budget_literals() -> Result<()> {
    assert_eq!(encode_chunk_slices(1)?, vec![(0, 1)]);
    assert_eq!(encode_chunk_slices(5)?, vec![(0, 1), (1, 3), (3, 5)]);
    assert_eq!(
        encode_chunk_slices(9)?,
        vec![(0, 1), (1, 3), (3, 5), (5, 7), (7, 9)]
    );
    assert!(encode_chunk_slices(34).is_err());
    assert!(encode_chunk_slices(0).is_err());

    assert_eq!(decode_chunk_slices(1)?, vec![(0, 1)]);
    assert_eq!(decode_chunk_slices(2)?, vec![(0, 1), (1, 2)]);
    assert_eq!(decode_chunk_slices(3)?, vec![(0, 1), (1, 3)]);
    assert_eq!(
        decode_chunk_slices(9)?,
        vec![(0, 1), (1, 3), (3, 5), (5, 7), (7, 9)]
    );
    assert!(decode_chunk_slices(0).is_err());
    for t in 1..=21 {
        for (s, e) in decode_chunk_slices(t)? {
            assert!(e > s && e - s <= MAX_CHUNK_LATENT_FRAMES);
        }
    }
    Ok(())
}

#[test]
fn wan_vae_slice_attention_matches_naive_softmax_literal() -> Result<()> {
    let dev = Device::Cpu;
    let qv = vec![1.0f32, 0.0, 2.0, 0.0, 1.0, -1.0];
    let kv = vec![0.5f32, -0.5, 1.5, 1.0, 0.5, 0.0];
    let vv = vec![2.0f32, 4.0, 6.0, -1.0, 3.0, 8.0];
    let q = Tensor::from_vec(qv.clone(), (1usize, 2usize, 1usize, 3usize), &dev)?;
    let k = Tensor::from_vec(kv.clone(), (1usize, 2usize, 1usize, 3usize), &dev)?;
    let v = Tensor::from_vec(vv.clone(), (1usize, 2usize, 1usize, 3usize), &dev)?;
    let got = slice_attention(&q, &k, &v)?;

    let scale = 1.0f32 / 2.0f32.sqrt();
    let mut want = vec![0.0f32; 6];
    for i in 0..3 {
        let mut sc = [0.0f32; 3];
        for j in 0..3 {
            sc[j] = (qv[i] * kv[j] + qv[3 + i] * kv[3 + j]) * scale;
        }
        let m = sc.iter().cloned().fold(f32::MIN, f32::max);
        let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
        let sum: f32 = ex.iter().sum();
        for c in 0..2 {
            let mut acc = 0.0f32;
            for j in 0..3 {
                acc += (ex[j] / sum) * vv[c * 3 + j];
            }
            want[c * 3 + i] = acc;
        }
    }
    assert!(vec_diff(&got, &want, &[1, 2, 1, 3])? < 1e-5);
    Ok(())
}
