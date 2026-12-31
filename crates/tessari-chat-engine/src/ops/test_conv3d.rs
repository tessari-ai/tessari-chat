//! conv3d differential tests vs naive 3D loops and Metal cross-device check.

use candle_core::{DType, Device, Tensor};

use super::{conv3d, Conv3dParams};
use crate::error::Error;

/// Independent naive Rust 3D conv reference on plain Vec<f32> loops.
struct NaiveSpec {
    b: usize,
    c_in: usize,
    t_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    kt: usize,
    kh: usize,
    kw: usize,
}

fn naive_conv3d(
    spec: &NaiveSpec,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    p: &Conv3dParams,
) -> (Vec<usize>, Vec<f32>) {
    let (b, c_in, t_in, h_in, w_in) = (spec.b, spec.c_in, spec.t_in, spec.h_in, spec.w_in);
    let (c_out, kt, kh, kw) = (spec.c_out, spec.kt, spec.kh, spec.kw);
    let tp = t_in + p.pad_t_left + p.pad_t_right;
    let hp = h_in + 2 * p.pad_hw;
    let wp = w_in + 2 * p.pad_hw;
    let t_out = (tp - kt) / p.stride_t + 1;
    let h_out = (hp - kh) / p.stride_hw + 1;
    let w_out = (wp - kw) / p.stride_hw + 1;
    let mut out = vec![0.0f32; b * c_out * t_out * h_out * w_out];

    for bi in 0..b {
        for co in 0..c_out {
            for to in 0..t_out {
                for ho in 0..h_out {
                    for wo in 0..w_out {
                        let mut sum = bias.map(|bb| bb[co]).unwrap_or(0.0);
                        for ci in 0..c_in {
                            for ki in 0..kt {
                                for kj in 0..kh {
                                    for kk in 0..kw {
                                        let it = to * p.stride_t + ki;
                                        let ih = ho * p.stride_hw + kj;
                                        let iw = wo * p.stride_hw + kk;
                                        if it >= p.pad_t_left
                                            && it < p.pad_t_left + t_in
                                            && ih >= p.pad_hw
                                            && ih < p.pad_hw + h_in
                                            && iw >= p.pad_hw
                                            && iw < p.pad_hw + w_in
                                        {
                                            let xi = bi * (c_in * t_in * h_in * w_in)
                                                + ci * (t_in * h_in * w_in)
                                                + (it - p.pad_t_left) * (h_in * w_in)
                                                + (ih - p.pad_hw) * w_in
                                                + (iw - p.pad_hw);
                                            let wi = co * (c_in * kt * kh * kw)
                                                + ci * (kt * kh * kw)
                                                + ki * (kh * kw)
                                                + kj * kw
                                                + kk;
                                            sum += x[xi] * w[wi];
                                        }
                                    }
                                }
                            }
                        }
                        let oi = (((bi * c_out + co) * t_out + to) * h_out + ho) * w_out + wo;
                        out[oi] = sum;
                    }
                }
            }
        }
    }
    (vec![b, c_out, t_out, h_out, w_out], out)
}

#[test]
fn conv3d_matches_naive_reference_strides_kernels_and_pads() {
    let (b, c_in, c_out) = (2usize, 3usize, 4usize);
    let configs = [
        (
            5usize,
            6usize,
            7usize,
            3usize,
            3usize,
            3usize,
            Conv3dParams {
                stride_t: 1,
                stride_hw: 1,
                pad_t_left: 2,
                pad_t_right: 0,
                pad_hw: 1,
            },
        ),
        (
            6,
            5,
            6,
            3,
            3,
            3,
            Conv3dParams {
                stride_t: 2,
                stride_hw: 1,
                pad_t_left: 1,
                pad_t_right: 1,
                pad_hw: 1,
            },
        ),
        (
            7,
            6,
            7,
            3,
            3,
            3,
            Conv3dParams {
                stride_t: 2,
                stride_hw: 2,
                pad_t_left: 2,
                pad_t_right: 1,
                pad_hw: 1,
            },
        ),
        (
            5,
            5,
            5,
            3,
            1,
            1,
            Conv3dParams {
                stride_t: 1,
                stride_hw: 1,
                pad_t_left: 2,
                pad_t_right: 0,
                pad_hw: 0,
            },
        ),
        (
            4,
            5,
            5,
            1,
            1,
            1,
            Conv3dParams {
                stride_t: 1,
                stride_hw: 1,
                pad_t_left: 0,
                pad_t_right: 0,
                pad_hw: 0,
            },
        ),
    ];
    for (t_in, h_in, w_in, kt, kh, kw, p) in configs {
        let xv: Vec<f32> = (0..b * c_in * t_in * h_in * w_in)
            .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.07)
            .collect();
        let wv: Vec<f32> = (0..c_out * c_in * kt * kh * kw)
            .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.11)
            .collect();
        let bias_v = vec![0.25f32, -0.5, 1.0, -1.5];
        let ns = NaiveSpec {
            b,
            c_in,
            t_in,
            h_in,
            w_in,
            c_out,
            kt,
            kh,
            kw,
        };
        let (want_dims, want_vals) = naive_conv3d(&ns, &xv, &wv, Some(&bias_v), &p);

        let x = Tensor::from_vec(xv, (b, c_in, t_in, h_in, w_in), &Device::Cpu).expect("x");
        let w = Tensor::from_vec(wv, (c_out, c_in, kt, kh, kw), &Device::Cpu).expect("w");
        let bias = Tensor::from_vec(bias_v, c_out, &Device::Cpu).expect("bias");
        let got = conv3d(&x, &w, Some(&bias), &p);
        assert!(got.is_ok(), "conv3d failed for params {p:?}: {got:?}");
        let got = got.expect("got");
        assert_eq!(got.dims(), want_dims.as_slice(), "dims mismatch for {p:?}");
        let gv = got
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec1");
        let max_d = gv
            .iter()
            .zip(want_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "conv3d max diff {max_d} for params {p:?}");

        if let Ok(metal) = crate::metal_device(0) {
            let xm = x.to_device(&metal).expect("xm");
            let wm = w.to_device(&metal).expect("wm");
            let bm = bias.to_device(&metal).expect("bm");
            let ym = conv3d(&xm, &wm, Some(&bm), &p)
                .expect("metal conv3d")
                .to_dtype(DType::F32)
                .expect("f32");
            let mv = ym
                .to_device(&Device::Cpu)
                .expect("mc")
                .flatten_all()
                .expect("fl")
                .to_vec1::<f32>()
                .expect("mv");
            let md = mv
                .iter()
                .zip(want_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(md < 1e-3, "Metal conv3d max diff {md} for {p:?}");
        }
    }
}

#[test]
fn conv3d_hand_sum_causal_length_and_refusals() {
    // All-ones 1x1x3x2x2 conv with 2x2x2 ones kernel no pad -> two output time slices of 8.0 each; +0.5 bias -> 8.5
    let x = Tensor::ones((1, 1, 3, 2, 2), DType::F32, &Device::Cpu).expect("ones x");
    let w = Tensor::ones((1, 1, 2, 2, 2), DType::F32, &Device::Cpu).expect("ones w");
    let bias = Tensor::from_vec(vec![0.5f32], 1, &Device::Cpu).expect("bias");
    let p = Conv3dParams::new(1, 1, 0, 0, 0);
    let y = conv3d(&x, &w, Some(&bias), &p);
    assert!(y.is_ok(), "hand conv failed: {y:?}");
    assert_eq!(
        y.expect("y")
            .flatten_all()
            .expect("fl")
            .to_vec1::<f32>()
            .expect("v"),
        vec![8.5, 8.5]
    );

    let cp = Conv3dParams::causal(3, 1, 1, 1);
    assert!(cp.is_ok(), "causal ctor failed: {cp:?}");
    let cp = cp.expect("cp");
    assert_eq!(cp.pad_t_left, 2);
    assert_eq!(cp.pad_t_right, 0);
    // Causal conv keeps temporal length T on stride_t = 1
    let x5 = Tensor::ones((1, 1, 5, 3, 3), DType::F32, &Device::Cpu).expect("x5");
    let w3 = Tensor::ones((1, 1, 3, 3, 3), DType::F32, &Device::Cpu).expect("w3");
    let y5 = conv3d(&x5, &w3, None, &cp).expect("causal conv");
    assert_eq!(y5.dims(), &[1, 1, 5, 3, 3]);

    // Refusal on zero stride with specific keyword
    let bad_stride = Conv3dParams {
        stride_t: 0,
        stride_hw: 1,
        pad_t_left: 0,
        pad_t_right: 0,
        pad_hw: 0,
    };
    match conv3d(&x5, &w3, None, &bad_stride) {
        Err(e) => assert!(format!("{e}").contains("stride"), "reason: {e}"),
        Ok(_) => panic!("zero stride not refused"),
    }
    // Refusal when kernel exceeds padded input
    let big_k = Tensor::ones((1, 1, 10, 3, 3), DType::F32, &Device::Cpu).expect("bigk");
    let no_pad = Conv3dParams::new(1, 1, 0, 0, 0);
    assert!(
        matches!(
            conv3d(&x5, &big_k, None, &no_pad),
            Err(Error::WeightsInvalid { .. }) | Err(Error::Validation { .. })
        ),
        "oversized kernel not refused"
    );
}
