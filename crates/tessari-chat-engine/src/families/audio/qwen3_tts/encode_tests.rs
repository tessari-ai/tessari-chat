//! Unit tests for ECAPA Res2Net topology, SE blocks and full speaker embedding.

use candle_core::{Device, Tensor};

use super::super::mel;
use super::speaker::{
    encode_ecapa_features, se_res2net_forward, tdnn_forward, Conv1dW, EcapaBlockWeights,
    EcapaConfig, EcapaWeights,
};
use super::tensor_tests::{is_val, Res};

fn conv_w(out_c: usize, in_c: usize, k: usize, seed: usize, dev: &Device) -> Res<Conv1dW> {
    let mut v = Vec::with_capacity(out_c * in_c * k);
    for i in 0..out_c * in_c * k {
        v.push(((i + seed * 17) as f32 * 0.23).sin() * 0.4);
    }
    let b = (0..out_c)
        .map(|i| ((i + seed) as f32 * 0.11).cos() * 0.2)
        .collect::<Vec<f32>>();
    Ok(Conv1dW {
        w: Tensor::from_vec(v, (out_c, in_c, k), dev)?,
        b: Tensor::from_vec(b, (out_c,), dev)?,
    })
}

fn identity_conv(n: usize, dev: &Device) -> Res<Conv1dW> {
    let mut v = vec![0.0f32; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    Ok(Conv1dW {
        w: Tensor::from_vec(v, (n, n, 1), dev)?,
        b: Tensor::from_vec(vec![0.0f32; n], (n,), dev)?,
    })
}

fn zero_conv(out_c: usize, in_c: usize, dev: &Device) -> Res<Conv1dW> {
    Ok(Conv1dW {
        w: Tensor::from_vec(vec![0.0f32; out_c * in_c], (out_c, in_c, 1), dev)?,
        b: Tensor::from_vec(vec![0.0f32; out_c], (out_c,), dev)?,
    })
}

fn tiny_ecapa_cfg() -> EcapaConfig {
    EcapaConfig {
        feature_dim: 4,
        channels: 24,
        scale: 8,
        se_channels: 6,
        mfa_channels: 24,
        attention_channels: 8,
        embedding_dim: 10,
        input_kernel: 5,
        kernels: [3, 3, 3],
        dilations: [2, 3, 4],
        stats_eps: 1e-12,
    }
}

fn tiny_ecapa_weights(cfg: &EcapaConfig, dev: &Device) -> Res<EcapaWeights> {
    let c = cfg.channels;
    let w = c / cfg.scale;
    let mut blocks = Vec::new();
    for i in 0..3usize {
        let mut branches = Vec::new();
        for j in 0..7usize {
            branches.push(conv_w(w, w, cfg.kernels[i], 100 + i * 10 + j, dev)?);
        }
        blocks.push(EcapaBlockWeights {
            tdnn1: conv_w(c, c, 1, 20 + i, dev)?,
            branches,
            tdnn2: conv_w(c, c, 1, 30 + i, dev)?,
            se1: conv_w(cfg.se_channels, c, 1, 40 + i, dev)?,
            se2: conv_w(c, cfg.se_channels, 1, 50 + i, dev)?,
        });
    }
    Ok(EcapaWeights {
        input: conv_w(c, cfg.feature_dim, cfg.input_kernel, 5, dev)?,
        blocks,
        mfa: conv_w(cfg.mfa_channels, 3 * c, 1, 60, dev)?,
        asp_tdnn: conv_w(cfg.attention_channels, 3 * cfg.mfa_channels, 1, 61, dev)?,
        asp_conv: conv_w(cfg.mfa_channels, cfg.attention_channels, 1, 62, dev)?,
        fc: conv_w(cfg.embedding_dim, 2 * cfg.mfa_channels, 1, 63, dev)?,
    })
}

#[test]
fn encode_config_defaults_match_checkpoint_geometry() {
    let c = EcapaConfig::default();
    assert_eq!(c.feature_dim, 128);
    assert_eq!(c.channels, 512);
    assert_eq!(c.scale, 8);
    assert_eq!(c.se_channels, 128);
    assert_eq!(c.mfa_channels, 1536);
    assert_eq!(c.attention_channels, 128);
    assert_eq!(c.input_kernel, 5);
    assert_eq!(c.kernels, [3, 3, 3]);
    assert_eq!(c.dilations, [2, 3, 4]);
    assert!((c.stats_eps - 1e-12).abs() < 1e-20);
}

#[test]
fn encode_res2net_merge_first1_chunks_and_branches() -> Res<()> {
    let dev = Device::Cpu;
    let mut vals = vec![100.0f32, 101.0, 102.0];
    for i in 1..8usize {
        vals.extend([10.0 * i as f32; 3]);
    }
    let mut yv = Vec::with_capacity(24 * 5);
    for &v in &vals {
        yv.extend([v; 5]);
    }
    let y = Tensor::from_vec(yv, (1, 24, 5), &dev)?;
    let mut branches = Vec::new();
    for b in 0..7usize {
        let mut cv = identity_conv(3, &dev)?;
        cv.b = Tensor::from_vec(vec![1000.0 * (b as f32 + 1.0), 0.0, 0.0], (3,), &dev)?;
        branches.push(cv);
    }
    let merged = super::speaker::res2net_merge(&branches, &y, 3, 1, 1, 1)?;
    assert_eq!(merged.dims(), &[1, 24, 5]);
    let got = merged.to_vec3::<f32>()?;
    let expected_c = [
        100.0, 101.0, 102.0, 1010.0, 10.0, 10.0, 3030.0, 30.0, 30.0, 6060.0, 60.0, 60.0, 10100.0,
        100.0, 100.0, 15150.0, 150.0, 150.0, 21210.0, 210.0, 210.0, 28280.0, 280.0, 280.0,
    ];
    for (c, ch) in got[0].iter().enumerate().take(24) {
        for (t, &val) in ch.iter().enumerate().take(5) {
            assert!(
                (val - expected_c[c]).abs() < 1e-4,
                "channel {c} time {t}: got {val} expected {}",
                expected_c[c]
            );
        }
    }
    assert!(is_val(super::speaker::res2net_merge(
        &branches[..2],
        &y,
        3,
        1,
        1,
        1
    )));
    Ok(())
}

#[test]
fn encode_block_residual_and_se_gate() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = EcapaConfig {
        feature_dim: 8,
        channels: 8,
        scale: 8,
        se_channels: 1,
        kernels: [1, 1, 1],
        dilations: [1, 1, 1],
        ..tiny_ecapa_cfg()
    };
    let mut branches = Vec::new();
    for _ in 0..7usize {
        branches.push(identity_conv(1, &dev)?);
    }
    let block = EcapaBlockWeights {
        tdnn1: identity_conv(8, &dev)?,
        branches,
        tdnn2: identity_conv(8, &dev)?,
        se1: zero_conv(1, 8, &dev)?,
        se2: zero_conv(8, 1, &dev)?,
    };
    let x = Tensor::from_vec(vec![1.0f32; 8 * 4], (1, 8, 4), &dev)?;
    let out = se_res2net_forward(&block, &x, &cfg, 0)?;
    let ov = out.to_vec3::<f32>()?;
    let expected = [1.5f32, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
    for (c, ch) in ov[0].iter().enumerate().take(8) {
        for (t, &val) in ch.iter().enumerate().take(4) {
            assert!((val - expected[c]).abs() < 1e-5, "c{c} t{t}: {val}");
        }
    }
    Ok(())
}

#[test]
fn encode_tdnn_reflect_dilation_naive_match() -> Res<()> {
    let dev = Device::Cpu;
    let w = Tensor::from_vec(vec![0.5f32, -0.25, 0.75, -0.3, 0.6, 0.2], (2, 1, 3), &dev)?;
    let b = Tensor::from_vec(vec![0.1f32, -0.2], (2,), &dev)?;
    let conv = Conv1dW { w, b };
    let xv = vec![1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0];
    let x = Tensor::from_vec(xv.clone(), (1, 1, 7), &dev)?;
    let out = tdnn_forward(&conv, &x, 3, 2)?;
    assert_eq!(out.dims(), &[1, 2, 7]);
    let ov = out.to_vec3::<f32>()?;
    let wv = conv.w.to_vec3::<f32>()?;
    let bv = conv.b.to_vec1::<f32>()?;
    for (oc, w_row) in wv.iter().enumerate().take(2) {
        for (t, &out_v) in ov[0][oc].iter().enumerate().take(7) {
            let mut sum = bv[oc];
            for (tap, &w_val) in w_row[0].iter().enumerate().take(3) {
                let pos = t as i64 + (2 * tap) as i64 - 2;
                sum += w_val * xv[mel::reflect_index(pos, 7)];
            }
            let expect = sum.max(0.0);
            assert!(
                (out_v - expect).abs() < 1e-5,
                "oc{oc} t{t}: {out_v} vs {expect}"
            );
        }
    }
    Ok(())
}

#[test]
fn encode_full_tiny_ecapa_embedding_shape_finite_and_deterministic() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = tiny_ecapa_cfg();
    let w = tiny_ecapa_weights(&cfg, &dev)?;
    let mut mv = Vec::new();
    for i in 0..4 * 14usize {
        mv.push(((i as f32) * 0.37).sin() * 2.0);
    }
    let mel = Tensor::from_vec(mv, (1, 4, 14), &dev)?;
    let emb1 = encode_ecapa_features(&w, &cfg, &mel)?;
    assert_eq!(emb1.len(), cfg.embedding_dim);
    assert!(emb1.iter().all(|v| v.is_finite()));
    let max_abs = emb1.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(
        max_abs > 1e-3,
        "embedding must be non-degenerate, max_abs={max_abs}"
    );
    let emb2 = encode_ecapa_features(&w, &cfg, &mel)?;
    assert_eq!(emb1, emb2, "deterministic embedding across two runs");

    let mel_b = Tensor::from_vec(vec![0.5f32; 4 * 20], (1, 4, 20), &dev)?;
    let emb_b = encode_ecapa_features(&w, &cfg, &mel_b)?;
    assert_eq!(emb_b.len(), cfg.embedding_dim);
    assert_ne!(emb1, emb_b, "different mel input must change embedding");

    let bad = Tensor::from_vec(vec![0.1f32; 5 * 14], (1, 5, 14), &dev)?;
    assert!(is_val(encode_ecapa_features(&w, &cfg, &bad)));
    Ok(())
}
