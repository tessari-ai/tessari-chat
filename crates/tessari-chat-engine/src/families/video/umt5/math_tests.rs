//! Pure T5 norm, relative position bucket, GELU and tiny 2-block mask isolation tests.

use candle_core::{Device, Tensor};

use super::blocks::{
    attention_mask_additive, block_forward, gelu_tanh, gelu_tanh_mul, relative_bias_from_table,
    relative_position_bucket, t5_layer_norm, AttnWeights, FfnWeights,
};
use super::config::Umt5Config;
use super::weights::linear_2d;
use crate::error::Result;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn umt5_t5_layer_norm_weight_only_and_no_mean_centering() -> Result<()> {
    let dev = Device::Cpu;
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1usize, 1usize, 4usize), &dev)?;
    let w = Tensor::from_vec(vec![2.0f32, 1.0, 0.5, 1.0], 4usize, &dev)?;
    let y = t5_layer_norm(&x, &w, 1e-6)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let inv = 1.0f32 / (7.5f32 + 1e-6).sqrt();
    let want = [
        1.0 * inv * 2.0,
        2.0 * inv * 1.0,
        3.0 * inv * 0.5,
        4.0 * inv * 1.0,
    ];
    assert!(
        max_abs_diff(&y, &want) < 1e-6,
        "T5LayerNorm literal mismatch: {y:?}"
    );

    let x_shift = Tensor::from_vec(
        vec![11.0f32, 12.0, 13.0, 14.0],
        (1usize, 1usize, 4usize),
        &dev,
    )?;
    let y_shift = t5_layer_norm(&x_shift, &w, 1e-6)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(
        max_abs_diff(&y, &y_shift) > 0.5,
        "RMSNorm must not subtract mean (shift changed output)"
    );
    Ok(())
}

#[test]
fn umt5_relative_position_bucket_401_table_and_bias_matrix() -> Result<()> {
    let doc: serde_json::Value =
        serde_json::from_str::<serde_json::Value>(include_str!("fixtures/rel_bucket_table.json"))
            .map_err(|e| crate::error::Error::validation(format!("fixture json: {e}")))?;
    let buckets = doc["buckets"].as_array().expect("buckets");
    assert_eq!(buckets.len(), 401);
    for (i, b) in buckets.iter().enumerate() {
        let rel = i64::try_from(i).expect("idx") - 200;
        let want = usize::try_from(b.as_u64().expect("b")).expect("usize");
        assert_eq!(relative_position_bucket(rel, 32, 128), want, "rel={rel}");
    }
    let dev = Device::Cpu;
    let mut table = vec![0.0f32; 32 * 2];
    for row in 0..32 {
        table[row * 2] = (row * 2) as f32;
        table[row * 2 + 1] = (row * 2 + 1) as f32;
    }
    let rt = Tensor::from_vec(table, (32usize, 2usize), &dev)?;
    let rb = relative_bias_from_table(&rt, 3, 2, 32, 128, &dev)?;
    assert_eq!(rb.dims(), &[1, 2, 3, 3]);
    // rel(0,0)=0 -> bucket 0 -> head0 = 0.0; rel(q=0,k=1)=1 -> bucket 17 -> head1 = 35.0
    let rb_flat = rb.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(rb_flat[0], 0.0);
    assert_eq!(rb_flat[10], 35.0);
    Ok(())
}

#[test]
fn umt5_gelu_tanh_and_gated_ffn_literal_constants() -> Result<()> {
    let dev = Device::Cpu;
    let x = Tensor::from_vec(vec![0.0f32, 0.5, 1.0, -1.0, 2.0], 5usize, &dev)?;
    let g = gelu_tanh(&x)?.to_vec1::<f32>()?;
    let want = [0.0f32, 0.345_714, 0.841_192, -0.158_808_01, 1.954_597_7];
    for (got, w) in g.iter().zip(want.iter()) {
        assert!(
            (got - w).abs() < 1e-5,
            "gelu_tanh literal got {got} want {w}"
        );
    }

    let wi0 = Tensor::from_vec(vec![1.0f32, -1.0], 2usize, &dev)?;
    let wi1 = Tensor::from_vec(vec![2.0f32, 0.5], 2usize, &dev)?;
    let m = gelu_tanh_mul(&wi0, &wi1)?.to_vec1::<f32>()?;
    assert!((m[0] - 1.682_384).abs() < 1e-5 && (m[1] + 0.079_404).abs() < 1e-5);
    let wo = Tensor::from_vec(vec![1.0f32, 2.0, 0.5, -1.0], (2usize, 2usize), &dev)?;
    let out = linear_2d(&Tensor::from_vec(m, (1usize, 2usize), &dev)?, &wo)?.to_vec2::<f32>()?;
    assert!((out[0][0] - 1.523_576).abs() < 1e-5 && (out[0][1] - 0.920_596).abs() < 1e-5);
    Ok(())
}

#[test]
fn wan_umt5_tiny_2block_mask_isolation_and_zero_out() -> Result<()> {
    let cfg = Umt5Config::tiny();
    assert_eq!(Umt5Config::umt5_xxl().d_model, 4096);
    assert_eq!(Umt5Config::umt5_xxl().num_heads, 64);
    assert_eq!(Umt5Config::umt5_xxl().num_layers, 24);
    let dev = Device::Cpu;
    let make_w = |seed: u32, rows: usize, cols: usize| -> Result<Tensor> {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (((u32::try_from(i).unwrap_or(0) + seed) % 29) as f32 - 14.0) * 0.03)
            .collect();
        Ok(Tensor::from_vec(vals, (rows, cols), &dev)?)
    };
    let mk_block = |s: u32| -> Result<(AttnWeights, FfnWeights)> {
        Ok((
            AttnWeights {
                q: make_w(s + 1, cfg.d_model, cfg.d_model)?,
                k: make_w(s + 2, cfg.d_model, cfg.d_model)?,
                v: make_w(s + 3, cfg.d_model, cfg.d_model)?,
                o: make_w(s + 4, cfg.d_model, cfg.d_model)?,
                ln_weight: Tensor::from_vec(vec![1.0f32; cfg.d_model], cfg.d_model, &dev)?,
            },
            FfnWeights {
                wi_0: make_w(s + 5, cfg.d_ff, cfg.d_model)?,
                wi_1: make_w(s + 6, cfg.d_ff, cfg.d_model)?,
                wo: make_w(s + 7, cfg.d_model, cfg.d_ff)?,
                ln_weight: Tensor::from_vec(vec![1.0f32; cfg.d_model], cfg.d_model, &dev)?,
            },
        ))
    };
    let (a0, f0) = mk_block(10)?;
    let (a1, f1) = mk_block(50)?;
    let run = |x: &Tensor| -> Result<Vec<f32>> {
        let m_add = attention_mask_additive(&[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], &dev)?;
        let rb = relative_bias_from_table(
            &make_w(99, 32, cfg.num_heads)?,
            12,
            cfg.num_heads,
            32,
            128,
            &dev,
        )?;
        let h1 = block_forward(
            x,
            &a0,
            &f0,
            &m_add,
            &rb,
            (cfg.num_heads, cfg.d_kv),
            cfg.layer_norm_epsilon,
        )?;
        let h2 = block_forward(
            &h1,
            &a1,
            &f1,
            &m_add,
            &rb,
            (cfg.num_heads, cfg.d_kv),
            cfg.layer_norm_epsilon,
        )?;
        let normed = t5_layer_norm(
            &h2,
            &Tensor::from_vec(vec![1.0f32; cfg.d_model], cfg.d_model, &dev)?,
            1e-6,
        )?;
        let am_t = Tensor::from_vec(
            vec![
                1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            (1usize, 12usize, 1usize),
            &dev,
        )?;
        Ok(normed
            .broadcast_mul(&am_t)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    };
    let base_x = Tensor::from_vec(
        (0..12 * 64)
            .map(|i| (f32::from(u8::try_from(i % 17).unwrap_or(0)) - 8.0) * 0.05)
            .collect(),
        (1usize, 12usize, 64usize),
        &dev,
    )?;
    let y0 = run(&base_x)?;
    assert_eq!(y0.len(), 12 * 64);
    assert!(y0.iter().all(|v| v.is_finite()));
    assert!(
        y0[6 * 64..].iter().all(|&v| v == 0.0),
        "masked positions must be exact zero after zero_out"
    );

    let mut x_pert_mask = (0..12 * 64)
        .map(|i| (f32::from(u8::try_from(i % 17).unwrap_or(0)) - 8.0) * 0.05)
        .collect::<Vec<f32>>();
    for v in &mut x_pert_mask[8 * 64..9 * 64] {
        *v += 5.0;
    }
    let y_mask_pert = run(&Tensor::from_vec(
        x_pert_mask,
        (1usize, 12usize, 64usize),
        &dev,
    )?)?;
    assert!(
        max_abs_diff(&y0[..6 * 64], &y_mask_pert[..6 * 64]) < 1e-5,
        "masked token leaked into unmasked outputs"
    );

    let mut x_pert_real = (0..12 * 64)
        .map(|i| (f32::from(u8::try_from(i % 17).unwrap_or(0)) - 8.0) * 0.05)
        .collect::<Vec<f32>>();
    for v in &mut x_pert_real[2 * 64..3 * 64] {
        *v += 5.0;
    }
    let y_real_pert = run(&Tensor::from_vec(
        x_pert_real,
        (1usize, 12usize, 64usize),
        &dev,
    )?)?;
    assert!(
        max_abs_diff(&y0[..6 * 64], &y_real_pert[..6 * 64]) > 1e-4,
        "control arm: unmasked perturbation must affect outputs"
    );
    Ok(())
}
