//! Cluster SFX-D T5Gemma attention, block placement and full encoder tests.

use candle_core::{DType, Device, Tensor};

use crate::error::Error;

use super::config::T5GemmaConfig;
use super::t5gemma::{
    key_padding_mask_2d, t5_attention, t5_encode, t5_encode_with_mask_mode, t5_layer_forward,
};
use super::t5weights::{T5EncoderWeights, T5LayerWeights};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn close_vec64(a: &[f32], expected: &[f64], tol: f64) -> bool {
    a.len() == expected.len()
        && a.iter()
            .zip(expected)
            .all(|(&x, &e)| (f64::from(x) - e).abs() <= tol)
}

fn is_val<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

fn t1(vals: &[f32], dev: &Device) -> Res<Tensor> {
    Ok(Tensor::from_vec(vals.to_vec(), (vals.len(),), dev)?)
}

fn zeros(rows: usize, cols: usize, dev: &Device) -> Res<Tensor> {
    Ok(Tensor::zeros((rows, cols), DType::F32, dev)?)
}

fn ident2(dev: &Device) -> Res<Tensor> {
    Ok(Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], (2, 2), dev)?)
}

fn gqa_cfg() -> T5GemmaConfig {
    T5GemmaConfig {
        hidden_size: 16,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        intermediate_size: 32,
        num_hidden_layers: 2,
        vocab_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        query_pre_attn_scalar: 64.0,
        attn_logit_softcap: 50.0,
        t5_pad_token_id: 0,
    }
}

#[test]
fn t5_attention_gqa_and_masked_key_probabilities_zero() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = gqa_cfg();
    let q: Vec<f32> = [0.1, -0.2, 0.3, 0.4]
        .iter()
        .copied()
        .cycle()
        .take(48)
        .collect();
    let kv: Vec<f32> = [0.5, -0.3, 0.2, -0.1]
        .iter()
        .copied()
        .cycle()
        .take(24)
        .collect();
    let qt = Tensor::from_vec(q, (1, 4, 3, 4), &dev)?;
    let kt = Tensor::from_vec(kv.clone(), (1, 2, 3, 4), &dev)?;
    let vt = Tensor::from_vec(kv, (1, 2, 3, 4), &dev)?;
    let mask = key_padding_mask_2d(3, 2, &dev)?;
    let (out, probs) = t5_attention(&qt, &kt, &vt, &cfg, Some(&mask))?;
    assert_eq!(out.dims(), &[1, 4, 3, 4]);
    assert_eq!(probs.dims(), &[1, 4, 3, 3]);
    assert_eq!(probs.elem_count(), 36);
    let pv = probs.reshape((12, 3))?.to_vec2::<f32>()?;
    assert_eq!(pv.len(), 12);
    for row in &pv {
        assert_eq!(row.len(), 3);
        let s: f32 = row.iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "prob row sum {s}");
        assert!(row[2] < 1e-6, "masked key prob must be ~0: {row:?}");
        assert!(row[0] + row[1] > 0.99);
    }
    let (_o2, p_nomask) = t5_attention(&qt, &kt, &vt, &cfg, None)?;
    let pnv = p_nomask.reshape((12, 3))?.to_vec2::<f32>()?;
    assert!(pnv[0][2] > 0.05, "without mask key 2 must be attended");
    Ok(())
}

#[test]
fn t5_layer_post_norm_placement_order_and_ff_residual() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = T5GemmaConfig {
        hidden_size: 2,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        head_dim: 2,
        intermediate_size: 2,
        num_hidden_layers: 1,
        vocab_size: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        query_pre_attn_scalar: 2.0,
        attn_logit_softcap: 0.0,
        t5_pad_token_id: 0,
    };
    let lw = T5LayerWeights {
        pre_sa_ln: t1(&[1.0, 1.0], &dev)?,
        post_sa_ln: t1(&[2.0, 2.0], &dev)?,
        pre_ff_ln: t1(&[1.0, 1.0], &dev)?,
        post_ff_ln: t1(&[1.0, 1.0], &dev)?,
        q_proj: ident2(&dev)?,
        k_proj: zeros(2, 2, &dev)?,
        v_proj: ident2(&dev)?,
        o_proj: ident2(&dev)?,
        mlp_gate: zeros(2, 2, &dev)?,
        mlp_up: zeros(2, 2, &dev)?,
        mlp_down: zeros(2, 2, &dev)?,
    };
    let x = Tensor::from_vec(vec![1.0, 3.0, 2.0, 4.0], (1, 2, 2), &dev)?;
    let y = t5_layer_forward(&x, &lw, &cfg, None)?;
    assert_eq!(y.dims(), &[1, 2, 2]);
    let yv = y.to_vec3::<f32>()?;
    let r0 = &yv[0][0];
    let r1 = &yv[0][1];
    assert!(
        close_vec64(r0, &[2.6235881034291335, 6.919688399308801], 1e-5)
            && close_vec64(r1, &[3.6235881034291335, 7.919688399308801], 1e-5),
        "post-norm placement mismatch: {r0:?} {r1:?}"
    );
    let wrong_no_post = [2.079669051189507, 5.606551653157618];
    assert!((f64::from(r0[0]) - wrong_no_post[0]).abs() > 0.1);
    Ok(())
}

fn det_vec(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let m = i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17)) % 23;
            let f = f32::from(u16::try_from(m).unwrap_or(0));
            f * 0.06 - 0.66
        })
        .collect()
}

fn mat(rows: usize, cols: usize, seed: usize, dev: &Device) -> Res<Tensor> {
    Ok(Tensor::from_vec(
        det_vec(rows * cols, seed),
        (rows, cols),
        dev,
    )?)
}

fn tiny_t5_weights(cfg: &T5GemmaConfig, dev: &Device) -> Res<T5EncoderWeights> {
    let h = cfg.hidden_size;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let mut layers = Vec::new();
    for l in 0..cfg.num_hidden_layers {
        let b = l * 100 + 1;
        layers.push(T5LayerWeights {
            pre_sa_ln: Tensor::from_vec(
                det_vec(h, b + 1).iter().map(|v| v + 0.5).collect(),
                (h,),
                dev,
            )?,
            post_sa_ln: Tensor::from_vec(
                det_vec(h, b + 2).iter().map(|v| v + 0.5).collect(),
                (h,),
                dev,
            )?,
            pre_ff_ln: Tensor::from_vec(
                det_vec(h, b + 3).iter().map(|v| v + 0.5).collect(),
                (h,),
                dev,
            )?,
            post_ff_ln: Tensor::from_vec(
                det_vec(h, b + 4).iter().map(|v| v + 0.5).collect(),
                (h,),
                dev,
            )?,
            q_proj: mat(h, h, b + 5, dev)?,
            k_proj: mat(kv_dim, h, b + 6, dev)?,
            v_proj: mat(kv_dim, h, b + 7, dev)?,
            o_proj: mat(h, h, b + 8, dev)?,
            mlp_gate: mat(cfg.intermediate_size, h, b + 9, dev)?,
            mlp_up: mat(cfg.intermediate_size, h, b + 10, dev)?,
            mlp_down: mat(h, cfg.intermediate_size, b + 11, dev)?,
        });
    }
    Ok(T5EncoderWeights {
        embed_tokens: Tensor::from_vec(
            det_vec(cfg.vocab_size * h, 77)
                .into_iter()
                .map(|v| v * 0.5)
                .collect(),
            (cfg.vocab_size, h),
            dev,
        )?,
        final_norm: Tensor::from_vec(vec![0.1; h], (h,), dev)?,
        layers,
    })
}

#[test]
fn t5_encode_pad_invariance_and_unmasked_control_arm() -> Res<()> {
    let dev = Device::Cpu;
    let cfg = T5GemmaConfig {
        hidden_size: 8,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 4,
        intermediate_size: 16,
        num_hidden_layers: 2,
        vocab_size: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        query_pre_attn_scalar: 16.0,
        attn_logit_softcap: 20.0,
        t5_pad_token_id: 0,
    };
    let w = tiny_t5_weights(&cfg, &dev)?;
    let ids_a = [3u32, 5, 9, 12, 20];
    let ids_b = [3u32, 5, 9, 7, 2];
    let ma = t5_encode(&w, &cfg, &ids_a, 3)?;
    let mb = t5_encode(&w, &cfg, &ids_b, 3)?;
    assert_eq!(ma.dims(), &[1, 5, 8]);
    assert_eq!(mb.dims(), &[1, 5, 8]);
    let pa = ma.narrow(1, 0, 3)?.flatten_all()?.to_vec1::<f32>()?;
    let pb = mb.narrow(1, 0, 3)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(pa.len(), 24);
    assert!(pa.iter().all(|v| v.is_finite()));
    let masked_diff = pa
        .iter()
        .zip(&pb)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);

    let ua = t5_encode_with_mask_mode(&w, &cfg, &ids_a, 3, false)?
        .narrow(1, 0, 3)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let ub = t5_encode_with_mask_mode(&w, &cfg, &ids_b, 3, false)?
        .narrow(1, 0, 3)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let unmasked_diff = ua
        .iter()
        .zip(&ub)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        masked_diff < 1e-4,
        "masked valid positions must be pad-invariant: {masked_diff}"
    );
    assert!(
        unmasked_diff > 1e-2,
        "unmasked control arm must differ: {unmasked_diff}"
    );
    assert!(is_val(t5_encode(&w, &cfg, &[1, 2], 5)));
    assert!(is_val(t5_encode(&w, &cfg, &[99], 1)));
    Ok(())
}
