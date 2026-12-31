//! Norm and causal SDPA tests on pinned Python literals and independent naive reference loop.

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;

use super::attention::causal_sdpa;
use super::norm::{layer_norm_last_dim, rms_norm_last_dim};
use crate::error::{Error, Result};

fn vec1(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.flatten_all()?.to_vec1::<f32>()?)
}

#[test]
fn te_rms_norm_and_layer_norm_match_pinned_python_literals() -> Result<()> {
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1usize, 4usize), &Device::Cpu)?;
    let w = Tensor::from_vec(vec![1.5f32, 0.5, 2.0, 1.0], (4usize,), &Device::Cpu)?;
    let b = Tensor::from_vec(vec![0.1f32, -0.2, 0.0, 0.5], (4usize,), &Device::Cpu)?;
    let got_rms = vec1(&rms_norm_last_dim(&x, &w, 1e-5)?)?;
    let got_ln = vec1(&layer_norm_last_dim(&x, &w, &b, 1e-5)?)?;
    // Independently computed Python literals for x=[1,2,3,4], w=[1.5,0.5,2,1], b=[0.1,-0.2,0,0.5], eps=1e-5.
    let rms_exp = [0.547_722_2f32, 0.365_148_13, 2.190_889, 1.460_592_5];
    let ln_exp = [-1.912_453_2f32, -0.423_605_9, 0.894_423_6, 1.841_635_5];
    for i in 0..4 {
        assert!(
            (got_rms[i] - rms_exp[i]).abs() < 1e-5,
            "rms norm idx {i}: {} vs pinned {}",
            got_rms[i],
            rms_exp[i]
        );
        assert!(
            (got_ln[i] - ln_exp[i]).abs() < 1e-5,
            "layer norm idx {i}: {} vs pinned {}",
            got_ln[i],
            ln_exp[i]
        );
    }
    Ok(())
}

fn naive_causal_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    seq: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let dim_f = dim.to_f64().ok_or_else(|| Error::validation("dim f64"))?;
    let scale = 1.0f64 / dim_f.sqrt();
    let mut out = vec![0.0f32; heads * seq * dim];
    for h in 0..heads {
        for qi in 0..seq {
            let mut scores = Vec::with_capacity(seq);
            for ki in 0..seq {
                if ki > qi {
                    scores.push(f64::NEG_INFINITY);
                    continue;
                }
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += f64::from(q[(h * seq + qi) * dim + d])
                        * f64::from(k[(h * seq + ki) * dim + d]);
                }
                scores.push(dot * scale);
            }
            let max_s = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for d in 0..dim {
                let mut acc = 0.0f64;
                for ki in 0..seq {
                    acc += (exps[ki] / sum_e) * f64::from(v[(h * seq + ki) * dim + d]);
                }
                out[(h * seq + qi) * dim + d] = acc
                    .to_f32()
                    .ok_or_else(|| Error::validation("f64 to f32 overflow"))?;
            }
        }
    }
    Ok(out)
}

#[test]
fn te_causal_sdpa_matches_naive_reference_and_chunk_invariance() -> Result<()> {
    let (heads, seq, dim) = (2usize, 7usize, 4usize);
    let mut qv = Vec::new();
    let mut kv = Vec::new();
    let mut vv = Vec::new();
    for i in 0..heads * seq * dim {
        let f1 = ((i * 13 + 7) % 31)
            .to_f32()
            .ok_or_else(|| Error::validation("to f32"))?;
        let f2 = ((i * 7 + 3) % 29)
            .to_f32()
            .ok_or_else(|| Error::validation("to f32"))?;
        let f3 = ((i * 19 + 11) % 23)
            .to_f32()
            .ok_or_else(|| Error::validation("to f32"))?;
        qv.push(f1 * 0.1 - 1.5);
        kv.push(f2 * 0.1 - 1.4);
        vv.push(f3 * 0.1 - 1.1);
    }
    let q = Tensor::from_vec(qv.clone(), (1usize, heads, seq, dim), &Device::Cpu)?;
    let k = Tensor::from_vec(kv.clone(), (1usize, heads, seq, dim), &Device::Cpu)?;
    let v = Tensor::from_vec(vv.clone(), (1usize, heads, seq, dim), &Device::Cpu)?;
    let dim_f = dim.to_f64().ok_or_else(|| Error::validation("dim f64"))?;
    let scale = 1.0 / dim_f.sqrt();

    let ref_out = naive_causal_sdpa(&qv, &kv, &vv, heads, seq, dim)?;
    let whole = vec1(&causal_sdpa(&q, &k, &v, scale, 64)?)?;
    let chunked = vec1(&causal_sdpa(&q, &k, &v, scale, 2)?)?;

    assert_eq!(whole.len(), ref_out.len());
    for i in 0..ref_out.len() {
        assert!(
            (whole[i] - ref_out[i]).abs() < 1e-5,
            "whole vs naive idx {i}"
        );
        assert!(
            (chunked[i] - ref_out[i]).abs() < 1e-5,
            "chunked vs naive idx {i}"
        );
    }
    Ok(())
}
