//! PatchMerger pre/post-shuffle LayerNorm parity against real HF `Qwen3VLVisionPatchMerger`.

use std::collections::BTreeMap;

use candle_core::{Device, Tensor};
use num_traits::ToPrimitive;
use serde::Deserialize;

use super::merger::patch_merger;
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct MergerCase {
    use_postshuffle_norm: bool,
    input: Vec<Vec<f32>>,
    expected: Vec<Vec<f32>>,
    state_dict: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct VisFixture {
    mergers: Vec<MergerCase>,
}

// Dynamic-rank JSON arrays in test fixtures are flattened into (dims, values) for `Tensor::from_vec`.
fn shape_of(v: &serde_json::Value, depth: usize, dims: &mut Vec<usize>) {
    if let serde_json::Value::Array(items) = v {
        if dims.len() == depth {
            dims.push(items.len());
        }
        if let Some(first) = items.first() {
            shape_of(first, depth + 1, dims);
        }
    }
}

fn collect_nums(v: &serde_json::Value, out: &mut Vec<f32>) -> Result<()> {
    match v {
        serde_json::Value::Array(items) => {
            for it in items {
                collect_nums(it, out)?;
            }
            Ok(())
        }
        serde_json::Value::Number(n) => {
            let f = n.as_f64().ok_or_else(|| Error::validation("number f64"))?;
            out.push(
                f.to_f32()
                    .ok_or_else(|| Error::validation("f64 to f32 overflow"))?,
            );
            Ok(())
        }
        _ => Err(Error::validation("non-numeric state_dict leaf")),
    }
}

fn flatten_value(v: &serde_json::Value) -> Result<(Vec<usize>, Vec<f32>)> {
    let mut dims = Vec::new();
    shape_of(v, 0, &mut dims);
    let mut vals = Vec::new();
    collect_nums(v, &mut vals)?;
    Ok((dims, vals))
}

#[test]
fn vision_patch_merger_matches_hf_pre_and_post_norm_goldens() -> Result<()> {
    let fx: VisFixture =
        serde_json::from_str(include_str!("../fixtures/vision_unit_fixtures.json"))
            .map_err(|e| Error::validation(format!("parse vision fixture: {e}")))?;
    assert_eq!(fx.mergers.len(), 2);
    assert!(!fx.mergers[0].use_postshuffle_norm && fx.mergers[1].use_postshuffle_norm);

    for mc in &fx.mergers {
        let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
        for (k, v) in &mc.state_dict {
            let (shape, vals) = flatten_value(v)?;
            let t = Tensor::from_vec(vals, shape.as_slice(), &Device::Cpu)?;
            tensors.insert(format!("m.{k}"), t);
        }
        let in_flat: Vec<f32> = mc.input.iter().flatten().copied().collect();
        let in_dim = mc.input.first().map(|r| r.len()).unwrap_or(0);
        let x = Tensor::from_vec(in_flat, (mc.input.len(), in_dim), &Device::Cpu)?;
        let y = patch_merger(&tensors, "m", &x, mc.use_postshuffle_norm, 1e-6, 4)?;
        let exp_flat: Vec<f32> = mc.expected.iter().flatten().copied().collect();
        assert_eq!(
            y.dims(),
            &[mc.expected.len(), mc.expected[0].len()],
            "merger output dims post={}",
            mc.use_postshuffle_norm
        );
        let got = y.flatten_all()?.to_vec1::<f32>()?;
        let mut d = 0.0f64;
        for (&g, &e) in got.iter().zip(exp_flat.iter()) {
            d = d.max(f64::from((g - e).abs()));
        }
        assert!(
            d < 1e-4,
            "merger post={} max diff {d} >= 1e-4",
            mc.use_postshuffle_norm
        );
    }

    // Pin candle erf vs tanh GELU on value 1.0 (independent oracle literals).
    let one = Tensor::from_vec(vec![1.0f32], (1usize,), &Device::Cpu)?;
    let erf_v = one.gelu_erf()?.to_vec1::<f32>()?[0];
    let tanh_v = one.gelu()?.to_vec1::<f32>()?[0];
    assert!(
        (erf_v - 0.841_344_8).abs() < 1e-6,
        "gelu_erf mismatch {erf_v}"
    );
    assert!(
        (tanh_v - 0.841_191_95).abs() < 1e-6,
        "gelu tanh mismatch {tanh_v}"
    );
    Ok(())
}
