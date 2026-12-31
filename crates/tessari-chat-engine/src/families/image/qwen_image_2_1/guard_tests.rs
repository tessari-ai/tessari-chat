//! Guard tests for block-causal masks, SDPA equivalence and modulation/norm helpers.

use candle_core::{DType, Device, Tensor};

use super::block::{
    layer_norm_no_affine, modulate_scale, select_modulation_rows, weighted_rms_norm,
    zero_center_rms_norm,
};
use super::kv_cache::PrefixSegment;
use super::mask::dense_block_causal_mask;
use super::sdpa::{sdpa_masked, segment_prefill_sdpa, SdpaParams};
use super::test_support::{det_tensor, max_abs_diff};
use crate::error::Result;

fn sample_ids() -> Vec<i64> {
    vec![-1, -1, 0, 0, 0, 0, -1, 1, 1, 1, 1]
}

#[test]
fn dit_dense_mask_literal_pairs_and_key_valid() -> Result<()> {
    let ids = sample_ids();
    let row0 = dense_block_causal_mask(&ids, None, &[0], ids.len())?;
    assert_eq!(
        row0,
        vec![true, false, false, false, false, false, false, false, false, false, false]
    );
    let row2 = dense_block_causal_mask(&ids, None, &[2], ids.len())?;
    assert_eq!(
        row2,
        vec![true, true, true, true, true, true, false, false, false, false, false]
    );
    let row6 = dense_block_causal_mask(&ids, None, &[6], ids.len())?;
    assert_eq!(
        row6,
        vec![true, true, true, true, true, true, true, false, false, false, false]
    );
    let row7 = dense_block_causal_mask(&ids, None, &[7], ids.len())?;
    assert_eq!(row7, vec![true; 11]);

    let mut kv = vec![true; ids.len()];
    kv[1] = false;
    let q_all: Vec<usize> = (0..ids.len()).collect();
    let with_kv = dense_block_causal_mask(&ids, Some(&kv), &q_all, ids.len())?;
    assert_eq!(with_kv.len(), ids.len() * ids.len());
    for r in 0..ids.len() {
        assert!(
            !with_kv[r * ids.len() + 1],
            "padded key 1 must be masked on row {r}"
        );
    }
    assert!(with_kv[0]);
    assert!(dense_block_causal_mask(&ids, None, &[99], ids.len()).is_err());
    Ok(())
}

#[test]
fn dit_segment_prefill_sdpa_matches_dense_mask_and_query_chunking() -> Result<()> {
    let segs = vec![
        PrefixSegment {
            start: 0,
            end: 2,
            is_text: true,
        },
        PrefixSegment {
            start: 2,
            end: 6,
            is_text: false,
        },
        PrefixSegment {
            start: 6,
            end: 7,
            is_text: true,
        },
    ];
    let q = det_tensor(&[1usize, 2usize, 11usize, 8usize], 11, 1.0)?;
    let k = det_tensor(&[1usize, 2usize, 11usize, 8usize], 23, 1.0)?;
    let v = det_tensor(&[1usize, 2usize, 11usize, 8usize], 37, 1.0)?;
    let scale = 1.0 / (8.0f64).sqrt();

    let seg_out = segment_prefill_sdpa(
        &q,
        &k,
        &v,
        &segs,
        7,
        &SdpaParams {
            key_valid: None,
            scale,
            q_chunk: 0,
        },
    )?;
    let q_all: Vec<usize> = (0..11).collect();
    let mask = dense_block_causal_mask(&sample_ids(), None, &q_all, 11)?;
    let dense_out = sdpa_masked(
        &q,
        &k,
        &v,
        Some(&mask),
        &SdpaParams {
            key_valid: None,
            scale,
            q_chunk: 0,
        },
    )?;
    let d1 = max_abs_diff(&seg_out, &dense_out)?;
    assert!(d1 < 1e-4, "segment vs dense diff {d1}");

    let mut kv = vec![true; 11];
    kv[1] = false;
    kv[9] = false;
    let seg_kv = segment_prefill_sdpa(
        &q,
        &k,
        &v,
        &segs,
        7,
        &SdpaParams {
            key_valid: Some(&kv),
            scale,
            q_chunk: 0,
        },
    )?;
    let mask_kv = dense_block_causal_mask(&sample_ids(), Some(&kv), &q_all, 11)?;
    let dense_kv = sdpa_masked(
        &q,
        &k,
        &v,
        Some(&mask_kv),
        &SdpaParams {
            key_valid: None,
            scale,
            q_chunk: 0,
        },
    )?;
    let d2 = max_abs_diff(&seg_kv, &dense_kv)?;
    assert!(d2 < 1e-4, "segment vs dense key_valid diff {d2}");

    let dc = max_abs_diff(
        &dense_out,
        &sdpa_masked(
            &q,
            &k,
            &v,
            Some(&mask),
            &SdpaParams {
                key_valid: None,
                scale,
                q_chunk: 2,
            },
        )?,
    )?;
    assert!(dc < 1e-5, "dense q_chunk diff {dc}");
    let sc = max_abs_diff(
        &seg_out,
        &segment_prefill_sdpa(
            &q,
            &k,
            &v,
            &segs,
            7,
            &SdpaParams {
                key_valid: None,
                scale,
                q_chunk: 2,
            },
        )?,
    )?;
    assert!(sc < 1e-5, "segment q_chunk diff {sc}");

    let tail_pert = v.narrow(2usize, 10, 1)?.affine(1.0, 25.0)?;
    let head_part = v.narrow(2usize, 0, 10)?;
    let v_pert = Tensor::cat(&[&head_part, &tail_pert], 2usize)?;
    let dense_pert = sdpa_masked(
        &q,
        &k,
        &v_pert,
        Some(&mask),
        &SdpaParams {
            key_valid: None,
            scale,
            q_chunk: 0,
        },
    )?;
    let ctrl = max_abs_diff(
        &dense_out.narrow(2usize, 0, 1)?,
        &dense_pert.narrow(2usize, 0, 1)?,
    )?;
    assert!(ctrl < 1e-5, "query 0 leaked forbidden future value: {ctrl}");
    Ok(())
}

#[test]
fn dit_modulation_and_norm_helpers_exact_and_direction_pinned() -> Result<()> {
    let params = Tensor::from_vec(
        vec![10.0f32, 20.0, 90.0, 99.0],
        (2usize, 2usize),
        &Device::Cpu,
    )?;
    let sel = select_modulation_rows(&params, Some(&[true, false, true]))?;
    assert_eq!(
        sel.flatten_all()?.to_vec1::<f32>()?,
        vec![10.0, 20.0, 90.0, 99.0, 10.0, 20.0]
    );
    assert_eq!(select_modulation_rows(&params, None)?.dims(), &[1, 2]);

    let x = Tensor::from_vec(
        vec![2.0f32, 4.0, 2.0, 4.0, 2.0, 4.0],
        (3usize, 2usize),
        &Device::Cpu,
    )?;
    let moded = modulate_scale(&x, &params, Some(&[true, false, true]))?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(moded, vec![22.0, 84.0, 182.0, 400.0, 22.0, 84.0]);

    let lx = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1usize, 4usize), &Device::Cpu)?;
    let ln = layer_norm_no_affine(&lx, 0.0)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let denom = (1.25f32).sqrt();
    for (g, e) in ln.iter().zip([1.0f32, 2.0, 3.0, 4.0].iter()) {
        assert!((g - (e - 2.5) / denom).abs() < 1e-5);
    }

    let rx = Tensor::from_vec(vec![3.0f32, 4.0], (1usize, 2usize), &Device::Cpu)?;
    let zero_w = Tensor::zeros(2, DType::F32, &Device::Cpu)?;
    let std_zero = weighted_rms_norm(&rx, &zero_w, 0.0)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(std_zero.iter().all(|&v| v.abs() < 1e-6));
    let zc = zero_center_rms_norm(&rx, &zero_w, 0.0)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let rms = (12.5f32).sqrt();
    assert!((zc[0] - 3.0 / rms).abs() < 1e-5 && (zc[1] - 4.0 / rms).abs() < 1e-5);
    Ok(())
}
