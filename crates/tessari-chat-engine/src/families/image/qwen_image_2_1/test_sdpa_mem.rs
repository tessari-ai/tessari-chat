//! Memory-bounded SDPA equivalence and false-mask preservation tests (CPU deterministic).

use super::kv_cache::PrefixSegment;
use super::sdpa::{sdpa_masked, segment_prefill_sdpa, SdpaParams};
use super::test_support::{det_tensor, max_abs_diff};
use crate::error::Result;
use candle_core::Device;

fn params(q_chunk: usize) -> SdpaParams<'static> {
    SdpaParams {
        key_valid: None,
        scale: 0.177,
        q_chunk,
    }
}

#[test]
fn sdpa_all_true_mask_matches_none_and_query_chunks() -> Result<()> {
    let dev = Device::Cpu;
    let q = det_tensor(&[1, 4, 150, 32], 7, 0.4)?.to_device(&dev)?;
    let k = det_tensor(&[1, 4, 170, 32], 11, 0.4)?.to_device(&dev)?;
    let v = det_tensor(&[1, 4, 170, 32], 13, 0.4)?.to_device(&dev)?;

    let base = sdpa_masked(&q, &k, &v, None, &params(0))?;
    let all_true = vec![true; 150usize * 170usize];
    let with_true = sdpa_masked(&q, &k, &v, Some(&all_true), &params(0))?;
    assert_eq!(
        max_abs_diff(&base, &with_true)?,
        0.0,
        "all-true additive zero mask must be bit-identical to no mask"
    );

    for qc in [64usize, 7usize, 149usize] {
        let chunked = sdpa_masked(&q, &k, &v, None, &params(qc))?;
        assert!(
            max_abs_diff(&base, &chunked)? < 1e-5,
            "chunk {qc} diff too large"
        );
        let chunked_true = sdpa_masked(&q, &k, &v, Some(&all_true), &params(qc))?;
        assert!(
            max_abs_diff(&base, &chunked_true)? < 1e-5,
            "chunk {qc} with all-true mask diff too large"
        );
    }

    // Segment prefill: key_valid None and all-true key_valid must match (target queries all keys valid).
    let segs = vec![
        PrefixSegment {
            start: 0,
            end: 5,
            is_text: true,
        },
        PrefixSegment {
            start: 5,
            end: 12,
            is_text: false,
        },
    ];
    let sq = det_tensor(&[1, 2, 40, 16], 17, 0.4)?.to_device(&dev)?;
    let sk = det_tensor(&[1, 2, 40, 16], 19, 0.4)?.to_device(&dev)?;
    let sv = det_tensor(&[1, 2, 40, 16], 23, 0.4)?.to_device(&dev)?;
    let sp_none = SdpaParams {
        key_valid: None,
        scale: 0.25,
        q_chunk: 9,
    };
    let kv_true = vec![true; 40usize];
    let sp_kv_true = SdpaParams {
        key_valid: Some(&kv_true),
        scale: 0.25,
        q_chunk: 9,
    };
    let o1 = segment_prefill_sdpa(&sq, &sk, &sv, &segs, 12, &sp_none)?;
    let o2 = segment_prefill_sdpa(&sq, &sk, &sv, &segs, 12, &sp_kv_true)?;
    assert!(
        max_abs_diff(&o1, &o2)? < 1e-5,
        "all-true key_valid must equal None key_valid"
    );
    Ok(())
}

#[test]
fn sdpa_false_mask_still_enforced_with_query_chunks() -> Result<()> {
    let dev = Device::Cpu;
    let q = det_tensor(&[1, 3, 33, 16], 31, 0.5)?.to_device(&dev)?;
    let k = det_tensor(&[1, 3, 37, 16], 37, 0.5)?.to_device(&dev)?;
    let v = det_tensor(&[1, 3, 37, 16], 41, 0.5)?.to_device(&dev)?;

    let mut mask = Vec::with_capacity(33usize * 37usize);
    let mut expected_rows = Vec::with_capacity(33usize);
    for r in 0usize..33usize {
        let target_c = (r * 3) % 37;
        for c in 0usize..37usize {
            mask.push(c == target_c);
        }
        expected_rows.push(v.narrow(2usize, target_c, 1usize)?.contiguous()?);
    }
    let expected_refs: Vec<&candle_core::Tensor> = expected_rows.iter().collect();
    let expected = candle_core::Tensor::cat(&expected_refs, 2usize)?;
    assert_eq!(expected.dims(), &[1usize, 3, 33, 16]);

    let masked_full = sdpa_masked(&q, &k, &v, Some(&mask), &params(0))?;
    let masked_chunk = sdpa_masked(&q, &k, &v, Some(&mask), &params(8))?;
    assert!(
        max_abs_diff(&masked_full, &expected)? < 1e-4,
        "one-hot masked output must equal exact v target columns"
    );
    assert!(
        max_abs_diff(&masked_chunk, &expected)? < 1e-4,
        "chunked one-hot masked output must equal exact v target columns"
    );

    let unmasked = sdpa_masked(&q, &k, &v, None, &params(0))?;
    let diff_vs_expected = max_abs_diff(&expected, &unmasked)?;
    assert!(
        diff_vs_expected > 0.2,
        "control oracle non-vacuous: expected vs unmasked diff {diff_vs_expected} must exceed 0.2"
    );
    Ok(())
}
