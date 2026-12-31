//! Exact `position_ids` and mRoPE interleaved cos/sin golden parity with HF transformers 5.2.

use candle_core::Device;
use serde::Deserialize;

use super::position::mrope_pair_axis;
use super::{compute_mrope_position_ids, text_rope_cos_sin};
use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct PosCase {
    case_index: usize,
    position_ids: Vec<Vec<i64>>,
    sample_pos_count: usize,
    hf_cos_half: Vec<Vec<f32>>,
    hf_sin_half: Vec<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct CaseIds {
    input_ids: Vec<u32>,
    image_grid_thw: Vec<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct PosFixtures {
    rotary_theta: f64,
    mrope_section: Vec<usize>,
    attention_scaling: f64,
    cases: Vec<CaseIds>,
    rope_golden_cases: Vec<PosCase>,
}

#[test]
fn te_mrope_pair_axis_counts_24_20_20() -> Result<()> {
    let section = [24usize, 20, 20];
    let mut counts = [0usize; 3];
    for k in 0..64 {
        let a = mrope_pair_axis(k, section);
        assert!(a < 3);
        counts[a] += 1;
    }
    assert_eq!(
        counts,
        [24, 20, 20],
        "mrope T/H/W pair counts must be 24/20/20"
    );
    Ok(())
}

#[test]
fn te_position_ids_exact_and_mrope_cos_sin_match_hf() -> Result<()> {
    let fx: PosFixtures = serde_json::from_str(include_str!("fixtures/processor_fixtures.json"))
        .map_err(|e| Error::validation(format!("parse position fixture: {e}")))?;
    assert_eq!(fx.rope_golden_cases.len(), 4);
    let section: [usize; 3] = fx
        .mrope_section
        .clone()
        .try_into()
        .map_err(|_| Error::validation("mrope_section must have 3 elements"))?;

    for g in &fx.rope_golden_cases {
        let c = &fx.cases[g.case_index];
        let grids: Vec<[u32; 3]> = c
            .image_grid_thw
            .iter()
            .map(|row| {
                let a: [u32; 3] = row
                    .clone()
                    .try_into()
                    .map_err(|_| Error::validation("grid len"))?;
                Ok(a)
            })
            .collect::<Result<Vec<_>>>()?;
        let pos = compute_mrope_position_ids(&c.input_ids, &grids)?;
        assert_eq!(pos.len(), 3, "3 position axes");
        for axis in 0..3 {
            assert_eq!(
                pos[axis], g.position_ids[axis],
                "position_ids axis {axis} mismatch for case {}",
                g.case_index
            );
        }

        let seq = c.input_ids.len();
        let (cos, sin) = text_rope_cos_sin(
            &pos,
            seq,
            128,
            fx.rotary_theta,
            section,
            fx.attention_scaling,
            &Device::Cpu,
        )?;
        assert_eq!(
            cos.dims().last().copied(),
            Some(64),
            "cos last dim D/2 = 64"
        );
        let cos_rows: Vec<Vec<f32>> = cos
            .reshape((seq, 64))?
            .narrow(0usize, 0, g.sample_pos_count)?
            .to_vec2::<f32>()?;
        let sin_rows: Vec<Vec<f32>> = sin
            .reshape((seq, 64))?
            .narrow(0usize, 0, g.sample_pos_count)?
            .to_vec2::<f32>()?;
        for r in 0..g.sample_pos_count {
            for k in 0..64 {
                let dc = (f64::from(cos_rows[r][k]) - f64::from(g.hf_cos_half[r][k])).abs();
                let ds = (f64::from(sin_rows[r][k]) - f64::from(g.hf_sin_half[r][k])).abs();
                assert!(
                    dc < 1e-5 && ds < 1e-5,
                    "mrope cos/sin diff case {} pos {r} k {k}: dc={dc} ds={ds}",
                    g.case_index
                );
            }
        }
    }
    Ok(())
}
