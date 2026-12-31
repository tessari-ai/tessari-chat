//! External UniPC `uni_p` predictor vector fixture parity tests (`<1e-5`).

use candle_core::{Device, Tensor};
use serde::Deserialize;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};

use super::step::{bh_update, BhContext};
use super::{UniPcConfig, UniPcVariant};

#[derive(Deserialize)]
struct PointFile {
    points: Vec<PointRow>,
}

#[derive(Deserialize)]
struct PointRow {
    variant: String,
    order: usize,
    shape: Vec<usize>,
    x: Vec<f64>,
    model_prev: Vec<Vec<f64>>,
    t_prev: Vec<f64>,
    t_target: f64,
    expected_pred_x: Vec<f64>,
}

fn to_f32_vec(vals: &[f64]) -> Result<Vec<f32>> {
    vals.iter()
        .map(|v| {
            num_traits::ToPrimitive::to_f32(v)
                .ok_or_else(|| Error::validation("f64 to f32 conversion failed"))
        })
        .collect()
}

fn max_abs_f64(a: &[f64], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - f64::from(*y)).abs())
        .fold(0.0f64, f64::max)
}

fn run_subset(variant_filter: &str, expected_count: usize) -> Result<f64> {
    let file: PointFile = serde_json::from_str(include_str!(
        "../../families/video/wan_vace/fixtures/unipc_diffusers_ref.json"
    ))
    .map_err(|e| Error::validation(format!("fixture json parse failed: {e}")))?;
    assert_eq!(file.points.len(), 22, "22 total fixture points expected");
    let subset: Vec<&PointRow> = file
        .points
        .iter()
        .filter(|p| p.variant == variant_filter)
        .collect();
    assert_eq!(
        subset.len(),
        expected_count,
        "subset count for {variant_filter}"
    );
    let dev = Device::Cpu;
    let mut worst = 0.0f64;
    for (idx, p) in subset.iter().enumerate() {
        let variant = match p.variant.as_str() {
            "bh1" => UniPcVariant::Bh1,
            "bh2" => UniPcVariant::Bh2,
            other => return Err(Error::validation(format!("unknown UniPC variant {other}"))),
        };
        let cfg = UniPcConfig {
            order: 3,
            variant,
            lower_order_final: true,
            final_sigma_eps: 0.001,
        };
        let x = Tensor::from_vec(
            to_f32_vec(&p.x)?,
            candle_core::Shape::from(p.shape.clone()),
            &dev,
        )?;
        let mut model_prev = Vec::with_capacity(p.model_prev.len());
        for mp in &p.model_prev {
            model_prev.push(Tensor::from_vec(
                to_f32_vec(mp)?,
                candle_core::Shape::from(p.shape.clone()),
                &dev,
            )?);
        }
        let t_prev = to_f32_vec(&p.t_prev)?;
        let t_target = num_traits::ToPrimitive::to_f32(&p.t_target)
            .ok_or_else(|| Error::validation("t_target conversion failed"))?;
        let ctx = BhContext {
            cfg: &cfg,
            model_prev: &model_prev,
            t_prev: &t_prev,
            t_target,
            order: p.order,
            use_corrector: false,
        };
        let mut model_must_not_run = |_inp: &Tensor, _s: f64| -> Result<Tensor> {
            Err(Error::validation(
                "uni_p predictor with use_corrector=false must not call model",
            ))
        };
        let (pred, corr) = bh_update(&x, &ctx, &mut model_must_not_run, &CancelToken::new())?;
        assert!(
            corr.is_none(),
            "point {idx}: predictor returned corrector model output"
        );
        let pred_v = pred.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(pred_v.len(), p.expected_pred_x.len());
        let err = max_abs_f64(&p.expected_pred_x, &pred_v);
        worst = worst.max(err);
        assert!(
            err < 1e-5,
            "uni_p fixture point {idx} ({}) max_abs_err {err} >= 1e-5",
            p.variant
        );
    }
    Ok(worst)
}

#[test]
fn vace_uni_pc_fixture_bh1_points_under_1e5() -> Result<()> {
    let worst = run_subset("bh1", 11)?;
    println!("VACE_UNI_PC_BH1 points=11 max_abs_err={worst:.3e} bound=1e-5");
    assert!(worst < 1e-5, "bh1 subset max_abs_err {worst} >= 1e-5");
    Ok(())
}

#[test]
fn vace_uni_pc_fixture_bh2_points_under_1e5() -> Result<()> {
    let worst = run_subset("bh2", 11)?;
    println!("VACE_UNI_PC_BH2 points=11 max_abs_err={worst:.3e} bound=1e-5");
    assert!(worst < 1e-5, "bh2 subset max_abs_err {worst} >= 1e-5");
    Ok(())
}
