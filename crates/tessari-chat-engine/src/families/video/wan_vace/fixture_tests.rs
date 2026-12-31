//! VACE UniPC schedule and 8 full-loop fixture replay tests.

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::config::{vace_normal_sigmas, vace_unipc_config_for_steps};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::sampler::{UniPcConfig, UniPcSampler, UniPcVariant};

#[test]
fn vace_unipc_config_order_clamp_and_sigmas_shift3() -> Result<()> {
    assert_eq!(vace_unipc_config_for_steps(2)?.order, 2);
    assert_eq!(vace_unipc_config_for_steps(3)?.order, 3);
    assert_eq!(vace_unipc_config_for_steps(4)?.order, 3);
    assert_eq!(vace_unipc_config_for_steps(16)?.order, 3);
    assert!(vace_unipc_config_for_steps(0).is_err());
    let sig = vace_normal_sigmas(4, 3.0)?;
    assert_eq!(sig.len(), 5);
    assert_eq!(sig.last().copied(), Some(0.0));
    Ok(())
}

#[derive(Deserialize)]
struct LoopFile {
    cases: Vec<LoopCase>,
}
#[derive(Deserialize)]
struct LoopCase {
    name: String,
    variant: String,
    order: usize,
    shape: Vec<usize>,
    sigmas: Vec<f64>,
    noise: Vec<f64>,
    calls: Vec<LoopCall>,
    final_x: Vec<f64>,
}
#[derive(Deserialize)]
struct LoopCall {
    input: Vec<f64>,
    sigma: f64,
    denoised: Vec<f64>,
}

#[test]
fn vace_uni_pc_normal_shift3_8_full_loop_cases_under_1e5() -> Result<()> {
    let file: LoopFile = serde_json::from_str(include_str!("fixtures/unipc_vace_loop_ref.json"))
        .map_err(|e| Error::validation(format!("loop fixture parse: {e}")))?;
    assert_eq!(file.cases.len(), 8);
    let dev = Device::Cpu;
    let mut worst = 0.0f64;
    for c in &file.cases {
        let steps = c
            .sigmas
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::validation("empty sigmas"))?;
        let our_sig = vace_normal_sigmas(steps, 3.0)?;
        assert_eq!(our_sig.len(), c.sigmas.len(), "{} sigmas len", c.name);
        for (a, b) in our_sig.iter().zip(c.sigmas.iter()) {
            assert!((a - b).abs() < 1e-5, "{} sigma mismatch {a} vs {b}", c.name);
        }
        let variant = match c.variant.as_str() {
            "bh1" => UniPcVariant::Bh1,
            "bh2" => UniPcVariant::Bh2,
            other => return Err(Error::validation(format!("unknown variant {other}"))),
        };
        let sampler = UniPcSampler::new(UniPcConfig {
            order: c.order,
            variant,
            ..UniPcConfig::default()
        })?;
        let f32s: Vec<f32> = c
            .noise
            .iter()
            .map(|&v| num_traits::ToPrimitive::to_f32(&v).unwrap_or(0.0f32))
            .collect();
        let noise = Tensor::from_vec(f32s, candle_core::Shape::from(c.shape.clone()), &dev)?;
        let mut call_idx = 0usize;
        let mut model = |input: &Tensor, sigma: f64| -> Result<Tensor> {
            let expected = c
                .calls
                .get(call_idx)
                .ok_or_else(|| Error::validation(format!("{}: extra model call", c.name)))?;
            assert!(
                (sigma - expected.sigma).abs() < 1e-4,
                "{} sigma at {call_idx}",
                c.name
            );
            let in_vals = input.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(in_vals.len(), expected.input.len());
            for (iv, ev) in in_vals.iter().zip(expected.input.iter()) {
                assert!(
                    (f64::from(*iv) - ev).abs() < 1e-3,
                    "{} input mismatch at {call_idx}",
                    c.name
                );
            }
            call_idx += 1;
            let den: Vec<f32> = expected
                .denoised
                .iter()
                .map(|&v| num_traits::ToPrimitive::to_f32(&v).unwrap_or(0.0f32))
                .collect();
            Ok(Tensor::from_vec(
                den,
                input.shape().clone(),
                input.device(),
            )?)
        };
        let out = sampler.sample(
            &noise,
            &c.sigmas,
            &mut model,
            &CancelToken::new(),
            &mut |_| {},
        )?;
        assert_eq!(call_idx, c.calls.len());
        let out_v = out.flatten_all()?.to_vec1::<f32>()?;
        for (a, b) in c.final_x.iter().zip(out_v.iter()) {
            worst = worst.max((a - f64::from(*b)).abs());
        }
        assert!((out_v[0] - 0.0).is_finite(), "{} output not finite", c.name);
    }
    println!(
        "VACE_UNI_PC_8LOOP cases={} final_x max_abs_err={worst:.3e}",
        file.cases.len()
    );
    assert!(worst < 1e-5, "8 full-loop max_abs_err {worst} >= 1e-5");
    Ok(())
}
