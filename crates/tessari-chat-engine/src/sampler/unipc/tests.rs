//! UniPC solver parity against reference bh1/bh2 formulas with control arm.

use std::cell::Cell;

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::{UniPcConfig, UniPcSampler, UniPcVariant};
use crate::cancel::CancelToken;
use crate::error::Result;

#[derive(Deserialize)]
struct UniPcFile {
    cases: Vec<UniPcCase>,
}
#[derive(Deserialize)]
struct UniPcCase {
    name: String,
    variant: String,
    shape: Vec<usize>,
    sigmas: Vec<f64>,
    noise: Vec<f64>,
    calls: Vec<UniPcCall>,
    final_x: Vec<f64>,
}
#[derive(Deserialize)]
struct UniPcCall {
    input: Vec<f64>,
    sigma: f64,
    denoised: Vec<f64>,
}

fn f32_vec(vs: &[f64]) -> Vec<f32> {
    vs.iter()
        .map(|&v| num_traits::ToPrimitive::to_f32(&v).expect("f32 val"))
        .collect()
}

#[test]
fn unipc_comfy_fixture_replay_matches_step_by_step_inputs_and_final() {
    let file: UniPcFile =
        serde_json::from_str(include_str!("../fixtures/unipc_ref.json")).expect("unipc json");
    assert_eq!(
        file.cases.len(),
        4,
        "expected 4 reference cases (bh1/bh2 normal/simple)"
    );
    let dev = Device::Cpu;
    for c in &file.cases {
        let variant = match c.variant.as_str() {
            "bh1" => UniPcVariant::Bh1,
            "bh2" => UniPcVariant::Bh2,
            other => panic!("unknown variant {other}"),
        };
        let sampler = UniPcSampler::new(UniPcConfig {
            order: 3,
            variant,
            lower_order_final: true,
            final_sigma_eps: 0.001,
        })
        .expect("UniPcSampler::new valid config");

        let noise = Tensor::from_vec(
            f32_vec(&c.noise),
            candle_core::Shape::from(c.shape.clone()),
            &dev,
        )
        .expect("noise");
        let call_idx = Cell::new(0usize);
        let mut model = |input: &Tensor, sigma: f64| -> Result<Tensor> {
            let idx = call_idx.get();
            assert!(
                idx < c.calls.len(),
                "{}: too many model calls ({idx})",
                c.name
            );
            let expected = &c.calls[idx];
            assert!(
                (sigma - expected.sigma).abs() < 1e-5,
                "{}: sigma mismatch at call {idx}: {sigma} vs {}",
                c.name,
                expected.sigma
            );
            let in_vals = input.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(
                in_vals.len(),
                expected.input.len(),
                "{}: input len at call {idx}",
                c.name
            );
            for (a, b) in in_vals.iter().zip(expected.input.iter()) {
                assert!(
                    (f64::from(*a) - b).abs() < 1e-4,
                    "{}: input mismatch at call {idx}: {a} vs {b}",
                    c.name
                );
            }
            call_idx.set(idx + 1);
            Ok(Tensor::from_vec(
                f32_vec(&expected.denoised),
                input.shape().clone(),
                input.device(),
            )?)
        };
        let res = sampler.sample(
            &noise,
            &c.sigmas,
            &mut model,
            &CancelToken::new(),
            &mut |_| {},
        );
        assert!(res.is_ok(), "{}: unipc sample failed: {res:?}", c.name);
        assert_eq!(
            call_idx.get(),
            c.calls.len(),
            "{}: total model call count mismatch",
            c.name
        );
        let out_v: Vec<f64> = res
            .expect("out")
            .flatten_all()
            .expect("fl")
            .to_vec1::<f32>()
            .expect("v")
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let max_d = out_v
            .iter()
            .zip(c.final_x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_d < 1e-4,
            "{}: final sample max diff {max_d} >= 1e-4",
            c.name
        );
        println!(
            "UNIPC PARITY OK {} max_abs_diff={max_d} model_calls={}",
            c.name,
            call_idx.get()
        );
    }
}

#[test]
fn unipc_control_arm_perturbation_and_determinism() {
    let dev = Device::Cpu;
    let sigmas = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0];
    let noise = Tensor::from_vec(vec![0.5f32, -0.3, 0.2, 0.7], 4, &dev).expect("noise");
    let sampler = UniPcSampler::new(UniPcConfig {
        order: 2,
        variant: UniPcVariant::Bh2,
        lower_order_final: true,
        final_sigma_eps: 0.001,
    })
    .expect("sampler new valid");

    let closed_model =
        |x: &Tensor, s: f64| -> Result<Tensor> { Ok(x.affine(0.6 - 0.1 * s, 0.15 * s)?) };
    let mut m1 = closed_model;
    let base = sampler
        .sample(&noise, &sigmas, &mut m1, &CancelToken::new(), &mut |_| {})
        .expect("base run");
    let mut m2 = closed_model;
    let repeat = sampler
        .sample(&noise, &sigmas, &mut m2, &CancelToken::new(), &mut |_| {})
        .expect("repeat run");
    let b_vec = base.flatten_all().expect("fl").to_vec1::<f32>().expect("v");
    let r_vec = repeat
        .flatten_all()
        .expect("fl")
        .to_vec1::<f32>()
        .expect("v");
    assert!(
        b_vec.iter().zip(&r_vec).all(|(a, b)| (a - b).abs() < 1e-6),
        "deterministic repeat differs"
    );

    let counter = Cell::new(0usize);
    let mut m_pert = |x: &Tensor, s: f64| -> Result<Tensor> {
        let idx = counter.get();
        counter.set(idx + 1);
        let out = x.affine(0.6 - 0.1 * s, 0.15 * s)?;
        if idx == 0 {
            Ok(out.affine(1.0, 1.0)?)
        } else {
            Ok(out)
        }
    };
    let pert = sampler
        .sample(
            &noise,
            &sigmas,
            &mut m_pert,
            &CancelToken::new(),
            &mut |_| {},
        )
        .expect("pert run");
    let p_vec = pert.flatten_all().expect("fl").to_vec1::<f32>().expect("v");
    let max_diff = b_vec
        .iter()
        .zip(p_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Unperturbed diff is 0.0; contractive model response to +1.0 at call 0 measured ~0.0187 -> threshold 0.01.
    assert!(
        max_diff > 0.01,
        "control arm failed: perturbing step 0 model output barely changed final ({max_diff})"
    );
}
