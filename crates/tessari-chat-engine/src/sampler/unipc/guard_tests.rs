//! UniPC cancellation and config refusal guard tests.

use super::{UniPcConfig, UniPcSampler};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use candle_core::{Device, Tensor};
use std::cell::Cell;

#[test]
fn unipc_cancellation_and_config_refusals() {
    assert!(matches!(
        UniPcSampler::new(UniPcConfig {
            order: 0,
            ..UniPcConfig::default()
        }),
        Err(Error::Validation { .. })
    ));
    if let Err(e) = UniPcSampler::new(UniPcConfig {
        order: 0,
        ..UniPcConfig::default()
    }) {
        assert!(
            format!("{e}").contains("order"),
            "order refusal reason: {e}"
        );
    }

    let sampler = UniPcSampler::new(UniPcConfig {
        order: 3,
        ..UniPcConfig::default()
    });
    assert!(
        sampler.is_ok(),
        "valid order 3 config must succeed: {sampler:?}"
    );
    let sampler = sampler.expect("s");
    let noise = Tensor::ones(4, candle_core::DType::F32, &Device::Cpu).expect("noise");

    // steps (2) < order (3) refused with steps/order reason in Validation variant
    let short_sig = [1.0, 0.5, 0.0];
    match sampler.sample(
        &noise,
        &short_sig,
        &mut |x: &Tensor, _s| Ok(x.clone()),
        &CancelToken::new(),
        &mut |_| {},
    ) {
        Err(Error::Validation { message }) => assert!(
            message.contains("steps") || message.contains("order"),
            "reason: {message}"
        ),
        other => panic!("expected steps/order refusal, got {other:?}"),
    }

    // Pre-cancelled -> zero model calls, Err(Cancelled)
    let tok = CancelToken::new();
    tok.cancel();
    let calls = Cell::new(0usize);
    let mut m = |x: &Tensor, _s: f64| -> Result<Tensor> {
        calls.set(calls.get() + 1);
        Ok(x.clone())
    };
    let sigmas = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0];
    let r = sampler.sample(&noise, &sigmas, &mut m, &tok, &mut |_| {});
    assert!(
        matches!(r, Err(Error::Cancelled)),
        "expected pre-cancel Cancelled, got {r:?}"
    );
    assert_eq!(calls.get(), 0, "model called after pre-cancel");

    // Cancel triggered after 3 outer progress callbacks -> returns Cancelled and stops promptly
    let tok2 = CancelToken::new();
    let tok2_cb = tok2.clone();
    let prog_count = Cell::new(0usize);
    let mut prog = |_p: crate::sampler::StepProgress| {
        prog_count.set(prog_count.get() + 1);
        if prog_count.get() == 3 {
            tok2_cb.cancel();
        }
    };
    let r2 = sampler.sample(&noise, &sigmas, &mut m, &tok2, &mut prog);
    assert!(
        matches!(r2, Err(Error::Cancelled)),
        "expected mid-cancel Cancelled, got {r2:?}"
    );
    assert!(
        prog_count.get() <= 4,
        "progress ran too long after cancel: {}",
        prog_count.get()
    );
}
