//! Prefix KV cache equivalence against full recompute and perturbation control arms.

use candle_core::{Device, Tensor};

use super::test_support::{make_input, max_abs_diff, tiny_config, tiny_run_inputs, tiny_weights};
use super::{KvCacheMode, PrefixKvCache, Qwen21DiT};
use crate::error::{Error, Result};

#[test]
fn dit_prefix_kv_cache_matches_full_recompute_with_perturbation_arms() -> Result<()> {
    let cfg = tiny_config();
    let weights = tiny_weights(&cfg)?;
    let dit = Qwen21DiT::load_from_tensor_map(cfg, &weights, None, &Device::Cpu)?;
    assert_eq!(dit.expected_key_count(), 27);

    let (latents, context, img_mask, shapes) = tiny_run_inputs()?;
    let cond_rows = 4usize; // first cond (1,2,2) block stays fixed across denoising steps like ref images
    let target_rows = 8usize;
    let make_step_lat = |ts: f32| -> candle_core::Result<Tensor> {
        let head = latents.narrow(0usize, 0, cond_rows)?;
        let tail = latents
            .narrow(0usize, cond_rows, target_rows)?
            .affine(1.0, 0.03 * f64::from(ts))?;
        Tensor::cat(&[&head, &tail], 0usize)
    };

    let mut cache = PrefixKvCache::new(2);
    for (step, ts) in [0.9f32, 0.6, 0.3].iter().enumerate() {
        let lat_s = make_step_lat(*ts).map_err(Error::from)?;
        let mode = if step == 0 {
            KvCacheMode::Extract
        } else {
            KvCacheMode::Cached
        };
        let mut inp = make_input(
            &lat_s,
            &context,
            *ts,
            &img_mask,
            &shapes,
            Some(&mut cache),
            mode,
        );
        let got = dit.forward(&mut inp)?;
        let mut full_in = make_input(
            &lat_s,
            &context,
            *ts,
            &img_mask,
            &shapes,
            None,
            KvCacheMode::None,
        );
        let full_step = dit.forward(&mut full_in)?;
        let d = max_abs_diff(&got, &full_step)?;
        assert!(
            d < 1e-4,
            "KV cache step {step} ({mode:?}) diff vs full {d} >= 1e-4"
        );
        assert_eq!(got.dims(), &[1usize, 8usize, 4usize]);
    }
    assert_eq!(cache.populated_count(), 2);

    // Perturb the prompt token embedding vector (row 0 across all features) by +0.5.
    let row0_p = context.narrow(0usize, 0, 1)?.affine(1.0, 0.5)?;
    let ctx_rest = context.narrow(0usize, 1, context.dims()[0] - 1)?;
    let ctx_pert = Tensor::cat(&[&row0_p, &ctx_rest], 0usize)?.contiguous()?;
    let mut inp_p = make_input(
        &latents,
        &ctx_pert,
        0.9,
        &img_mask,
        &shapes,
        None,
        KvCacheMode::None,
    );
    let full_pert = dit.forward(&mut inp_p)?;
    let mut in_base = make_input(
        &latents,
        &context,
        0.9,
        &img_mask,
        &shapes,
        None,
        KvCacheMode::None,
    );
    let full_base = dit.forward(&mut in_base)?;
    let ps = max_abs_diff(&full_base, &full_pert)?;
    assert!(
        ps > 1e-3,
        "prompt +0.5 changed full output by only {ps} (<=1e-3)"
    );

    let mut c_cache = PrefixKvCache::new(2);
    {
        let mut e = make_input(
            &latents,
            &context,
            0.9,
            &img_mask,
            &shapes,
            Some(&mut c_cache),
            KvCacheMode::Extract,
        );
        dit.forward(&mut e)?;
    }
    let mut c1 = make_input(
        &latents,
        &context,
        0.5,
        &img_mask,
        &shapes,
        Some(&mut c_cache),
        KvCacheMode::Cached,
    );
    let c_orig = dit.forward(&mut c1)?;
    let mut c2 = make_input(
        &latents,
        &ctx_pert,
        0.5,
        &img_mask,
        &shapes,
        Some(&mut c_cache),
        KvCacheMode::Cached,
    );
    let c_ctx_changed = dit.forward(&mut c2)?;
    assert!(
        max_abs_diff(&c_orig, &c_ctx_changed)? < 1e-6,
        "Cached decode must ignore context changes"
    );
    Ok(())
}
