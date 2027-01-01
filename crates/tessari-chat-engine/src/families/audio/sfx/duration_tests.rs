//! Cluster SFX-A tests: duration_sec contract, SFX config parsing and latent shape math.

use serde_json::json;

use crate::contract::SfxParams;
use crate::error::Error;
use crate::job::SeedSpec;

use super::config::{StableAudioConfig, T5GemmaConfig};
use super::request::SfxRequest;
use super::sampler::{plan_latent_shape, postprocess_audio};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn is_val<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

fn sa_smoke_test_cfg() -> Res<StableAudioConfig> {
    Ok(StableAudioConfig::from_json_bytes(include_bytes!(
        "fixtures/model_config.json"
    ))?)
}

fn params_with(dur: f64, steps: u32) -> SfxParams {
    SfxParams {
        prompt: "electronic chime".to_string(),
        negative_prompt: None,
        duration_sec: dur,
        steps,
        seed: SeedSpec::Fixed(42),
    }
}

#[test]
fn duration_sfx_params_missing_field_and_forward_exact() -> Res<()> {
    let missing = serde_json::from_value::<SfxParams>(json!({
        "prompt": "soft chime",
        "steps": 8,
        "seed": "Random"
    }));
    assert!(
        missing.is_err(),
        "missing duration_sec must fail serde deserialization"
    );
    let msg = format!("{:?}", missing.err());
    assert!(
        msg.contains("duration_sec"),
        "error message must name duration_sec: {msg}"
    );

    for d in [5.0f64, 10.0, 7.5] {
        let p = params_with(d, 8);
        assert!(p.validate().is_ok());
        let req = SfxRequest::from_params(&p);
        assert_eq!(
            req.duration_sec, d,
            "from_params must forward duration_sec verbatim"
        );
        assert_ne!(req.duration_sec, 120.0);
    }
    Ok(())
}

#[test]
fn duration_sfx_params_bounds_and_default_five_seconds() -> Res<()> {
    for bad in [0.0f64, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            params_with(bad, 8).validate().is_err(),
            "duration {bad} must be rejected"
        );
    }
    assert!(params_with(5.0, 0).validate().is_err(), "steps=0 rejected");
    assert!(params_with(5.0, 8).validate().is_ok());

    let d = SfxRequest::default_for_prompt("bright chime");
    assert_eq!(d.prompt, "bright chime");
    assert_eq!(
        d.duration_sec, 5.0,
        "default_for_prompt duration must be 5.0"
    );
    assert_ne!(d.duration_sec, 120.0);
    assert_eq!(d.steps, 8);
    assert!((d.duration_padding_seconds - 6.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn duration_config_real_model_and_t5_exact_dims() -> Res<()> {
    let c = sa_smoke_test_cfg()?;
    c.validate()?;
    assert_eq!(c.sample_size, 5292032);
    assert_eq!(c.sample_rate, 44100);
    assert_eq!(c.audio_channels, 2);
    assert_eq!(c.io_channels, 256);
    assert_eq!(c.latent_dim, 256);
    assert_eq!(c.downsampling_ratio, 4096);
    assert_eq!(c.patch_size, 256);
    assert_eq!(c.pretransform_encoder_chunk_size, 32);
    assert_eq!(c.pretransform_encoder_stride, 16);
    assert_eq!(c.latent_align, 2);
    assert_eq!(c.embed_dim, 1024);
    assert_eq!(c.depth, 20);
    assert_eq!(c.num_heads, 16);
    assert_eq!(c.head_dim, 64);
    assert_eq!(c.cond_dim, 768);
    assert_eq!(c.cond_token_dim, 768);
    assert_eq!(c.global_cond_dim, 768);
    assert_eq!(c.local_add_cond_dim, 257);
    assert_eq!(c.num_memory_tokens, 64);
    assert!(!c.differential_attention);
    assert!(!c.medium_architecture);
    assert!(c.same_chunk_midpoint_shift);
    assert!((c.same_decoder_mask_noise - 0.01).abs() < 1e-6);
    assert!(c.same_differential);
    assert!(c.same_decoder_conv_mapping);
    assert_eq!(c.prompt_max_length, 256);
    assert!((c.seconds_min - 0.0).abs() < 1e-12);
    assert!((c.seconds_max - 384.0).abs() < 1e-9);
    assert_eq!(c.prompt_conditioner_type, "t5gemma");
    assert_eq!(c.diffusion_type, "dit");
    assert_eq!(c.diffusion_objective, "rf_denoiser");

    let t5 = T5GemmaConfig::from_json_bytes(include_bytes!("fixtures/t5_config.json"))?;
    t5.validate()?;
    assert_eq!(t5.t5_pad_token_id, 0);
    assert!((t5.attn_logit_softcap - 50.0).abs() < 1e-6);
    assert!((t5.query_pre_attn_scalar - 64.0).abs() < 1e-9);
    assert_eq!(t5.hidden_size, 768);
    assert_eq!(t5.num_attention_heads, 12);
    assert_eq!(t5.num_key_value_heads, 12);
    assert_eq!(t5.head_dim, 64);
    assert_eq!(t5.num_hidden_layers, 12);
    assert_eq!(t5.vocab_size, 256000);
    Ok(())
}

#[test]
fn duration_config_shift_defaults_logsnr_and_full_override() -> Res<()> {
    let c = sa_smoke_test_cfg()?;
    assert_eq!(c.distribution_shift_type, "logsnr");
    assert!((c.distribution_shift_base_shift - 0.5).abs() < 1e-6);
    assert!((c.distribution_shift_max_shift - 1.15).abs() < 1e-6);
    assert_eq!(c.distribution_shift_min_length, 256);
    assert_eq!(c.distribution_shift_max_length, 4096);
    assert!(!c.distribution_shift_use_sine);

    let mut v: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/model_config.json"))?;
    v["model"]["diffusion"]["sampling_distribution_shift_options"] = json!({
        "type": "full",
        "base_shift": 1.5,
        "max_shift": 2.5,
        "min_length": 100,
        "max_length": 800,
        "use_sine": true
    });
    let bytes = serde_json::to_vec(&v)?;
    let over = StableAudioConfig::from_json_bytes(&bytes)?;
    assert_eq!(over.distribution_shift_type, "full");
    assert!((over.distribution_shift_base_shift - 1.5).abs() < 1e-6);
    assert!((over.distribution_shift_max_shift - 2.5).abs() < 1e-6);
    assert_eq!(over.distribution_shift_min_length, 100);
    assert_eq!(over.distribution_shift_max_length, 800);
    assert!(over.distribution_shift_use_sine);
    Ok(())
}

#[test]
fn duration_plan_latent_shape_exact_literals_and_monotonic() -> Res<()> {
    let c = sa_smoke_test_cfg()?;
    let p5 = plan_latent_shape(&c, 5.0, 6.0)?;
    assert_eq!(p5.latent_tokens, 120);
    assert_eq!(p5.audio_sample_size, 491520);
    assert_eq!(p5.valid_latent_tokens, 118);
    assert_eq!(p5.padding_mask.len(), 120);
    assert_eq!(p5.padding_mask[117], 1.0);
    assert_eq!(p5.padding_mask[118], 0.0);

    let p10 = plan_latent_shape(&c, 10.0, 6.0)?;
    assert_eq!(p10.latent_tokens, 174);
    assert_eq!(p10.audio_sample_size, 712704);
    assert_eq!(p10.valid_latent_tokens, 172);
    assert_eq!(p10.padding_mask[171], 1.0);
    assert_eq!(p10.padding_mask[172], 0.0);

    let p120 = plan_latent_shape(&c, 120.0, 6.0)?;
    assert_eq!(p120.latent_tokens, 1292);
    assert_eq!(p120.audio_sample_size, 5292032);
    assert!((p120.max_seconds - c.sample_size as f64 / f64::from(c.sample_rate)).abs() < 1e-9);

    let p75 = plan_latent_shape(&c, 7.5, 6.0)?;
    assert_eq!(p75.audio_sample_size, 598016);
    assert_eq!(p75.latent_tokens, 146);

    assert!(p5.latent_tokens < 200);
    assert_ne!(p5.latent_tokens, p120.latent_tokens);
    assert!(p10.latent_tokens > p5.latent_tokens);
    Ok(())
}

#[test]
fn duration_clamps_above_max_and_rejects_nonpositive_or_nan() -> Res<()> {
    let c = sa_smoke_test_cfg()?;
    let max_s = c.max_seconds();
    assert!(max_s > 120.0 && max_s < 120.01);
    let req = SfxRequest {
        duration_sec: 500.0,
        ..SfxRequest::default_for_prompt("long")
    };
    let eff = req.effective_duration_sec(max_s);
    assert!(
        (eff - max_s).abs() < 1e-12,
        "effective duration clamps to max_seconds"
    );
    assert!(eff < req.duration_sec);

    let p = plan_latent_shape(&c, 500.0, 6.0)?;
    assert!((p.clamped_duration_sec - max_s).abs() < 1e-12);
    assert_eq!(p.audio_sample_size, c.sample_size);
    assert_eq!(p.latent_tokens, 1292);

    assert!(is_val(plan_latent_shape(&c, 0.0, 6.0)));
    assert!(is_val(plan_latent_shape(&c, -3.0, 6.0)));
    assert!(is_val(plan_latent_shape(&c, f64::NAN, 6.0)));
    Ok(())
}

#[test]
fn duration_postprocess_truncates_exact_and_never_pads() -> Res<()> {
    let c = sa_smoke_test_cfg()?;
    let p5 = plan_latent_shape(&c, 5.0, 6.0)?;
    let p10 = plan_latent_shape(&c, 10.0, 6.0)?;
    let buf_frames = p10.audio_sample_size;
    let mut src = Vec::with_capacity(buf_frames * 2);
    for i in 0..buf_frames {
        let v = (i as f32 * 0.01).sin() * 0.3;
        src.push(if i == 0 { 2.5 } else { v });
        src.push(if i == 0 { 0.25 } else { v * 0.5 });
    }
    let o5 = postprocess_audio(&src, &c, &p5, 5.0)?;
    let o10 = postprocess_audio(&src, &c, &p10, 10.0)?;
    assert_eq!(
        o5.len(),
        220500 * 2,
        "5.0s truncated length must be int(5*sr)*2"
    );
    assert_eq!(
        o10.len(),
        441000 * 2,
        "10.0s truncated length must be int(10*sr)*2"
    );
    assert_ne!(o5.len(), o10.len());
    assert!(
        (o5[0] - 1.0).abs() < 1e-6 && (o5[1] - 0.25).abs() < 1e-6,
        "ch0 clamp to 1.0, ch1 0.25 kept"
    );
    assert!(o5.iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));
    assert!(is_val(postprocess_audio(
        &[f32::INFINITY, 0.1],
        &c,
        &p5,
        5.0
    )));
    Ok(())
}
