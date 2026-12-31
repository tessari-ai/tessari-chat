//! Unit tests for accelerator profiles, flow shift, overrides and multi-LoRA stacking.

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};

use super::accelerator::{
    builtin_qwen21_accelerators, chatrlabs_turbo_8step_with_lora, AccelerationConfig,
    AccelerationMode, AcceleratorProfile, LoraFileSpec, ShiftSpec, TURBO_PROFILE_ID,
};
use crate::error::{Error, Result};
use crate::ops::{LinearKind, LinearLayer};
use crate::weights::lora::LoraAdapter;

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if av.len() != bv.len() {
        return Err(Error::validation("max_abs_diff length mismatch"));
    }
    let mut m = 0.0f32;
    for (x, y) in av.iter().zip(bv.iter()) {
        m = m.max((x - y).abs());
    }
    Ok(m)
}

#[test]
fn turbo_profile_resolve_and_linear_flow_shift_pinned() -> Result<()> {
    let lora_p = PathBuf::from("/custom/loras/my-turbo.safetensors");
    let p = chatrlabs_turbo_8step_with_lora(lora_p.clone());
    assert_eq!(p.id, "chatrlabs-turbo-8step");
    assert_eq!(p.label, "ChatR Labs Turbo 8-step");
    assert_eq!(p.loras.len(), 1);
    assert!((p.loras[0].strength - 1.0).abs() < 1e-6);
    assert_eq!(p.loras[0].path, lora_p);
    assert_eq!(p.steps, 8);
    assert!((p.cfg - 1.0).abs() < 1e-12);
    assert!(p.use_kv_cache);
    assert!(p.validate().is_ok());

    let sp = p
        .flux_shift_params
        .clone()
        .ok_or_else(|| Error::validation("expected flux shift params"))?;
    assert!((sp.shift_for_tokens(256)? - 0.5).abs() < 1e-12);
    assert!((sp.shift_for_tokens(4096)? - 0.693_548_387_096_774_2).abs() < 1e-12);
    let expected_5120 = 0.745_161_290_322_580_7;
    assert!((sp.shift_for_tokens(5120)? - expected_5120).abs() < 1e-12);

    let cfg = AccelerationConfig {
        mode: AccelerationMode::Profile(p),
        steps_override: None,
        cfg_override: None,
        lora_strength_override: None,
    };
    let r = cfg.resolve_defaults(5120)?;
    assert_eq!(r.steps, 8);
    assert!((r.cfg - 1.0).abs() < 1e-12);
    assert_eq!(r.loras.len(), 1);
    assert!(r.use_kv_cache);
    assert!(!r.fixed_shift_used);
    assert!((r.schedule_shift - expected_5120).abs() < 1e-12);
    assert_eq!(cfg.mode_label(), "profile");
    assert_eq!(cfg.profile_id(), Some(TURBO_PROFILE_ID.to_string()));

    let builtins = builtin_qwen21_accelerators();
    assert_eq!(builtins.len(), 1);
    assert_eq!(builtins[0].id, TURBO_PROFILE_ID);
    assert!(builtins[0].loras[0]
        .path
        .ends_with("loras/chatrlabs-omni-turbo-8step-fp32.safetensors"));
    Ok(())
}

#[test]
fn off_profile_uses_request_values_defaults_20_and_custom_fixed_shift() -> Result<()> {
    let off = AccelerationConfig::off();
    let r = off.resolve_defaults(5120)?;
    assert!(r.loras.is_empty());
    assert_eq!(r.steps, 20);
    assert!((r.cfg - 1.0).abs() < 1e-12);
    assert!((r.schedule_shift - 1.15).abs() < 1e-12);
    assert!(!r.use_kv_cache);
    assert!(r.fixed_shift_used);

    let r2 = off.resolve(32, 4.0, 1.5, 1024)?;
    assert_eq!(r2.steps, 32);
    assert!((r2.cfg - 4.0).abs() < 1e-12);
    assert!((r2.schedule_shift - 1.5).abs() < 1e-12);
    assert_eq!(off.mode_label(), "off");
    assert!(off.profile_id().is_none());

    let lp = PathBuf::from("custom.safetensors");
    let custom = AcceleratorProfile {
        id: "custom-profile".to_string(),
        label: "Custom profile".to_string(),
        loras: vec![LoraFileSpec {
            path: lp,
            strength: 0.8,
        }],
        steps: 12,
        cfg: 2.5,
        flux_shift_params: None,
        fixed_shift: 2.0,
        use_kv_cache: true,
        default_negative_prompt: Some("bad".to_string()),
    };
    assert!(custom.validate().is_ok());
    let cc = AccelerationConfig {
        mode: AccelerationMode::Profile(custom),
        steps_override: None,
        cfg_override: None,
        lora_strength_override: None,
    };
    let rc = cc.resolve_defaults(300)?;
    assert_eq!(rc.steps, 12);
    assert!((rc.cfg - 2.5).abs() < 1e-12);
    assert!((rc.schedule_shift - 2.0).abs() < 1e-12);
    assert!(rc.fixed_shift_used && rc.use_kv_cache);
    assert!((rc.loras[0].strength - 0.8).abs() < 1e-6);
    Ok(())
}

#[test]
fn accelerator_overrides_apply_only_when_some_and_invalid_refused() -> Result<()> {
    let turbo = chatrlabs_turbo_8step_with_lora(PathBuf::from("t.safetensors"));
    let cc = AccelerationConfig {
        mode: AccelerationMode::Profile(turbo.clone()),
        steps_override: Some(5),
        cfg_override: Some(3.5),
        lora_strength_override: Some(0.6),
    };
    let r = cc.resolve_defaults(5120)?;
    assert_eq!(r.steps, 5);
    assert!((r.cfg - 3.5).abs() < 1e-12);
    assert!((r.loras[0].strength - 0.6).abs() < 1e-6);
    assert!((r.schedule_shift - 0.745_161_290_322_580_7).abs() < 1e-12);

    for bad_cfg in [
        AccelerationConfig {
            mode: AccelerationMode::Profile(turbo.clone()),
            steps_override: Some(0),
            cfg_override: None,
            lora_strength_override: None,
        },
        AccelerationConfig {
            mode: AccelerationMode::Off,
            steps_override: Some(0),
            cfg_override: None,
            lora_strength_override: None,
        },
        AccelerationConfig {
            mode: AccelerationMode::Profile(turbo.clone()),
            steps_override: None,
            cfg_override: Some(f64::NAN),
            lora_strength_override: None,
        },
        AccelerationConfig {
            mode: AccelerationMode::Profile(turbo.clone()),
            steps_override: None,
            cfg_override: None,
            lora_strength_override: Some(f32::NAN),
        },
    ] {
        assert!(
            bad_cfg.resolve_defaults(5120).is_err(),
            "invalid config accepted"
        );
    }

    let mut p0 = turbo.clone();
    p0.steps = 0;
    assert!(p0.validate().is_err());
    let mut p_cfg = turbo.clone();
    p_cfg.cfg = -0.5;
    assert!(p_cfg.validate().is_err());
    let mut p_fix = turbo.clone();
    p_fix.fixed_shift = 0.0;
    assert!(p_fix.validate().is_err());
    let mut p_lora = turbo;
    p_lora.loras[0].strength = f32::INFINITY;
    assert!(p_lora.validate().is_err());

    let bad_shift = ShiftSpec {
        max_shift: 0.2,
        base_shift: 0.5,
        base_seq_len: 256,
        max_seq_len: 4096,
    };
    assert!(bad_shift.shift_for_tokens(5120).is_err());
    Ok(())
}

#[test]
fn multi_lora_stacking_applies_summed_residuals_via_linear_layer() -> Result<()> {
    let custom = AcceleratorProfile {
        id: "two-lora".to_string(),
        label: "Two LoRAs".to_string(),
        loras: vec![
            LoraFileSpec {
                path: PathBuf::from("a1.safetensors"),
                strength: 1.0,
            },
            LoraFileSpec {
                path: PathBuf::from("a2.safetensors"),
                strength: 0.5,
            },
        ],
        steps: 6,
        cfg: 1.0,
        flux_shift_params: None,
        fixed_shift: 1.0,
        use_kv_cache: false,
        default_negative_prompt: None,
    };
    let cfg = AccelerationConfig {
        mode: AccelerationMode::Profile(custom),
        steps_override: None,
        cfg_override: None,
        lora_strength_override: None,
    };
    let r = cfg.resolve_defaults(256)?;
    assert_eq!(r.loras.len(), 2);
    assert!((r.loras[1].strength - 0.5).abs() < 1e-6);

    let w = Tensor::from_vec(
        vec![
            0.2f32, -0.1, 0.3, 0.4, 0.5, 0.2, -0.3, 0.1, -0.4, 0.3, 0.1, 0.2,
        ],
        (3usize, 4usize),
        &Device::Cpu,
    )?;
    let base = LinearLayer::new(
        LinearKind::Dense {
            weight: w.clone(),
            bias: None,
        },
        Vec::new(),
    );
    let mk_adapter = |seed: u16, scale: f32| -> Result<LoraAdapter> {
        let down_v: Vec<f32> = (0..8u16)
            .map(|i| f32::from(i.wrapping_add(seed)) * 0.05 - 0.1)
            .collect();
        let up_v: Vec<f32> = (0..6u16)
            .map(|i| f32::from(i.wrapping_add(seed)) * 0.07 - 0.2)
            .collect();
        Ok(LoraAdapter {
            down: Tensor::from_vec(down_v, (2usize, 4usize), &Device::Cpu)?,
            up: Tensor::from_vec(up_v, (3usize, 2usize), &Device::Cpu)?,
            scale,
        })
    };
    let a1 = mk_adapter(1, r.loras[0].strength)?;
    let a2 = mk_adapter(5, r.loras[1].strength)?;
    let layer0 = base.clone();
    let layer1 = LinearLayer::new(
        LinearKind::Dense {
            weight: w.clone(),
            bias: None,
        },
        vec![a1.clone()],
    );
    let layer2 = LinearLayer::new(
        LinearKind::Dense {
            weight: w.clone(),
            bias: None,
        },
        vec![a2.clone()],
    );
    let layer_both = LinearLayer::new(
        LinearKind::Dense {
            weight: w,
            bias: None,
        },
        vec![a1, a2],
    );

    let x = Tensor::from_vec(
        vec![0.5f32, -0.2, 0.3, 0.7, -0.4, 0.1, 0.6, -0.3],
        (2usize, 4usize),
        &Device::Cpu,
    )?;
    let y0 = layer0.forward(&x)?;
    let y1 = layer1.forward(&x)?;
    let y2 = layer2.forward(&x)?;
    let yb = layer_both.forward(&x)?;
    let expected = y0
        .broadcast_add(&y1.broadcast_sub(&y0)?)?
        .broadcast_add(&y2.broadcast_sub(&y0)?)?;
    assert!(max_abs_diff(&yb, &expected)? < 1e-5);
    assert!(max_abs_diff(&yb, &y1)? > 1e-4);
    Ok(())
}
