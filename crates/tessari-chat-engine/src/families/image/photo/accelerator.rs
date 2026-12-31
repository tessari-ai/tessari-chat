//! Accelerator profiles, LoRA specs and sampling resolution for Qwen-Image-2.1 and friends.

pub use super::request::{AccelerationConfig, AccelerationMode};
use std::path::PathBuf;

use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::prompt::data;

use super::paths::default_media_photo_root;

/// Canonical built-in Turbo 8-step profile id.
pub const TURBO_PROFILE_ID: &str = "chatrlabs-turbo-8step";
/// Default steps when running without an accelerator profile.
pub const DEFAULT_OFF_STEPS: u32 = 20;
/// Default CFG when running without an accelerator profile.
pub const DEFAULT_OFF_CFG: f64 = 1.0;
/// Default fixed base flow shift.
pub const DEFAULT_BASE_SHIFT: f64 = 1.15;

/// One LoRA file and its application strength.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraFileSpec {
    /// Path to the adapter weight file on disk.
    pub path: PathBuf,
    /// Blending multiplier applied to adapter delta weights.
    pub strength: f32,
}

/// Linear flow-shift parameters over latent token count (`x1 = base_seq_len`, `x2 = max_seq_len`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShiftSpec {
    /// Maximum curve shift value at the long sequence anchor.
    pub max_shift: f64,
    /// Minimum curve shift value at the short sequence anchor.
    pub base_shift: f64,
    /// Sequence token length anchor for `base_shift`.
    pub base_seq_len: u32,
    /// Sequence token length anchor for `max_shift`.
    pub max_seq_len: u32,
}

impl ShiftSpec {
    /// `shift = target_tokens * mm + b` where `mm = (max-base)/(x2-x1)`, `b = base - mm*x1`.
    pub fn shift_for_tokens(&self, target_tokens: u64) -> Result<f64> {
        let x1 = f64::from(self.base_seq_len);
        let x2 = f64::from(self.max_seq_len);
        if self.base_seq_len == 0 || x2 <= x1 {
            return Err(Error::validation(
                "shift seq lengths must satisfy 0 < x1 < x2",
            ));
        }
        if !self.max_shift.is_finite()
            || !self.base_shift.is_finite()
            || self.base_shift < 0.0
            || self.max_shift < self.base_shift
        {
            return Err(Error::validation(
                "shift bounds must satisfy finite 0 <= base_shift <= max_shift",
            ));
        }
        let mm = (self.max_shift - self.base_shift) / (x2 - x1);
        let b = self.base_shift - mm * x1;
        let n = target_tokens
            .to_f64()
            .ok_or_else(|| Error::validation("target_tokens to f64 overflow"))?;
        let shift = n * mm + b;
        if !shift.is_finite() || shift <= 0.0 {
            return Err(Error::validation(
                "computed flow shift must be positive finite",
            ));
        }
        Ok(shift)
    }
}

/// Reusable accelerator profile (Turbo LoRA or any custom user profile).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcceleratorProfile {
    /// Stable profile identifier stored in image recipes.
    pub id: String,
    /// Human-readable profile name shown in selectors.
    pub label: String,
    /// Ordered LoRA adapters loaded by this profile.
    pub loras: Vec<LoraFileSpec>,
    /// Default number of denoising steps for this profile.
    pub steps: u32,
    /// Default classifier-free guidance scale for this profile.
    pub cfg: f64,
    /// Optional token-dependent curve shift bounds.
    pub flux_shift_params: Option<ShiftSpec>,
    /// Fixed schedule shift used when token-dependent bounds are absent.
    pub fixed_shift: f64,
    /// Whether prefix key/value states are cached across steps.
    pub use_kv_cache: bool,
    /// Fallback negative text applied when caller supplies none.
    pub default_negative_prompt: Option<String>,
}

impl AcceleratorProfile {
    /// Validate profile invariants (`steps >= 1`, finite cfg >= 0, fixed_shift > 0, finite strengths).
    pub fn validate(&self) -> Result<()> {
        if self.steps == 0 {
            return Err(Error::validation("accelerator steps must be >= 1"));
        }
        if !self.cfg.is_finite() || self.cfg < 0.0 {
            return Err(Error::validation("accelerator cfg must be finite and >= 0"));
        }
        if !self.fixed_shift.is_finite() || self.fixed_shift <= 0.0 {
            return Err(Error::validation("fixed_shift must be finite and > 0"));
        }
        for l in &self.loras {
            if !l.strength.is_finite() {
                return Err(Error::validation("LoRA strength must be finite"));
            }
        }
        if let Some(sp) = &self.flux_shift_params {
            let _ = sp.shift_for_tokens(u64::from(sp.base_seq_len))?;
            if sp.max_shift < sp.base_shift || sp.base_shift < 0.0 {
                return Err(Error::validation("invalid flow shift bounds"));
            }
        }
        Ok(())
    }
}

/// Concrete sampling parameters resolved for a given target token count.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedSampling {
    /// Effective ordered adapter list after profile resolution.
    pub loras: Vec<LoraFileSpec>,
    /// Effective number of denoising steps for the render.
    pub steps: u32,
    /// Effective guidance scale for the render.
    pub cfg: f64,
    /// Effective schedule shift value at the target token count.
    pub schedule_shift: f64,
    /// True when schedule shift came from fixed profile value rather than curve interpolation.
    pub fixed_shift_used: bool,
    /// Effective flag enabling prefix key/value caching.
    pub use_kv_cache: bool,
}

impl AccelerationConfig {
    /// Off mode with no overrides.
    pub fn off() -> Self {
        Self {
            mode: AccelerationMode::Off,
            steps_override: None,
            cfg_override: None,
            lora_strength_override: None,
        }
    }

    /// Resolve effective LoRAs, steps, CFG, flow shift and KV-cache setting.
    pub fn resolve(
        &self,
        request_steps: u32,
        request_cfg: f64,
        request_shift: f64,
        target_tokens: u64,
    ) -> Result<ResolvedSampling> {
        let steps = self.steps_override.unwrap_or(match &self.mode {
            AccelerationMode::Off => request_steps,
            AccelerationMode::Profile(p) => p.steps,
        });
        if steps == 0 {
            return Err(Error::validation(
                "resolved steps must be >= 1 (steps=0 refused)",
            ));
        }
        if let Some(s) = self.lora_strength_override {
            if !s.is_finite() {
                return Err(Error::validation("lora_strength_override must be finite"));
            }
        }
        match &self.mode {
            AccelerationMode::Off => {
                let cfg = self.cfg_override.unwrap_or(request_cfg);
                if !cfg.is_finite() || cfg < 0.0 {
                    return Err(Error::validation("cfg must be finite and >= 0"));
                }
                if !request_shift.is_finite() || request_shift <= 0.0 {
                    return Err(Error::validation("request_shift must be positive finite"));
                }
                Ok(ResolvedSampling {
                    loras: Vec::new(),
                    steps,
                    cfg,
                    schedule_shift: request_shift,
                    fixed_shift_used: true,
                    use_kv_cache: false,
                })
            }
            AccelerationMode::Profile(p) => {
                p.validate()?;
                let cfg = self.cfg_override.unwrap_or(p.cfg);
                if !cfg.is_finite() || cfg < 0.0 {
                    return Err(Error::validation("cfg override must be finite and >= 0"));
                }
                let loras: Vec<LoraFileSpec> = p
                    .loras
                    .iter()
                    .map(|l| LoraFileSpec {
                        path: l.path.clone(),
                        strength: self.lora_strength_override.unwrap_or(l.strength),
                    })
                    .collect();
                let (shift, fixed_used) = match &p.flux_shift_params {
                    Some(sp) => (sp.shift_for_tokens(target_tokens)?, false),
                    None => (p.fixed_shift, true),
                };
                Ok(ResolvedSampling {
                    loras,
                    steps,
                    cfg,
                    schedule_shift: shift,
                    fixed_shift_used: fixed_used,
                    use_kv_cache: p.use_kv_cache,
                })
            }
        }
    }

    /// Resolve using non-turbo reference defaults (`steps=20`, `cfg=1.0`, `shift=1.15`).
    pub fn resolve_defaults(&self, target_tokens: u64) -> Result<ResolvedSampling> {
        self.resolve(
            DEFAULT_OFF_STEPS,
            DEFAULT_OFF_CFG,
            DEFAULT_BASE_SHIFT,
            target_tokens,
        )
    }

    /// Stable recipe string for acceleration mode.
    pub fn mode_label(&self) -> String {
        match &self.mode {
            AccelerationMode::Off => "off".to_string(),
            AccelerationMode::Profile(_) => "profile".to_string(),
        }
    }

    /// Profile id when running a named profile, `None` when Off.
    pub fn profile_id(&self) -> Option<String> {
        match &self.mode {
            AccelerationMode::Off => None,
            AccelerationMode::Profile(p) => Some(p.id.clone()),
        }
    }
}

/// Turbo 8-step profile with an explicit LoRA file path (portable, no user-home lookup).
pub fn chatrlabs_turbo_8step_with_lora(lora_path: PathBuf) -> AcceleratorProfile {
    AcceleratorProfile {
        id: TURBO_PROFILE_ID.to_string(),
        label: "ChatR Labs Turbo 8-step".to_string(),
        loras: vec![LoraFileSpec {
            path: lora_path,
            strength: 1.0,
        }],
        steps: 8,
        cfg: 1.0,
        flux_shift_params: Some(ShiftSpec {
            max_shift: 0.693_548_387_096_774_2,
            base_shift: 0.5,
            base_seq_len: 256,
            max_seq_len: 4096,
        }),
        fixed_shift: DEFAULT_BASE_SHIFT,
        use_kv_cache: true,
        default_negative_prompt: None,
    }
}

/// Built-in Qwen-Image-2.1 accelerator profiles (LoRA pointed at canonical media root).
pub fn builtin_qwen21_accelerators() -> Vec<AcceleratorProfile> {
    let lora = default_media_photo_root()
        .join("loras")
        .join(data::TURBO_LORA);
    vec![chatrlabs_turbo_8step_with_lora(lora)]
}
