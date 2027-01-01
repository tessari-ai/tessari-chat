//! Offload placement mapping and fit verdict with machine-readable reason code.

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::fit::{fit_estimate, FitInput, FitLevel, FitVerdict, OffloadPolicy};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OffloadMode {
    Auto,
    None,
    Group,
    Model,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitReasonCode {
    FitsFully,
    NearBudget,
    ExceedsSoftBudget,
    ExceedsHardCeiling,
    RamOffloadFootprint,
    UnknownPool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaFitVerdict {
    pub level: FitLevel,
    pub reason_code: FitReasonCode,
    pub required_bytes: u64,
    pub budget_bytes: u64,
    pub policy: OffloadPolicy,
    pub explanation: String,
}

impl MediaFitVerdict {
    pub fn label(&self) -> &'static str {
        self.level.label()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffloadDecision {
    pub policy: OffloadPolicy,
    pub te_on_cpu: bool,
    pub placement_note: String,
}

/// Wrap `fit_estimate` with closed reason codes and explicit budget/required byte fields.
pub fn media_fit_verdict(input: &FitInput) -> Result<MediaFitVerdict> {
    let base = fit_estimate(input)?;
    let is_ram_branch = if input.unified_memory && input.te_on_cpu {
        let gpu_only = fit_estimate(&FitInput {
            system_ram_bytes: None,
            ..*input
        })?;
        base != gpu_only
    } else {
        false
    };
    let reason_code = if base.budget_bytes.is_none() {
        FitReasonCode::UnknownPool
    } else if is_ram_branch {
        FitReasonCode::RamOffloadFootprint
    } else {
        match base.fit {
            FitLevel::Good => FitReasonCode::FitsFully,
            FitLevel::Maybe => FitReasonCode::NearBudget,
            FitLevel::No => {
                if input.gpu_hard_ceiling {
                    FitReasonCode::ExceedsHardCeiling
                } else {
                    FitReasonCode::ExceedsSoftBudget
                }
            }
        }
    };
    Ok(MediaFitVerdict {
        level: base.fit,
        reason_code,
        required_bytes: base.resident_bytes,
        budget_bytes: base.budget_bytes.unwrap_or(0),
        policy: base.policy,
        explanation: base.reason,
    })
}

/// Map user offload mode onto placement policy, TE placement and truthful placement note.
pub fn map_offload_policy(
    mode: OffloadMode,
    fit: &FitVerdict,
    unified_memory: bool,
) -> OffloadDecision {
    let (policy, te_on_cpu) = match mode {
        OffloadMode::Auto => (
            fit.policy,
            matches!(
                fit.policy,
                OffloadPolicy::GroupOffload | OffloadPolicy::ModelOffload
            ),
        ),
        OffloadMode::None => (OffloadPolicy::FullGpu, false),
        OffloadMode::Group => (OffloadPolicy::GroupOffload, true),
        OffloadMode::Model => (OffloadPolicy::ModelOffload, true),
    };
    let placement_note = if unified_memory {
        format!(
            "Offload {:?} on unified memory: CPU/group placement frees 0 bytes of unified RAM because weights and CPU tensors share one memory pool.",
            mode
        )
    } else {
        format!(
            "Offload {:?}: components placed per offload policy on separate devices.",
            mode
        )
    };
    OffloadDecision {
        policy,
        te_on_cpu,
        placement_note,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::{fit_estimate, UNIFIED_RESERVE_BYTES};

    fn base_input() -> FitInput {
        FitInput {
            transformer_bytes: 4_000_000_000,
            vae_bytes: 400_000_000,
            text_encoder_bytes: 2_000_000_000,
            te_on_cpu: false,
            width: 1024,
            height: 1024,
            gpu_pool_bytes: Some(20_000_000_000),
            gpu_hard_ceiling: true,
            unified_memory: true,
            system_ram_bytes: Some(32_000_000_000),
        }
    }

    #[test]
    fn fit_verdict_boundaries_good_maybe_no_and_hard_ceiling() -> Result<()> {
        let b = base_input();
        let good = media_fit_verdict(&b)?;
        assert_eq!(good.level, FitLevel::Good);
        assert_eq!(good.label(), "Good fit");
        assert_eq!(good.reason_code, FitReasonCode::FitsFully);
        assert_eq!(good.budget_bytes, 17_000_000_000);

        let mut m = b;
        m.transformer_bytes = 10_000_000_000;
        let mid = media_fit_verdict(&m)?;
        assert_eq!(mid.level, FitLevel::Maybe, "expected Maybe: {mid:?}");
        assert_eq!(mid.label(), "Might fit");
        assert_eq!(mid.reason_code, FitReasonCode::NearBudget);

        let mut n = b;
        n.transformer_bytes = 18_000_000_000;
        let no = media_fit_verdict(&n)?;
        assert_eq!(no.level, FitLevel::No);
        assert_eq!(no.label(), "Won't fit");
        assert_eq!(no.reason_code, FitReasonCode::ExceedsHardCeiling);

        let raw = fit_estimate(&b)?;
        assert_eq!(good.required_bytes, raw.resident_bytes);
        Ok(())
    }

    #[test]
    fn unified_ram_footprint_includes_text_encoder_even_when_te_on_cpu() -> Result<()> {
        let i = FitInput {
            transformer_bytes: 14_000_000_000,
            vae_bytes: 1_500_000_000,
            text_encoder_bytes: 9_000_000_000,
            te_on_cpu: true,
            width: 1024,
            height: 1024,
            gpu_pool_bytes: Some(28_000_000_000),
            gpu_hard_ceiling: true,
            unified_memory: true,
            system_ram_bytes: Some(20_000_000_000),
        };
        let ram_budget = 20_000_000_000_u64 - UNIFIED_RESERVE_BYTES;
        let footprint =
            14_000_000_000_u64 + 1_500_000_000 + 9_000_000_000 + (1536_u64 * 1024 * 1024);
        assert!(footprint > ram_budget);
        let v = media_fit_verdict(&i)?;
        assert_eq!(v.level, FitLevel::No);
        assert_eq!(v.reason_code, FitReasonCode::RamOffloadFootprint);
        assert_eq!(v.required_bytes, footprint);
        assert_eq!(v.budget_bytes, ram_budget);
        Ok(())
    }

    #[test]
    fn offload_policy_mapping_and_truthful_unified_note() -> Result<()> {
        let v = media_fit_verdict(&base_input())?;
        let base_fit = FitVerdict {
            fit: v.level,
            policy: v.policy,
            reason: v.explanation.clone(),
            resident_bytes: v.required_bytes,
            budget_bytes: Some(v.budget_bytes),
        };
        let none = map_offload_policy(OffloadMode::None, &base_fit, false);
        assert_eq!(none.policy, OffloadPolicy::FullGpu);
        assert!(!none.te_on_cpu);
        let auto = map_offload_policy(OffloadMode::Auto, &base_fit, true);
        assert_eq!(auto.policy, base_fit.policy);
        let grp = map_offload_policy(OffloadMode::Group, &base_fit, true);
        assert_eq!(grp.policy, OffloadPolicy::GroupOffload);
        assert!(grp.te_on_cpu);
        let mdl = map_offload_policy(OffloadMode::Model, &base_fit, true);
        assert_eq!(mdl.policy, OffloadPolicy::ModelOffload);
        assert!(mdl.placement_note.to_lowercase().contains("unified"));
        assert!(mdl.placement_note.contains('0'));
        Ok(())
    }
}
