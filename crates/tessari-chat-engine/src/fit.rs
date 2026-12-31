//! Unified-memory and Metal ceiling model-fit estimator.
//!
//! Shares arithmetic: Metal hard ceiling `0.85` of GPU pool, good/maybe shares
//! `0.70` / `0.90` on resident bytes, and on unified memory with a CPU-resident text
//! encoder an additional RAM-budget gate counting every component (offloading to
//! CPU on unified memory frees no RAM). Integer cross-multiplication avoids float
//! rounding right on threshold boundaries.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Fit badge levels (always rendered with text label, never color alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitLevel {
    Good,
    Maybe,
    No,
}

impl FitLevel {
    /// User-facing badge text.
    pub fn label(self) -> &'static str {
        match self {
            Self::Good => "Good fit",
            Self::Maybe => "Might fit",
            Self::No => "Won't fit",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Good => 0,
            Self::Maybe => 1,
            Self::No => 2,
        }
    }
}

/// Weight placement policy mapped to engine placement (`none` / `group` / `model`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OffloadPolicy {
    #[serde(rename = "none")]
    FullGpu,
    #[serde(rename = "group")]
    GroupOffload,
    #[serde(rename = "model")]
    ModelOffload,
}

/// Inputs describing checkpoint footprint and machine memory profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitInput {
    pub transformer_bytes: u64,
    pub vae_bytes: u64,
    pub text_encoder_bytes: u64,
    pub te_on_cpu: bool,
    pub width: u32,
    pub height: u32,
    pub gpu_pool_bytes: Option<u64>,
    pub gpu_hard_ceiling: bool,
    pub unified_memory: bool,
    pub system_ram_bytes: Option<u64>,
}

/// Result of checking GPU pool and (on unified memory with CPU text encoder) RAM.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitVerdict {
    pub fit: FitLevel,
    pub policy: OffloadPolicy,
    pub reason: String,
    pub resident_bytes: u64,
    pub budget_bytes: Option<u64>,
}

/// Constant typed OS and application memory reserve on unified memory (~2.13 GiB).
pub const UNIFIED_RESERVE_BYTES: u64 = 2_288_490_189;

/// Activation working set per pixel on 1024x1024 grid: `1.5 GiB` per `1 MiB pixels` = `1536` bytes/px.
const ACTIVATION_BYTES_PER_PIXEL: u64 = 1_536;

fn checked_sum(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(0_u64, |acc, v| acc.checked_add(*v))
        .ok_or_else(|| Error::validation("memory footprint byte arithmetic overflow"))
}

fn activation_bytes(width: u32, height: u32) -> Result<u64> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| Error::validation("pixel count overflow"))?;
    pixels
        .checked_mul(ACTIVATION_BYTES_PER_PIXEL)
        .ok_or_else(|| Error::validation("activation bytes overflow"))
}

fn share_level(resident: u64, budget: u64) -> FitLevel {
    if budget == 0 {
        return FitLevel::No;
    }
    let r = u128::from(resident) * 10;
    let b = u128::from(budget);
    if r <= b * 7 {
        FitLevel::Good
    } else if r <= b * 9 {
        FitLevel::Maybe
    } else {
        FitLevel::No
    }
}

fn gb_text(bytes: u64) -> String {
    let rounded_tenths = (u128::from(bytes) * 10 + 536_870_912) / 1_073_741_824_u128;
    format!("{}.{} GB", rounded_tenths / 10, rounded_tenths % 10)
}

/// Estimate whether a model fits given memory pool and shared RAM.
pub fn fit_estimate(input: &FitInput) -> Result<FitVerdict> {
    let act = activation_bytes(input.width, input.height)?;
    let te_resident = if input.te_on_cpu {
        0
    } else {
        input.text_encoder_bytes
    };
    let resident = checked_sum(&[input.transformer_bytes, input.vae_bytes, te_resident, act])?;
    let footprint = checked_sum(&[
        input.transformer_bytes,
        input.vae_bytes,
        input.text_encoder_bytes,
        act,
    ])?;

    let pool = input.gpu_pool_bytes.filter(|p| *p > 0);
    let budget = match pool {
        None => None,
        Some(p) if input.gpu_hard_ceiling => {
            let scaled = (u128::from(p) * 85) / 100;
            Some(u64::try_from(scaled).map_err(|_| Error::validation("ceiling budget overflow"))?)
        }
        Some(p) => Some(p),
    };

    let (gpu_fit, gpu_policy, gpu_reason, gpu_resident, gpu_budget) = match budget {
        None => (
            FitLevel::Maybe,
            OffloadPolicy::GroupOffload,
            format!(
                "Needs about {} resident; GPU memory pool is not known yet.",
                gb_text(resident)
            ),
            resident,
            None,
        ),
        Some(b) => {
            let lvl = share_level(resident, b);
            let (pol, tail) = match lvl {
                FitLevel::Good => (OffloadPolicy::FullGpu, "fits fully resident"),
                FitLevel::Maybe => (OffloadPolicy::GroupOffload, "weights offloaded in groups"),
                FitLevel::No => (OffloadPolicy::ModelOffload, "heavy model offload expected"),
            };
            (
                lvl,
                pol,
                format!(
                    "Needs about {} of {} budget; {}.",
                    gb_text(resident),
                    gb_text(b),
                    tail
                ),
                resident,
                Some(b),
            )
        }
    };

    let gpu_verdict = FitVerdict {
        fit: gpu_fit,
        policy: gpu_policy,
        reason: gpu_reason,
        resident_bytes: gpu_resident,
        budget_bytes: gpu_budget,
    };

    if !(input.unified_memory && input.te_on_cpu) {
        return Ok(gpu_verdict);
    }
    let Some(ram) = input.system_ram_bytes.filter(|r| *r > 0) else {
        return Ok(gpu_verdict);
    };
    let ram_budget = ram.saturating_sub(UNIFIED_RESERVE_BYTES);
    let ram_fit = if ram_budget > 0 {
        share_level(footprint, ram_budget)
    } else {
        FitLevel::No
    };
    if ram_fit.rank() <= gpu_verdict.fit.rank() {
        return Ok(gpu_verdict);
    }
    Ok(FitVerdict {
        fit: ram_fit,
        policy: gpu_verdict.policy,
        reason: format!(
            "Full footprint including text encoder needs about {} of {} free for shared memory.",
            gb_text(footprint),
            gb_text(ram_budget)
        ),
        resident_bytes: footprint,
        budget_bytes: Some(ram_budget),
    })
}
