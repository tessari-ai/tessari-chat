//! `tessari-chat-engine` — native pure-Rust media inference engine for tessari-chat.
//!
//! Self-contained pure-Rust media inference library with zero external inference daemons,
//! zero sidecar processes and zero dependencies on sibling `tessari-chat-*` crates.
//!
//! # Module map (plugin-extensible for large multi-modality engines)
//!
//! - `contract/` — shared public contracts: `Modality` / `TaskKind` ids, declarative weight
//!   slots (`WeightSlotSpec` + bundle validation), declarative UI controls (`ControlSpec`),
//!   model catalog descriptors (`ModelDescriptor`, `QuantSpec`, `RuntimeCapabilities`),
//!   typed job payloads and pre-flight `JobRequest` validation, `Artifact` / `RunOutcome`
//!   (preserving completed items on partial failure or cancellation).
//! - `registry/` — `FamilyPlugin` (descriptor + `load`) and `ModelInstance` (`capabilities`,
//!   `resident_bytes`, `run`) traits plus deterministic `BTreeMap`-backed `FamilyRegistry`.
//! - `families/` — model family implementations grouped by modality (`image/`, `video/`,
//!   `audio/`, each gated by a cargo feature) and `register_builtin` / `builtin_plugins`.
//!   Image family includes the native `qwen-image-2.1` photo engine (`image/qwen_te`,
//!   `image/qwen_vae`, `image/qwen_image_2_1`, `image/photo`) registered in `builtin_plugins`.
//!   Audio family hosts native speech synthesis modules (`audio/chatterbox`), native music synthesis
//!   (`audio/ace_step` with shared `nn` Qwen3 models) and shared DSP.
//! - `compute/` — precision policies (`PrecisionPolicy`, BF16/F16/F32 with F32 accumulation)
//!   and backend capability descriptors (`BackendCaps`).
//! - `memory/` — memory budgets (`MemoryBudget`), resident components and deterministic
//!   load/evict/run phase planner (`plan_phases` with `WarmPolicy`).
//! - `ops/` — tensor primitives: temporal-tap `conv3d`, `linear` (`LinearLayer` with non-merging LoRA
//!   residuals over dense/`QMatMul`), area `resize` and `rope` (`apply_rope`, `sinusoidal_embedding`).
//! - `weights/` — bounded-memory readers (`GgufSource`, `SafetensorsSource`, `PtCheckpoint`), strict
//!   `StrictLoadTracker`, FP8 E4M3FN / INT8 convrot dequant and non-merging LoRA loaders.
//! - `codecs/` (wave with model families) — reusable VAE / neural audio codec / vocoder traits.
//! - `sampler/` — flow/shift sigma schedules (`FlowSchedule`, `ScheduleKind`), Euler (`euler_sample`)
//!   and UniPC (`UniPcSampler`) solvers with `CancelToken` checks and `StepProgress` reporting.
//! - `media_io/` — bounded image decode limits and PNG metadata/recipe storage helpers.
//!
//! Cross-cutting primitives: `device` (panic-free Metal device open), `cancel` (`CancelToken`),
//! `job` (`JobId`, `SeedSpec`), `progress` (`Stage`, `ProgressSnapshot`, `ProgressSink`), `fit`
//! (unified-memory fit estimator), `error` (`Error`, `ErrorCategory`, `Result`).
#![forbid(unsafe_code)]

pub mod backend;
pub mod cancel;
pub mod catalog;
pub mod compute;
pub mod contract;
pub mod device;
pub mod discovery;
pub mod error;
pub mod families;
pub mod fit;
pub mod job;
pub mod media_io;
pub mod memory;
#[cfg(feature = "audio")]
pub mod nn;
pub mod ops;
pub mod progress;
pub mod registry;
pub mod requests;
pub mod sampler;
pub mod session;
pub mod weights;

pub use cancel::CancelToken;
pub use device::metal_device;
pub use error::{Error, ErrorCategory, Result};
pub use fit::{fit_estimate, FitInput, FitLevel, FitVerdict, OffloadPolicy, UNIFIED_RESERVE_BYTES};
pub use job::{frame_seed, resolve_input_seed, JobId, SeedSpec};
pub mod prompt;
pub use progress::{ProgressSnapshot, Stage};

#[cfg(test)]
mod crate_invariants_tests;

#[cfg(test)]
mod test_fit;
