//! Typed photo series/edit/batch plan, frame specification and outcome records.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::contract::ItemFailure;
use crate::job::SeedSpec;
use crate::prompt::{AnchorMode, PhotoSeriesMode};

use super::accelerator::{AcceleratorProfile, ResolvedSampling};

/// Off or a specific accelerator profile (built-in or custom).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AccelerationMode {
    /// Run base weights without acceleration adapters.
    Off,
    /// Run using the embedded acceleration profile.
    Profile(AcceleratorProfile),
}

/// Caller acceleration selection with optional per-request overrides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AccelerationConfig {
    /// Selected acceleration mode (`Off` or named `Profile`).
    pub mode: AccelerationMode,
    /// Optional caller override for denoising step count.
    pub steps_override: Option<u32>,
    /// Optional caller override for guidance scale.
    pub cfg_override: Option<f64>,
    /// Optional multiplier applied on top of adapter strengths.
    pub lora_strength_override: Option<f32>,
}

/// High-level photo batch mode for the orchestrator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhotoPlanMode {
    /// Sequential scene series where later frames may follow a seed or anchor.
    Series,
    /// Coherent photo session sharing base seed with optional frame-0 anchoring.
    Photoshoot,
    /// Single frame rendering a four-panel collage.
    Collage2x2,
    /// Instruction-driven image edit with one to three reference images.
    Edit,
    /// Lazy sequential edit over multiple input image files.
    BatchEdit,
}

impl PhotoPlanMode {
    /// Mode text consumed by W002 `prompt::build_photo_jobs` / `edit_full_prompt`.
    pub fn prompt_mode_label(self) -> String {
        match self {
            Self::Series | Self::Edit | Self::BatchEdit => {
                PhotoSeriesMode::SceneSeries.label().to_string()
            }
            Self::Photoshoot => PhotoSeriesMode::Photoshoot.label().to_string(),
            Self::Collage2x2 => PhotoSeriesMode::Collage2x2.label().to_string(),
        }
    }

    /// Stable machine slug recorded in recipes.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Series => "series",
            Self::Photoshoot => "photoshoot",
            Self::Collage2x2 => "collage_2x2",
            Self::Edit => "edit",
            Self::BatchEdit => "batch_edit",
        }
    }

    /// Whether mode produces a single 2x2 collage frame (never chain-anchored).
    pub fn is_collage(self) -> bool {
        matches!(self, Self::Collage2x2)
    }
}

/// Request plan for one series, photoshoot, collage, edit or batch-edit run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotoPlan {
    /// High-level orchestration mode of the plan.
    pub mode: PhotoPlanMode,
    /// Base text prompt shared by generated frames.
    pub base_prompt: String,
    /// Negative prompt text used when guidance scale exceeds 1.
    pub negative_text: String,
    /// Optional style descriptor appended during prompt composition.
    pub style: String,
    /// Per-scene prompt strings for series-style plans.
    pub scenes: Vec<String>,
    /// Requested number of frames in the batch.
    pub count: u32,
    /// Target output width in pixels (multiple of 16).
    pub width: u32,
    /// Target output height in pixels (multiple of 16).
    pub height: u32,
    /// Display label for the selected size preset.
    pub size_label: String,
    /// Batch seed specification driving per-frame seed derivation.
    pub batch_seed: SeedSpec,
    /// Anchor chaining policy across frames of the batch.
    pub anchor_mode: AnchorMode,
    /// Whether composition variation hints are added to scene prompts.
    pub composition_variety: bool,
    /// Input reference image file paths (paths only, decoded lazily per frame).
    pub refs: Vec<PathBuf>,
    /// Requested step count before acceleration resolution.
    pub steps: u32,
    /// Requested guidance scale before acceleration resolution.
    pub cfg: f64,
    /// Explicit schedule shift value used by non-profile schedules.
    pub shift: f64,
    /// Acceleration selection and per-request overrides.
    pub acceleration: AccelerationConfig,
    /// Destination directory for generated PNG, thumbnail and sidecar files.
    pub output_dir: PathBuf,
}

/// Alias for external handoff consumers naming the request `PhotoRequest`.
pub type PhotoRequest = PhotoPlan;

/// Per-frame render specification passed to `PhotoRunner` (paths only, never decoded images).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotoFrameSpec {
    /// Unique job identifier shared with output filename and recipe.
    pub job_id: String,
    /// Zero-based index of this frame inside its batch.
    pub job_index: u32,
    /// Concrete numeric batch seed for the series.
    pub batch_seed: u64,
    /// Concrete per-frame seed equal to `batch_seed + job_index` for sequential batches.
    pub seed: u64,
    /// Composed positive prompt text sent to the text encoder.
    pub full_prompt: String,
    /// Negative prompt text used when true guidance is active.
    pub negative_text: String,
    /// Target frame width in pixels.
    pub width: u32,
    /// Target frame height in pixels.
    pub height: u32,
    /// Resolved number of Euler denoising steps.
    pub steps: u32,
    /// Resolved guidance scale value.
    pub cfg: f64,
    /// Fully resolved sampling parameters (adapters, shift, cache flag).
    pub sampling: ResolvedSampling,
    /// Recipe label of acceleration mode (`off` or `profile`).
    pub accelerator_mode: String,
    /// Profile identifier recorded in recipe when profile mode is active.
    pub accelerator_profile_id: Option<String>,
    /// Series anchor image path on non-edit chain-anchored frames (`Series`/`Photoshoot`).
    pub anchor_image: Option<PathBuf>,
    /// Optional `(left, top, right, bottom)` crop applied to the anchor (`portrait_crop_box` for portrait).
    pub anchor_crop: Option<(u32, u32, u32, u32)>,
    /// Set iff an anchor from frame 0 is attached to this frame (equals frame 0 `job_id`).
    pub anchor_source_job_id: Option<String>,
    /// Input reference image paths for this job (lazy-decoded inside the runner per job).
    pub input_refs: Vec<PathBuf>,
    /// Extra reference paths (Edit/BatchEdit anchor appended at end only when refs count `< 3`).
    pub extra_refs: Vec<PathBuf>,
    /// Style string recorded in recipe.
    pub style: String,
    /// Slug of primary plan mode recorded in recipe.
    pub mode: String,
    /// Localized series mode label recorded in recipe.
    pub series_mode: String,
    /// Anchor policy recorded in recipe.
    pub anchor_mode: AnchorMode,
    /// Directory where this frame's outputs are written.
    pub output_dir: PathBuf,
}

/// Result returned by one `PhotoRunner::render` call (output files already written by runner).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedImage {
    /// Unique image record identifier stored in recipe.
    pub id: String,
    /// Owning job identifier.
    pub job_id: String,
    /// Final path of the written PNG file.
    pub path: PathBuf,
    /// Path of the written thumbnail when thumbnail generation succeeded.
    pub thumb_path: Option<PathBuf>,
    /// Rendered image width in pixels.
    pub width: u32,
    /// Rendered image height in pixels.
    pub height: u32,
    /// Elapsed render time in milliseconds for this frame.
    pub duration_ms: u64,
}

/// Per-frame summary recorded in `SeriesOutcome`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedImageMeta {
    /// Image record identifier referenced by anchored followers.
    pub id: String,
    /// Job identifier of the completed frame.
    pub job_id: String,
    /// Path to the generated main PNG file.
    pub path: PathBuf,
    /// Optional path to the thumbnail PNG file.
    pub thumb_path: Option<PathBuf>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Zero-based index of this image in batch order.
    pub index_in_batch: u32,
    /// Batch seed shared by frames in the batch.
    pub batch_seed: u64,
    /// Concrete per-frame seed used for noise initialization.
    pub seed: u64,
    /// Measured wall duration of the frame render in milliseconds.
    pub duration_ms: u64,
}

/// Terminal status of a series run (completed items are always preserved).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeriesStatus {
    /// All planned frames completed without cancellation.
    Completed,
    /// One or more frames failed with non-cancellation errors while others completed.
    Partial,
    /// Series stopped early due to cancellation request.
    Cancelled,
}

/// Outcome of `run_photo_series` with completed items and non-fatal per-frame failures.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeriesOutcome {
    /// Overall terminal status of the series run.
    pub status: SeriesStatus,
    /// Metadata of frames that completed successfully in execution order.
    pub items: Vec<GeneratedImageMeta>,
    /// Per-item failure records collected without aborting remaining frames.
    pub failures: Vec<ItemFailure>,
}
