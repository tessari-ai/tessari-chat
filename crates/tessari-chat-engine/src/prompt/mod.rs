//! Prompt, composition, photoshoot/series/collage and prompt-builder domain rules.
//!
//! Pure deterministic Rust ported from the user's generation project with golden
//! fixtures generated directly by executing the reference AST functions.

pub mod anchor;
pub mod composition;
pub mod data;
pub mod guide_en;
pub mod guide_ru;
pub mod jobs;
pub mod package;
mod parser;
pub mod presets;
pub mod shots;
pub mod video;

pub use anchor::{portrait_crop_box, should_chain_anchor, AnchorMode};
pub use composition::{centered_negative_suffix, neutralize_centered_prompt};
pub use jobs::{
    build_photo_jobs, edit_full_prompt, generate_full_prompt, photo_slot_texts,
    recompose_job_prompt, validate_batch_image_count, validate_edit_image_count, PhotoJobPlanInput,
    PhotoSeriesMode,
};
pub use package::{
    build_prompt_composer_messages, parse_prompt_package, photo_jobs_for_package, GuideLang,
    PackageTab, PhotoPromptPackage, PromptComposerMessages,
};
pub use presets::{auto_latent_size, find_size_dims, find_video_duration_frames, find_video_size};
pub use shots::{composition_rule_for_slot, shot_for_slot};
pub use video::{build_video_prompt, RuleSelection, VideoPromptInput};

#[cfg(test)]
mod tests_golden;
#[cfg(test)]
mod tests_package;
#[cfg(test)]
mod tests_package_reject;
#[cfg(test)]
mod tests_rules;
