//! Cross-modality bounded image decoding and PNG recipe storage helpers.

#[cfg(feature = "video")]
pub mod container;
mod decode;
pub mod png_store;
pub mod recipe;

#[cfg(feature = "video")]
pub use container::{extract_video_frame, probe_video, VideoProbe};

pub use decode::{
    decode_image_bounded, decode_image_with_limits, decode_rgb_white_composited, rgba_to_white_rgb,
    DEFAULT_MAX_ALLOC_BYTES, DEFAULT_MAX_DIM,
};
pub use png_store::{read_recipe_png, save_recipe_png, SavedPngPaths};
pub use recipe::{
    now_unix_ms, sha256_file_hex, EngineIdentity, ImageRecipe, LoraIdentity, ModelIdentity,
    RECIPE_SCHEMA_VERSION,
};

#[cfg(test)]
mod test_decode;
#[cfg(test)]
mod test_png_store;
#[cfg(test)]
mod test_recipe;
