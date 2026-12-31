//! Qwen3-VL text and vision encoder modules for Qwen-Image-2.1 conditioning.

mod attention;
mod config;
mod embed;
mod encode;
mod key_plan;
mod model;
mod norm;
mod paths;
mod position;
mod preprocess;
mod resize;
pub(crate) mod rows;
mod stream;
mod text_layer;
mod tokenizer;
mod vision;

pub use config::{TeLoadEvent, TeTextConfig, TeVisionConfig, TextConditioning};
pub use model::Qwen3VlEncoder;
pub use position::{compute_mrope_position_ids, text_rope_cos_sin};
pub use preprocess::{
    build_patch_values, py_round_ties_even, smart_resize, PreprocessedImages, TE_IMAGE_FACTOR,
    TE_MAX_PIXELS, TE_MERGE_SIZE, TE_MIN_PIXELS, TE_PATCH_SIZE,
};
pub use tokenizer::{
    build_t2i_text, build_ti2i_text, build_tokenized_prompt, expand_image_placeholders,
    TeTokenizer, TokenizedPrompt,
};

#[cfg(test)]
mod key_plan_tests;
#[cfg(test)]
mod patch_tests;
#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod smoke_tests;
#[cfg(test)]
mod test_embed;
#[cfg(test)]
mod test_key_plan_call;
#[cfg(test)]
mod test_mrope_axis;
#[cfg(test)]
mod test_norm;
#[cfg(test)]
mod test_position;
#[cfg(test)]
mod test_preprocess;
#[cfg(test)]
mod test_rows;
#[cfg(test)]
mod test_stream;
#[cfg(test)]
mod test_tokenizer;
#[cfg(test)]
mod text_layer_tests;
