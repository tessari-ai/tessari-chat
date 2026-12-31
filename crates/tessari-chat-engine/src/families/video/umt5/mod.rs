//! UMT5-XXL FP8 scaled text encoder and offline `tokenizers` prompt tokenizer (`feature = "video"`).

mod blocks;
mod config;
mod encoder;
mod tokenizer;
mod weights;

#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod math_tests;
#[cfg(test)]
mod stream_tests;
#[cfg(test)]
mod tests;

pub use self::config::Umt5Config;
pub use self::encoder::Umt5Encoder;
pub use self::tokenizer::{EncodedPrompt, Umt5Tokenizer, SPICE_MODEL_SHA256};
pub use self::weights::e4m3fn_to_f32;
