//! Dense Qwen3 decoder-only language models shared by condition text encoding and code planning.

pub(crate) mod blocks;
pub(crate) mod loader;
pub(crate) mod math;
pub(crate) mod qwen3;

pub use self::blocks::Qwen3LayerWeights;
pub use self::qwen3::{
    qwen3_06b_config, qwen3_2b_config, KvCache, Qwen3Config, Qwen3Model, Qwen3Weights,
};

#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod tests;
