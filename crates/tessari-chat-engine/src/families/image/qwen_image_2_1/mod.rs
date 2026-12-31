//! Qwen-Image-2.1 single-stream DiT: 3D mRoPE, block-causal SDPA, prefix KV cache and LoRA.

mod attention;
mod block;
mod config;
mod dit;
mod joint;
mod kv_cache;
mod mask;
mod rope;
mod sdpa;
mod time;
mod weights;

pub use config::DiTConfig;
pub use dit::{DiTForwardInput, Qwen21DiT};
pub use kv_cache::{KvCacheMode, PrefixKvCache};

#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod test_cache;
#[cfg(test)]
mod test_config;
#[cfg(test)]
mod test_sdpa_mem;
#[cfg(test)]
mod test_strict;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
