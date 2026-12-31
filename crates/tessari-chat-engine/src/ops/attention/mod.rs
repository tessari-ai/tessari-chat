//! Blocked softmax attention with bounded intermediate score memory.

mod chunk;

pub use self::chunk::{chunked_sdpa, plan_sdpa_tiling, SdpaChunkConfig};

#[cfg(test)]
mod budget_tests;
#[cfg(test)]
mod tests;
