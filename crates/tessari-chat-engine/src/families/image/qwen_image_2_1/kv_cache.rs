//! Prefix KV cache data types, execution mode and prefix segment metadata.

use candle_core::Tensor;

use crate::error::{Error, Result};

/// Prefix KV cache execution mode (`None` full joint, `Extract` prefill+store, `Cached` target-only decode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheMode {
    /// No cache read or write.
    None,
    /// Prefill whole joint sequence and store prefix K/V per layer.
    Extract,
    /// Recompute target queries only using stored prefix K/V.
    Cached,
}

/// Per-layer cached post-RoPE prefix key and value tensors of shape `[1, heads, prefix_len, head_dim]`.
#[derive(Clone, Debug, Default)]
pub struct LayerKvCache {
    pub(crate) kv: Option<(Tensor, Tensor)>,
}

/// Per-transformer-layer prefix KV cache container (`Vec` of per-layer entries).
#[derive(Clone, Debug, Default)]
pub struct PrefixKvCache {
    pub(crate) layers: Vec<LayerKvCache>,
}

impl PrefixKvCache {
    /// Allocate an empty cache for `num_layers` transformer blocks.
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); num_layers],
        }
    }

    /// Number of layer slots in this cache.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the cache has zero layer slots.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Drop all stored layer K/V tensors while keeping layer slots allocated.
    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.kv = None;
        }
    }

    /// Number of layers whose K/V cache entry is populated.
    pub fn populated_count(&self) -> usize {
        self.layers.iter().filter(|l| l.kv.is_some()).count()
    }
}

/// Contiguous prefix segment `(start, end, is_text)` over joint positions `[0, prefix_len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixSegment {
    /// Segment start position (inclusive).
    pub start: usize,
    /// Segment end position (exclusive).
    pub end: usize,
    /// Whether segment consists of text tokens (`image_id < 0`).
    pub is_text: bool,
}

/// Split `[0, prefix_len)` into runs of equal `image_ids` (adjacent images stay distinct blocks).
pub fn prefix_segments(image_ids: &[i64], prefix_len: usize) -> Result<Vec<PrefixSegment>> {
    if prefix_len == 0 || prefix_len > image_ids.len() {
        return Err(Error::validation(
            "prefix_len must be in 1..=image_ids.len()",
        ));
    }
    let prefix_ids = &image_ids[..prefix_len];
    let mut out = Vec::new();
    let mut start = 0usize;
    for idx in 1..=prefix_len {
        if idx == prefix_len || prefix_ids[idx] != prefix_ids[start] {
            out.push(PrefixSegment {
                start,
                end: idx,
                is_text: prefix_ids[start] < 0,
            });
            start = idx;
        }
    }
    Ok(out)
}
