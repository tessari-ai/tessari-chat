//! LoRA adapter pair and model-level adapter/diff collections.

use std::collections::BTreeMap;

use candle_core::Tensor;

/// One non-merging low-rank adapter: down `[rank, in]`, up `[out, rank]`, combined `scale`.
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    /// Down-projection (`lora_A`/`lora_down`) matrix `[rank, in]`.
    pub down: Tensor,
    /// Up-projection (`lora_B`/`lora_up`) matrix `[out, rank]`.
    pub up: Tensor,
    /// Multiplier `strength * (alpha / rank)` applied to LoRA residual.
    pub scale: f32,
}

/// Accounting statistics over all tensors in a LoRA file (sums to `total_tensors`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LoraStats {
    /// Total number of tensors classified in the source.
    pub total_tensors: usize,
    /// Number of matched down/up LoRA adapter pairs.
    pub lora_pairs: usize,
    /// Number of explicit `.alpha` scalar tensors consumed.
    pub alpha_count: usize,
    /// Number of `.diff_b` bias delta tensors classified.
    pub bias_diff_count: usize,
    /// Number of `.diff` weight/norm delta tensors classified.
    pub weight_diff_count: usize,
}

/// Parsed LoRA model collections keyed by target checkpoint tensor names.
#[derive(Clone, Debug, Default)]
pub struct LoraModel {
    /// Target linear weight tensor name (`<stem>.weight`) -> ordered adapters to sum.
    pub adapters: BTreeMap<String, Vec<LoraAdapter>>,
    /// Target bias tensor name (`<stem>.bias`) -> additive bias diff.
    pub bias_diffs: BTreeMap<String, Tensor>,
    /// Target norm/weight tensor name (`<stem>.weight`) -> additive weight diff.
    pub weight_diffs: BTreeMap<String, Tensor>,
    /// Accounting counts over all classified source tensors.
    pub stats: LoraStats,
}

impl LoraModel {
    /// Adapters targeting the given linear weight tensor name.
    pub fn adapters_for_weight(&self, weight_tensor_name: &str) -> Vec<LoraAdapter> {
        self.adapters
            .get(weight_tensor_name)
            .cloned()
            .unwrap_or_default()
    }

    /// Finds LoRA bias delta matching a target bias tensor name.
    pub fn bias_diff_for_bias(&self, bias_tensor_name: &str) -> Option<Tensor> {
        self.bias_diffs.get(bias_tensor_name).cloned()
    }

    /// Finds LoRA weight delta matching a target weight tensor name.
    pub fn weight_diff_for_weight(&self, weight_tensor_name: &str) -> Option<Tensor> {
        self.weight_diffs.get(weight_tensor_name).cloned()
    }

    /// Whether the model contains zero adapters and zero deltas.
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty() && self.bias_diffs.is_empty() && self.weight_diffs.is_empty()
    }
}
