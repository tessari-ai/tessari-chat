//! Tracks context occupancy visible to plugin hook `context_pct_gte` conditions.

/// Tracks prompt occupancy for hook context conditions across agent rounds.
///
/// Provider `prompt_tokens` is a per-round prompt snapshot that some providers
/// report as `0` on individual rounds. This budget anchors on positive provider
/// reports and carries unreported growth so hooks never see a false 0% drop.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct HookContextBudget {
    reported_prompt: u64,
    growth_since_report_est: u64,
}

impl HookContextBudget {
    /// Records a completed model round's reported prompt tokens and output size.
    pub(crate) fn record_model_round(
        &mut self,
        reported_prompt_tokens: u64,
        assistant_text: &str,
        reasoning: &str,
        tool_calls_args_json: &str,
    ) {
        if reported_prompt_tokens > 0 {
            self.reported_prompt = reported_prompt_tokens;
            self.growth_since_report_est = 0;
        }
        let raw_delta = tessari_chat_ui::estimate_context_tokens(assistant_text)
            .saturating_add(tessari_chat_ui::estimate_context_tokens(reasoning))
            .saturating_add(tessari_chat_ui::estimate_context_tokens(
                tool_calls_args_json,
            ));
        self.growth_since_report_est = self
            .growth_since_report_est
            .saturating_add(super::policy::calibrated_token_estimate(raw_delta));
    }

    /// Records a tool result added to history after the current round's prompt.
    pub(crate) fn record_tool_result(&mut self, tool_output: &str) {
        self.growth_since_report_est =
            self.growth_since_report_est
                .saturating_add(super::policy::calibrated_token_estimate(
                    tessari_chat_ui::estimate_context_tokens(tool_output),
                ));
    }

    /// Seeds an initial baseline from `estimate` once per turn if no non-zero
    /// provider prompt size has anchored the budget yet. `estimate` is lazy.
    pub(crate) fn ensure_seeded(&mut self, estimate: impl FnOnce() -> u64) {
        if self.reported_prompt == 0 && self.growth_since_report_est == 0 {
            self.reported_prompt = estimate();
        }
    }

    /// Resets the budget after a successful compaction to the compacted estimate.
    pub(crate) fn reset_after_compaction(&mut self, after_tokens_est: u64) {
        self.reported_prompt = after_tokens_est;
        self.growth_since_report_est = 0;
    }

    /// Current prompt occupancy estimate in tokens (never drops on a zero-usage round).
    pub(crate) fn current_tokens(&self) -> u64 {
        self.reported_prompt
            .saturating_add(self.growth_since_report_est)
    }
}
