//! Semantic chat typography tokens (`P1-F` — calibrated by user live screenshots).

/// Smallest text inside tool cards (details, code/diff lines, table cells, presenter bodies) and timers.
pub(crate) fn tool_detail_px() -> f32 {
    12.5
}

/// Tool group summary, Thinking header and status label size (below 14px body text).
pub(crate) fn tool_summary_px() -> f32 {
    12.5
}

/// Chat service/meta labels (assistant usage stats line).
pub(crate) fn service_meta_px() -> f32 {
    12.5
}

/// Bottom composer status strip meta text size (`Context` meter, phase line, Tasks pill).
pub(crate) fn bottom_bar_meta_px() -> f32 {
    12.0
}

/// Composer text input font size.
pub(crate) fn composer_input_px() -> f32 {
    16.0
}

/// Settings caption/description text size.
pub(crate) fn settings_caption_px() -> f32 {
    13.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p1f_chat_typography_tokens_calibrated_sizes() {
        assert_eq!(tool_detail_px(), 12.5);
        assert_eq!(tool_summary_px(), 12.5);
        assert_eq!(service_meta_px(), 12.5);
        assert_eq!(bottom_bar_meta_px(), 12.0);
        assert_eq!(composer_input_px(), 16.0);
        assert_eq!(settings_caption_px(), 13.0);
        assert!(tool_detail_px() < 14.0, "tool font below body 14px");
    }
}
