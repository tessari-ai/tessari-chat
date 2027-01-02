//! Header stats: live throughput and context occupancy figures (top row).

use gpui::{
    div, px, AnyElement, FontWeight, InteractiveElement, IntoElement, ParentElement, Styled,
};
use gpui_component::h_flex;

use crate::app::AppState;
use crate::theme::Theme;

pub(crate) fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or_default()
}

/// Semantic color for top-bar throughput (`white` on dark palettes, `text_primary` on light).
pub(crate) fn top_bar_tps_color(theme: &Theme) -> gpui::Hsla {
    if theme.palette.is_dark() {
        gpui::white()
    } else {
        theme.colors.text_primary
    }
}

pub(super) const TOP_BAR_TPS_BADGE_W_PX: f32 = 112.0;
pub(super) const TOP_BAR_TPS_FONT_PX: f32 = 13.0;

pub(super) fn top_bar_model_font_px() -> f32 {
    14.0
}

pub(super) fn top_bar_stats_for_rate(rate: f64, theme: &Theme) -> AnyElement {
    h_flex()
        .gap(px(theme.space_3))
        .items_center()
        .child(
            div()
                .id("top-bar-tps")
                .debug_selector(|| "top-bar-tps".to_string())
                .w(px(TOP_BAR_TPS_BADGE_W_PX))
                .flex_none()
                .flex()
                .items_center()
                .justify_end()
                .text_size(px(TOP_BAR_TPS_FONT_PX))
                .text_color(top_bar_tps_color(theme))
                .font_weight(FontWeight::MEDIUM)
                .child(
                    div()
                        .id("top-bar-tps-value")
                        .debug_selector(|| "top-bar-tps-value".to_string())
                        .text_right()
                        .child(crate::views::chat_chrome::model::format_tps_rate(rate)),
                ),
        )
        .into_any_element()
}

/// Live throughput figure for the global top bar (context meter lives above composer).
pub(super) fn top_bar_stats(state: &AppState, theme: &Theme) -> AnyElement {
    let rate = crate::views::chat_chrome::model::top_bar_tps_rate(state, now_millis());
    top_bar_stats_for_rate(rate, theme)
}

/// Human-readable count for header figures (12345 -> "12.3K").
pub(super) fn format_count(value: u64) -> String {
    if value >= 1000 {
        format!("{:.1}K", value as f64 / 1000.0)
    } else {
        value.to_string()
    }
}

/// Human-readable elapsed time (83000 -> "1m 23s"); sub-minute -> "42s".
pub(super) fn format_elapsed(millis: i64) -> String {
    let seconds = millis.max(0) / 1000;
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    }
}

fn format_context_m(value: u64) -> String {
    let cents = (u128::from(value)
        .saturating_mul(100)
        .saturating_add(500_000))
        / 1_000_000u128;
    let whole = cents / 100u128;
    let frac = cents % 100u128;
    if frac == 0 {
        format!("{whole}M")
    } else if frac.is_multiple_of(10u128) {
        let tenth = frac / 10u128;
        format!("{whole}.{tenth}M")
    } else {
        format!("{whole}.{frac:02}M")
    }
}

/// Context capacity/occupancy label with clean K (<1M) and M (>=1M, or rounded 1000K) tiers.
/// Pure integer half-up rounding (no floats, no narrowing casts); non-context counts keep `format_count`.
pub(super) fn format_context_tokens(value: u64) -> String {
    if value < 1_000 {
        return value.to_string();
    }
    if value >= 1_000_000 {
        return format_context_m(value);
    }
    if value >= 100_000 {
        let k = (u128::from(value).saturating_add(500)) / 1_000u128;
        if k >= 1_000u128 {
            return format_context_m(value);
        }
        return format!("{k}K");
    }
    let tenths = (u128::from(value).saturating_mul(10).saturating_add(500)) / 1_000u128;
    let whole = tenths / 10u128;
    let rem = tenths % 10u128;
    if rem == 0 {
        format!("{whole}K")
    } else {
        format!("{whole}.{rem}K")
    }
}

/// Shared `used / window` pair label for context meters (header and monitor).
pub(super) fn context_pair_label(used: u64, window: u64) -> String {
    format!(
        "{} / {}",
        format_context_tokens(used),
        format_context_tokens(window)
    )
}

/// Label for context-size presets expressed in K (`1024` -> `1M`, `1536` -> `1.5M`).
pub(super) fn context_label(k: u32) -> String {
    let tokens = if k >= 1024 {
        u64::from(k).saturating_mul(1_000_000) / 1024
    } else {
        u64::from(k).saturating_mul(1_000)
    };
    format_context_tokens(tokens)
}

/// Meter label plus bar-fill percent (bar capped at 100, label percent rounded consistently with tokens).
pub(crate) fn context_meter_label(used: u64, window: u64, estimated: bool) -> (String, u64, u64) {
    let w = window.max(1);
    let raw = (u128::from(used).saturating_mul(100) + u128::from(w) / 2) / u128::from(w);
    let pct = u64::try_from(raw).unwrap_or(u64::MAX);
    let bar_pct = pct.min(100);
    let used_str = if estimated {
        format!("~{}", format_context_tokens(used))
    } else {
        format_context_tokens(used)
    };
    let label = format!(
        "Context: {used_str} / {} ({pct}%)",
        format_context_tokens(window)
    );
    (label, pct, bar_pct)
}

#[cfg(test)]
mod tests {
    use super::{format_count, format_elapsed};

    #[test]
    fn format_count_scales_thousands() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(28_800), "28.8K");
        assert_eq!(format_count(262_144), "262.1K");
    }

    #[test]
    fn format_elapsed_splits_minutes_and_seconds() {
        assert_eq!(format_elapsed(400), "0s");
        assert_eq!(format_elapsed(83_000), "1m 23s");
        assert_eq!(format_elapsed(163_000), "2m 43s");
    }
}

#[cfg(test)]
mod context_grad_tests {
    use super::{context_label, format_context_tokens};

    #[test]
    fn context_tokens_boundaries_graduate_cleanly_k_to_m() {
        let cases: [(u64, &str); 14] = [
            (0, "0"),
            (999, "999"),
            (1_000, "1K"),
            (32_000, "32K"),
            (32_768, "32.8K"),
            (99_999, "100K"),
            (100_000, "100K"),
            (131_072, "131K"),
            (262_144, "262K"),
            (999_499, "999K"),
            (999_999, "1M"),
            (1_000_000, "1M"),
            (2_000_000, "2M"),
            (2_097_152, "2.1M"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                format_context_tokens(input),
                expected,
                "format_context_tokens({input}) mismatch"
            );
        }
    }

    #[test]
    fn context_tokens_one_mib_formats_as_clean_one_point_oh_five_m() {
        assert_eq!(format_context_tokens(1_048_576), "1.05M");
        assert!(!format_context_tokens(1_048_576).contains("K"));
        let max_str = format_context_tokens(u64::MAX);
        assert!(max_str.ends_with('M') && !max_str.contains("1000K"));
    }

    #[test]
    fn context_label_presets_and_m_tier_have_no_truncation_or_1025k() {
        assert_eq!(context_label(16), "16K");
        assert_eq!(context_label(384), "384K");
        assert_eq!(context_label(1024), "1M");
        let lbl_1025 = context_label(1025);
        assert!(
            lbl_1025.ends_with('M') && lbl_1025 != "1025K",
            "unexpected 1025 label: {lbl_1025}"
        );
        assert_eq!(context_label(1536), "1.5M");
        assert_ne!(context_label(1200), "1M");
        assert!(context_label(1200).ends_with('M'));
    }
}

#[cfg(test)]
mod context_pair_shared_tests {
    use super::{context_pair_label, format_context_tokens};

    #[test]
    fn context_pair_label_matches_format_context_tokens_for_one_mib() {
        let pair = context_pair_label(1_024, 1_048_576);
        assert_eq!(
            pair,
            format!("{} / {}", format_context_tokens(1_024), "1.05M")
        );
        assert_eq!(pair, "1K / 1.05M");
    }
}
