//! Monitor view: live system resources and model state (strata-style cards).
//!
//! Sampling lives in one bounded background thread publishing atomics; the
//! renderer reads the latest snapshot per frame — no channels, no executor
//! work on the UI path.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

use gpui::{
    div, px, relative, FontWeight, InteractiveElement, IntoElement, ParentElement,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::theme::Theme;

use super::stats::{context_pair_label, now_millis};
use super::RootView;

/// One resource snapshot: CPU load and system memory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResourceSample {
    /// CPU load in percent (0..=100).
    pub cpu_percent: f32,
    /// Bytes in use across the system.
    pub ram_used: u64,
    /// Total bytes of system memory.
    pub ram_total: u64,
}

static CPU_BITS: AtomicU32 = AtomicU32::new(0);
static RAM_USED: AtomicU64 = AtomicU64::new(0);
static RAM_TOTAL: AtomicU64 = AtomicU64::new(0);
static SAMPLER: OnceLock<()> = OnceLock::new();

/// Starts the sampler once: a 2 s tick refreshing sysinfo into atomics.
///
/// A failed spawn degrades to zeroed samples (cards show 0), never a panic.
fn start_sampler() {
    SAMPLER.get_or_init(|| {
        let _ = thread::Builder::new()
            .name("tessari-monitor".to_string())
            .spawn(|| {
                let mut sys = sysinfo::System::new_all();
                loop {
                    sys.refresh_cpu_usage();
                    sys.refresh_memory();
                    let cpu = sys.global_cpu_info().cpu_usage().clamp(0.0, 100.0);
                    CPU_BITS.store(cpu.to_bits(), Ordering::Relaxed);
                    RAM_USED.store(sys.used_memory(), Ordering::Relaxed);
                    RAM_TOTAL.store(sys.total_memory(), Ordering::Relaxed);
                    thread::sleep(Duration::from_secs(2));
                }
            });
    });
}

/// Latest resource snapshot; starts the sampler on first call.
pub fn snapshot() -> ResourceSample {
    start_sampler();
    ResourceSample {
        cpu_percent: f32::from_bits(CPU_BITS.load(Ordering::Relaxed)),
        ram_used: RAM_USED.load(Ordering::Relaxed),
        ram_total: RAM_TOTAL.load(Ordering::Relaxed),
    }
}

/// Decimal gigabytes for display (25_000_000_000 -> 25.0).
fn gigabytes(bytes: u64) -> f64 {
    bytes as f64 / 1_000_000_000.0
}

/// One metric card: title, big value, caption and an optional fill bar.
fn stat_card(
    title: &str,
    value: String,
    sub: String,
    fraction: Option<f32>,
    hot: bool,
    theme: &Theme,
) -> impl IntoElement {
    let t = theme.colors;
    let mut card = v_flex()
        .flex_1()
        .gap(px(theme.space_2))
        .rounded(px(theme.radius_card))
        .bg(t.surface_raised)
        .border_1()
        .border_color(t.border)
        .p_4()
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(title.to_string()),
        )
        .child(
            div()
                .text_2xl()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child(value),
        )
        .child(div().text_xs().text_color(t.text_secondary).child(sub));
    if let Some(fraction) = fraction {
        let bar_color = if hot { t.error } else { t.accent };
        card = card.child(
            div()
                .w_full()
                .h(px(4.0))
                .rounded(px(2.0))
                .bg(t.border)
                .child(
                    div()
                        .h(px(4.0))
                        .w(relative(fraction.clamp(0.0, 1.0)))
                        .rounded(px(2.0))
                        .bg(bar_color),
                ),
        );
    }
    card
}

pub(super) fn monitor_panel(
    this: &RootView,
    theme: &Theme,
    cx: &mut gpui::Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let sample = snapshot();
    let generating = this.state.streaming.is_some();
    let label = this
        .state
        .engine_label
        .clone()
        .unwrap_or_else(|| "No model loaded".to_string());
    let tok_s = this
        .state
        .streaming
        .as_ref()
        .map(|reply| reply.display_tokens_per_second(now_millis()));
    let used = this
        .state
        .context_occupancy()
        .map(|(used, _estimated)| used)
        .unwrap_or(0);

    v_flex()
        .flex_1()
        .h_full()
        .p_6()
        .gap(px(theme.space_4))
        .child(
            div()
                .text_base()
                .font_weight(FontWeight::SEMIBOLD)
                .child("Monitor"),
        )
        .child(
            h_flex()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("Model state"),
                )
                .child(
                    div()
                        .text_xl()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child(label.clone()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(if generating {
                            t.accent
                        } else {
                            t.text_secondary
                        })
                        .child(if generating {
                            "Generating a reply"
                        } else {
                            "Idle"
                        }),
                ),
        )
        .child(
            h_flex()
                .gap(px(theme.space_3))
                .child(stat_card(
                    "Speed",
                    tok_s
                        .map(|rate| format!("{:.1} tok/s", rate))
                        .unwrap_or_else(|| "—".to_string()),
                    if generating {
                        "Decode now".to_string()
                    } else {
                        "No reply in flight".to_string()
                    },
                    None,
                    false,
                    theme,
                ))
                .child(stat_card(
                    "CPU",
                    format!("{:.0} %", sample.cpu_percent),
                    "Measured · all cores".to_string(),
                    Some(sample.cpu_percent.clamp(0.0, 100.0) / 100.0),
                    sample.cpu_percent > 80.0,
                    theme,
                ))
                .child(stat_card(
                    "System RAM",
                    format!(
                        "{:.1} / {:.1} GB",
                        gigabytes(sample.ram_used),
                        gigabytes(sample.ram_total)
                    ),
                    "Used / total".to_string(),
                    Some(ratio(sample.ram_used, sample.ram_total)),
                    ratio(sample.ram_used, sample.ram_total) > 0.8,
                    theme,
                ))
                .child(stat_card(
                    "Context fill",
                    this.state
                        .context_window
                        .filter(|window| *window > 0)
                        .map(|window| format!("{:.0} %", ratio(used, window) * 100.0))
                        .unwrap_or_else(|| "—".to_string()),
                    this.state
                        .context_window
                        .filter(|window| *window > 0)
                        .map(|window| context_pair_label(used, window))
                        .unwrap_or_else(|| "No model loaded".to_string()),
                    this.state
                        .context_window
                        .filter(|window| *window > 0)
                        .map(|window| ratio(used, window)),
                    false,
                    theme,
                )),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.colors.text_secondary)
                .child("Samples refresh every 2 s; GPU metrics need a Metal bridge (deferred)."),
        )
        .child(
            h_flex()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.colors.text_secondary)
                        .child("Event log"),
                )
                .child(
                    gpui_component::button::Button::new("log-refresh")
                        .outline()
                        .child("Refresh")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            super::RootView::refresh_event_log(this, cx);
                        })),
                ),
        )
        .child(
            v_flex()
                .id("event-log")
                .w_full()
                .flex_1()
                .min_h(px(120.0))
                .overflow_y_scroll()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(theme.colors.border)
                .p_2()
                .gap(px(2.0))
                .children(this.state.event_log.iter().map(|line| {
                    gpui::div()
                        .w_full()
                        .text_xs()
                        .font_family("monospace")
                        .text_color(theme.colors.text_secondary)
                        .child(line.clone())
                })),
        )
}

/// Part-to-whole ratio that degrades to zero on empty totals.
///
/// Display-only fill values: f32 precision is plenty for a bar.
fn ratio(part: u64, whole: u64) -> f32 {
    if whole == 0 {
        0.0
    } else {
        (part as f32 / whole as f32).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{gigabytes, ratio};

    #[test]
    fn gigabytes_scales_decimal() {
        assert_eq!(gigabytes(25_000_000_000), 25.0);
        assert!((gigabytes(20_600_000_000) - 20.6).abs() < 0.01);
    }

    #[test]
    fn ratio_degrades_on_empty_total() {
        assert_eq!(ratio(10, 0), 0.0);
        assert!((ratio(30, 32) - 0.9375).abs() < 0.001);
        assert_eq!(ratio(100, 10), 1.0);
    }
}
