//! Pure todo popup item marker, hover-scroll and expand height state helpers (CB-04 / C04).

/// Returns `(glyph, use_success_color)` for task status marker (`✓` with t.success for done).
pub fn todo_item_marker(done: bool) -> (&'static str, bool) {
    if done {
        ("✓", true)
    } else {
        ("○", false)
    }
}

fn to_u16(v: u64) -> u16 {
    u16::try_from(v).unwrap_or(u16::MAX)
}

/// Pure hover marquee horizontal scroll offset (px): triangle wave between 0 and overflow width.
pub fn marquee_offset_px(
    elapsed_ms: u64,
    text_chars: usize,
    viewport_chars: usize,
    reduced_motion: bool,
) -> f32 {
    if reduced_motion || viewport_chars == 0 || text_chars <= viewport_chars {
        return 0.0;
    }
    let overflow_chars = text_chars.saturating_sub(viewport_chars).min(10_000);
    let overflow_px = f32::from(to_u16(overflow_chars.try_into().unwrap_or(10_000))) * 4.0;
    let half_period_ms = overflow_chars
        .try_into()
        .unwrap_or(10_000u64)
        .saturating_mul(30)
        .clamp(400, 3000);
    let full_period = half_period_ms.saturating_mul(2).max(1);
    let phase = elapsed_ms % full_period;
    let forward = if phase <= half_period_ms {
        phase
    } else {
        full_period.saturating_sub(phase)
    };
    let half_u16 = to_u16(half_period_ms);
    let fwd_u16 = to_u16(forward);
    if half_u16 == 0 {
        return 0.0;
    }
    (f32::from(fwd_u16) / f32::from(half_u16)) * overflow_px
}

/// Pure target minimum height (px) of a task row given expansion state.
pub fn row_min_height_px(
    expanded: bool,
    content_chars: usize,
    wrap_chars: usize,
    line_px: f32,
) -> f32 {
    if !expanded || wrap_chars == 0 {
        return line_px;
    }
    let lines = content_chars.div_ceil(wrap_chars).clamp(1, 100);
    let lines_u64: u64 = lines.try_into().unwrap_or(100);
    f32::from(to_u16(lines_u64)) * line_px
}
