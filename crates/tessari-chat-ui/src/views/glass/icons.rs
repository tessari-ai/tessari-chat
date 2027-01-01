//! Canonical monochrome Outline SVG icon element (`R-003` single outline family).

use gpui::{px, svg, Hsla, Styled};

use crate::tool_icons::icon_bytes;

/// Shared monochrome outline SVG icon tinted by semantic token `color` (explicit `.text_color` for GPUI `Svg`).
pub fn ui_icon(stem: &str, size: f32, color: Hsla) -> gpui::Svg {
    svg()
        .data(icon_bytes(stem))
        .w(px(size))
        .h(px(size))
        .flex_none()
        .text_color(color)
}
