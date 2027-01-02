//! Pure drag session types and pointer delta width math.

use crate::app_settings::clamp_sidebar_width_bounds;

/// Non-drag button and arrow-key width step in logical pixels.
pub(crate) const SIDEBAR_WIDTH_STEP_PX: f32 = 16.0;

/// Active pointer drag session on `sidebar-resize-handle`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SidebarDragSession {
    /// Window X coordinate (logical px) where the drag started.
    pub(crate) start_x_px: f32,
    /// Sidebar width in logical px at drag start (restored on cancel).
    pub(crate) start_width_px: f32,
}

/// Pure next width for a pointer X delta in logical pixels (clamped `220..=480`).
pub(crate) fn drag_width_for_pointer(start_width_px: f32, delta_px: f32) -> f32 {
    clamp_sidebar_width_bounds(start_width_px + delta_px)
}
