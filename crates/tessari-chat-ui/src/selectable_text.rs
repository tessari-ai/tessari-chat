//! Pure drag-vs-click bubble guard and selectable label builder.

use gpui::{Pixels, Point, Styled};

/// Clean click toggles bubble collapse; drag selection (movement > 5px) must not.
pub fn bubble_click_toggles_collapse(down: Point<Pixels>, up: Point<Pixels>) -> bool {
    let dx = f32::from(up.x - down.x);
    let dy = f32::from(up.y - down.y);
    (dx * dx + dy * dy).sqrt() <= 5.0
}

/// Plain-text run label that joins window text selection with explicit text color.
pub fn selectable_plain_text(text: String, color: gpui::Hsla) -> gpui_component::label::Label {
    gpui_component::label::Label::new(text)
        .selectable(true)
        .text_color(color)
        .w_full()
}
