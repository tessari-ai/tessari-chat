//! Pure spacing and non-color weight mappings for bottom sidebar and `More` menu.

use gpui::FontWeight;

use crate::theme::Theme;

/// Card outer inset in pixels (`Theme.space_1`).
pub fn outer_inset_px(t: &Theme) -> f32 {
    t.space_1
}

/// Row vertical padding equivalent per side in pixels (`Theme.space_1`).
pub fn row_py_px(t: &Theme) -> f32 {
    t.space_1
}

/// Row horizontal padding in pixels (`Theme.space_2`).
pub fn row_px_px(t: &Theme) -> f32 {
    t.space_2
}

/// Gap between icon slot and label in pixels (`Theme.space_2`).
pub fn icon_label_gap_px(t: &Theme) -> f32 {
    t.space_2
}

/// Gap between adjacent `More` card rows in pixels (`Theme.space_1`).
pub fn card_gap_px(t: &Theme) -> f32 {
    t.space_1
}

/// Vertical divider margin token in pixels (`Theme.space_1`).
pub fn divider_my_px(t: &Theme) -> f32 {
    t.space_1
}

/// Vertical gap between bottom bar rows in pixels (`Theme.space_1`).
pub fn menu_container_gap_px(t: &Theme) -> f32 {
    t.space_1
}

/// Inner text slot height in pixels (`space_4 + space_1` = 20px, definite so Taffy does not stretch it).
pub fn slot_inner_box_height_px(t: &Theme) -> f32 {
    t.space_4 + t.space_1
}

/// Fixed icon slot width in pixels (`Theme.space_4` = 16px).
pub fn icon_slot_px(t: &Theme) -> f32 {
    t.space_4
}

/// Fixed right chevron slot width in pixels (`Theme.space_3` = 12px).
pub fn right_slot_px(t: &Theme) -> f32 {
    t.space_3
}

/// Exact bottom bar row height in pixels (`2*space_1 + 2*space_3` = 32px).
pub fn bottom_row_height_px(t: &Theme) -> f32 {
    2.0 * row_py_px(t) + 2.0 * t.space_3
}

/// Exact `More` item row height in pixels (matches the 32px bottom row height on `Theme` tokens).
pub fn more_row_height_px(t: &Theme) -> f32 {
    bottom_row_height_px(t)
}

/// Minimum allowed row height floor in pixels (`2*space_3 + space_1` = 28px).
pub fn min_row_height_floor_px(t: &Theme) -> f32 {
    2.0 * t.space_3 + t.space_1
}

/// Expected outer height of the 5-row bottom bar in pixels.
pub fn expected_bottom_nav_height_px(t: &Theme) -> f32 {
    5.0 * bottom_row_height_px(t) + 4.0 * menu_container_gap_px(t)
}

/// Expected height of the 4-item `More` card (without Chats, C18) including 1px borders in pixels.
pub fn expected_more_card_height_px(t: &Theme) -> f32 {
    4.0 * more_row_height_px(t) + 3.0 * card_gap_px(t) + 2.0 * outer_inset_px(t) + 2.0
}

/// Non-color font weight for selected vs unselected menu rows (`R-003`).
pub fn nav_row_font_weight(selected: bool) -> FontWeight {
    if selected {
        FontWeight::BOLD
    } else {
        FontWeight::NORMAL
    }
}
