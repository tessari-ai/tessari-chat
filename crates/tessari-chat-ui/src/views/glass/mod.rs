//! Shared Liquid Glass + Apple iPad component helpers (semantic `Theme` tokens only).

mod backing;
mod cards;
mod controls;
mod fields;
mod header;
mod rows;

pub use backing::{composer_plate_style, model_plate_style};
pub use cards::{
    glass_card_shadows, glass_card_style, glass_group_card, glass_outer_card,
    glass_segmented_track, CardStyle,
};
pub use controls::{
    glass_circle_button, glass_pill_switch, glass_squircle_icon_tile, glass_swatch, SwatchSpec,
};
pub use fields::{field_style, glass_field_container, glass_field_label, FieldStyle};
pub use header::{glass_back_header, glass_caps_label, glass_page_header};
pub use rows::{glass_settings_row_shell, hairline_separator};

#[cfg(test)]
mod accents_tests;
#[cfg(test)]
mod plates_tests;
#[cfg(test)]
mod transparency_tests;
