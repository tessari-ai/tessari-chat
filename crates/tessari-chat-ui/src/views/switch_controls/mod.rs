//! Shared iOS-style switch and Android-style `Chat | Coding` segmented control.

mod chat_mode_segment;
mod ios_switch;
pub(crate) mod model;

pub(crate) use chat_mode_segment::render_chat_mode_segment;
pub(crate) use ios_switch::{ios_switch, ios_track};
