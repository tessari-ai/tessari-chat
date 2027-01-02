//! Right-side collapsible browser and local site preview panel.

mod controller;
mod native;
pub(crate) mod policy;
mod toolbar;
mod view;

pub use native::NativePreviewCommand;
pub use native::NativePreviewRect;
pub use native::NativePreviewWebView;
pub(crate) use toolbar::{icon_button, preview_toggle_button, IconButtonSpec};
pub(crate) use view::preview_panel_element;

#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod support;
#[cfg(test)]
mod test_store;
#[cfg(test)]
mod tests;
