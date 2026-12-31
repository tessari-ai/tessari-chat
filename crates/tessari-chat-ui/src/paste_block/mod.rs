//! Numbered large-paste chips in composer with lossless send reconstruction (C17 / CB-17).

pub mod model;
pub(crate) mod view;

pub use model::{PasteBlock, PasteBlockModel};

#[cfg(test)]
mod tests;
