//! Post-edit LSP settings card module (UI card, helpers and window tests).

mod card;
mod paths;

pub(crate) use card::lsp_diagnostics_card;

#[cfg(test)]
#[path = "window_tests.rs"]
mod window_tests;
