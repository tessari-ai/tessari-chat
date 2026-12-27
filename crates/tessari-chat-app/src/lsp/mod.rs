//! LSP feature module: post-edit diagnostics glue and user-click server install bridge.

mod diagnostics;
mod install;
#[cfg(test)]
mod install_bridge_tests;

pub(crate) use diagnostics::{maybe_run_post_edit_lsp_check, PostEditToolCall};

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
