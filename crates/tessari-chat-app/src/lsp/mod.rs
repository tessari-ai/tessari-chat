//! LSP feature module: post-edit diagnostics glue and user-click server install bridge.

mod diagnostics;
mod install;

pub(crate) use diagnostics::{maybe_run_post_edit_lsp_check, PostEditToolCall};
pub(crate) use install::install_lsp_servers_at;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
