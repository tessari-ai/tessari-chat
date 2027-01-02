//! LSP feature module: post-edit diagnostics glue and user-click server install bridge.

mod diagnostics;
mod install;
#[cfg(test)]
mod install_bridge_tests;
#[cfg(test)]
#[expect(
    clippy::cloned_ref_to_slice_refs,
    reason = "rootlifecycle assertion body from first assert! to EOF is byte-locked to RED snapshot bset(&[code_canon.clone()]) expressions"
)]
mod rootlifecycle;
mod roots;
#[cfg(test)]
mod rootstest;

pub(crate) use diagnostics::{maybe_run_post_edit_lsp_check, PostEditToolCall};
pub(crate) use roots::{enter_turn_lsp_roots, is_lsp_coding_chat, ActiveLspHandle};

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
