//! tessari-chat infrastructure: external clients and managed sidecars. No domain logic.

mod error;

pub mod downloader;
pub mod engines;
pub mod gguf_meta;
pub mod git_worktree;
pub mod hf;
pub mod lsp;
pub mod mcp;
pub mod models_companions;
pub mod models_discovery;
pub mod plugins;
pub mod preview;
pub mod pty;
pub mod server;
pub mod skills;
pub mod ssh_config;
pub mod ssh_transport;
pub mod tools;

pub use error::{Error, Result};
