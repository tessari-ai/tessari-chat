//! LSP stdio client: `Content-Length` framing, JSON-RPC routing, session pool and diagnostics.

pub mod diagnostics;
pub mod error;
pub mod framing;
pub mod install;
mod install_recipe;
pub mod pool;
pub mod position;
pub mod servers;
pub mod session;
mod session_io;
mod session_poll;
mod session_util;
pub mod uri;

pub use diagnostics::{CheckStatus, DiagnosticItem, DiagnosticSeverity, DocumentCheckOutcome};
pub use error::{LspError, LspResult};
pub use install::{
    install_lsp_server, install_lsp_server_with, managed_binary_path, probe_server_binary,
    LspInstallDeps, LspServerKind,
};
pub use pool::{
    LspPool, LspPoolConfig, LspSessionApi, LspSessionFactory, PostEditCheckOutcome,
    PostEditCheckRequest, RealLspSessionFactory,
};
pub use position::PositionEncoding;
pub use servers::{BinaryOverrides, LanguageFamily};
pub use session::{LspSession, ServerCaps, SessionStartSpec, SessionTimeouts};
