//! tessari-chat storage: domain-first persistence behind services.

mod error;
mod storage;

pub mod chats;
pub mod cloud_providers;
pub mod engines;
pub mod lifecycle;
pub mod mcp_servers;
pub mod model_settings;
pub mod plugins;
pub mod settings;
pub mod skills;
pub mod ssh_hosts;

pub use error::{Error, Result};
pub use storage::Storage;
