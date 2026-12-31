//! Chat domain: conversation aggregate and message model.

mod chat;
mod chat_mode;
mod execution_strategy;
mod message;
mod project;

pub mod draft;
pub mod fork;
pub mod history;
pub mod revert;
pub mod search;

pub use chat::{Chat, UNTITLED_CHAT};
pub use chat_mode::ChatMode;
pub use execution_strategy::{resolve_strategy_working_dir, ExecutionStrategy, StrategyRouteError};
pub use message::{ChatMessage, Role};
pub use project::ChatProject;
