//! Engine boundary: pluggable inference backends.

pub mod attachments;
mod capabilities;
mod engine;
mod events;
mod placement;
mod request;
pub mod tool_draft;

pub use attachments::PreparedAttachment;
pub use capabilities::{DrafterSpec, EngineCapabilities, PerformanceMode};
pub use engine::Engine;
pub use events::EngineEvent;
pub use placement::{CacheType, GpuLayers, MemoryPlacement};
pub use request::{ChatRequest, ReasoningEffort, ToolSpec};
pub use tool_draft::ToolDraft;
