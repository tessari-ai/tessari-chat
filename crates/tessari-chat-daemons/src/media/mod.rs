//! Media session host, bounded worker actor and cross-engine GPU memory arbiter.

mod actor;
pub mod arbiter;
pub mod commands;
mod exec;
pub mod gate;
pub mod memory_policy;
mod runner;
pub mod state;
pub mod worker;

pub use arbiter::{AcquireOutcome, ArbiterEvent, MediaArbiter, MediaSessionClass, ResidentMedia};
pub use commands::{ControlCommand, LoadRequestSpec, MediaEvent};
pub use gate::{
    CallbackChatMemoryGate, ChatMemoryGate, EngineHandleMemoryGate, GateFuture,
    ManagedChatEngineSlot,
};
pub use memory_policy::{
    can_evict_session, eviction_plan, policy_for_system_ram, ChatSessionInfo, EvictPolicy,
    EvictionPlan, IdleTtl, MemoryPolicy,
};
pub use state::HostSnapshot;
pub use worker::{
    spawn_media_host, BackendLoader, MediaChannelEnds, MediaChannels, MediaHostHandle, MediaWorker,
};

#[cfg(test)]
mod factorytests;

#[cfg(test)]
mod admission_tests;
#[cfg(test)]
mod host_tests;
#[cfg(test)]
mod race_tests;
#[cfg(test)]
mod testkit;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod timer_tests;
