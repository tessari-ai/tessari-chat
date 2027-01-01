//! Chat persistence domain.

#[cfg(test)]
mod chat_mode_binding_tests;
mod entity;
#[cfg(test)]
mod memory;
#[cfg(test)]
mod project_default_dir_tests;
#[cfg(test)]
mod remote_target_tests;
mod repository;
mod service;
mod tessarikv;
#[cfg(test)]
mod updated_at_invariant_tests;
#[cfg(test)]
mod worktree_binding_tests;

pub(crate) use entity::{ChatEntity, MessageEntity, ProjectEntity};
#[cfg(test)]
pub(crate) use memory::MemoryChatRepository;
pub(crate) use repository::ChatRepository;
pub use service::ChatService;
pub(crate) use tessarikv::TessariKvChatRepository;

/// Options for the chats/messages keyspaces (small metadata payloads,
/// point-lookup friendly).
pub(crate) fn keyspace_options() -> ::tessarikv::KeyspaceOptions {
    ::tessarikv::KeyspaceOptions::point_lookup()
}

#[cfg(test)]
mod epoch_guard_tests;
