//! tessari-chat shared types: typed identifiers and value objects.

mod cloud;
mod cloud_presets;
#[cfg(test)]
mod cloud_subscription_tests;
mod ids;
mod mcp;
pub mod media_models;
mod ssh;

pub use cloud::{
    cloud_model_supports_images, default_cloud_model_id, is_loopback_base_url,
    normalize_kimi_coding_base_url, normalize_preset_base_url, preset_supports_protocol_override,
    CloudModelOption, CloudPreset, CloudProviderDraft, CloudSelection, CuratedModelSeed, KeyCheck,
    ProtocolFamily, CLOUD_SECRET_MASK, CUSTOM_PRESET_ID, DEFAULT_KIMI_MODEL_ID,
};
pub use cloud_presets::{
    cloud_listing_is_public, cloud_preset, cloud_preset_catalog, CLOUD_FEATURED_PRESETS,
    PUBLIC_MODEL_CATALOG_PRESETS,
};
pub use ids::{ChatId, EngineId, MessageId, ProjectId};
pub use mcp::{
    McpAuthMode, McpOAuthTokens, McpServerDraft, McpTransport, OAuthClientConfig, MCP_SECRET_MASK,
};
pub use ssh::{
    validate_host_id, validate_port_u32, validate_remote_target_dir, validate_ssh_host_draft,
    RemoteTarget, SshConfigCandidate, SshHost, SshHostDraft, SshValidationError,
    DEFAULT_SSH_CONNECT_TIMEOUT_SECS, DEFAULT_SSH_PORT, MAX_SSH_LABEL_LEN,
};
