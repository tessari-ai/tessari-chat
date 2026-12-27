//! tessari-chat constants: every magic value with its unit and reason.

pub mod lsp_dir;
pub mod models_dir;

/// Application display name.
pub const APP_NAME: &str = "Tessari Chat";

/// macOS bundle identifier (App Store Connect: ai.tessari.macos.chat).
pub const BUNDLE_ID: &str = "ai.tessari.macos.chat";

/// Semantic version of the application (single source: workspace manifest).
pub const APP_VERSION: &str = "0.0.1";

/// Default root of all application data (database, models).
/// The models directory is user-configurable in settings; this is the default only.
pub const DEFAULT_DATA_ROOT: &str = ".tessari.ai/tessari-chat";

/// Directory (under the data root) holding the TessariKV database.
pub const DB_DIR: &str = "db";

/// Default directory (under the data root) holding downloaded models.
pub const DEFAULT_MODELS_DIR: &str = "models";

/// Environment variable overriding the data root (development override).
pub const DATA_ROOT_ENV: &str = "TESSARI_CHAT_DATA_ROOT";

/// Directory (under the data root) holding user-installed skills.
pub const SKILLS_DIR: &str = "skills";

/// Directory (under the data root) holding installed inference engines.
pub const ENGINES_DIR: &str = "engines";

/// Directory (under the data root) holding app-managed LSP server installations.
pub const LSP_DIR: &str = "lsp";

/// TessariKV keyspace names, resolved once at open.
pub const CHATS_KEYSPACE: &str = "chats";
pub const MESSAGES_KEYSPACE: &str = "messages";
pub const PROJECTS_KEYSPACE: &str = "projects";
pub const SETTINGS_KEYSPACE: &str = "settings";
pub const SKILLS_KEYSPACE: &str = "skills";
pub const ENGINES_KEYSPACE: &str = "engines";
pub const MODEL_SETTINGS_KEYSPACE: &str = "model_settings";
pub const MCP_SERVERS_KEYSPACE: &str = "mcp_servers";
pub const CLOUD_PROVIDERS_KEYSPACE: &str = "cloud_providers";
pub const SSH_HOSTS_KEYSPACE: &str = "ssh_hosts";
pub const PLUGINS_KEYSPACE: &str = "plugins";

/// Page size for storage scans (entries per scan call).
pub const SCAN_PAGE_LIMIT: usize = 256;

/// llama.cpp releases API (binary builds live on rolling `b<N>` tags).
pub const LLAMACPP_RELEASES_API: &str =
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10";

/// llama.cpp release asset suffix for macOS Apple Silicon prebuilt builds.
pub const LLAMACPP_MACOS_ASSET_SUFFIX: &str = "-bin-macos-arm64.tar.gz";

/// Cache lifetime for the release-check answer (seconds).
pub const RELEASE_CHECK_TTL_SECS: u64 = 300;

/// Timeout for the post-install `--version` smoke run (seconds).
pub const SMOKE_RUN_TIMEOUT_SECS: u64 = 30;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_root_layout_is_stable() {
        assert_eq!(DEFAULT_DATA_ROOT, ".tessari.ai/tessari-chat");
        assert_eq!(DB_DIR, "db");
        assert_eq!(DEFAULT_MODELS_DIR, "models");
    }
}
