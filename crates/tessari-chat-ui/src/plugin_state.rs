//! UI-facing plugin view-model items and overview snapshots.

/// Tab on the Settings Plugins screen (`page_tab_button` Server style).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PluginsTab {
    /// Installed plugins list and per-plugin actions.
    #[default]
    Installed,
    /// Added marketplaces and their entries.
    Marketplaces,
    /// Install/link forms for the three install methods.
    AddPlugin,
}

impl PluginsTab {
    /// Tab label on the shared tab strip.
    pub fn label(self) -> &'static str {
        match self {
            Self::Installed => "Installed",
            Self::Marketplaces => "Marketplaces",
            Self::AddPlugin => "Add plugin",
        }
    }

    /// ASCII slug for ids and debug selectors.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Installed => "installed",
            Self::Marketplaces => "marketplaces",
            Self::AddPlugin => "add",
        }
    }

    /// All tabs in display order.
    pub fn all() -> [Self; 3] {
        [Self::Installed, Self::Marketplaces, Self::AddPlugin]
    }
}

/// Per-skill summary inside a plugin detail view.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginSkillInfo {
    /// Full namespaced name `<plugin>:<skill>`.
    pub name: String,
    /// Skill description.
    pub description: String,
    /// Effective enabled state (plugin active and skill row enabled).
    pub enabled: bool,
}

/// Per-hook-rule or command-hook entry summary inside plugin detail.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookItemInfo {
    /// Stable item key (rule id or `<event>#<idx>`).
    pub key: String,
    /// Short label (`<plugin>:<key>`).
    pub label: String,
    /// Detail text (event/command summary and trust note).
    pub detail: String,
    /// Per-item enabled flag (not disabled individually).
    pub enabled: bool,
}

/// Per-MCP-server summary inside plugin detail.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McpItemInfo {
    /// Local MCP server key inside plugin.
    pub key: String,
    /// Full namespaced server name `<plugin>:<server>`.
    pub name: String,
    /// Per-server enabled flag (`!disabled_mcp_keys.contains(key)`).
    pub enabled: bool,
}

/// One installed or registered plugin as shown on the Settings Plugins screen.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginItem {
    /// Registry key (plugin folder path).
    pub id: String,
    /// Plugin namespace name.
    pub name: String,
    /// Human display name.
    pub display_name: String,
    /// Short description.
    pub description: String,
    /// Version label (may be empty).
    pub version: String,
    /// Origin label text (`managed_folder`, `git`, `external`, `marketplace`).
    pub origin: String,
    /// Plugin directory path on disk.
    pub plugin_dir: String,
    /// Master enable state.
    pub enabled: bool,
    /// Whether plugin is a git checkout with pull updates.
    pub is_git: bool,
    /// Git repository URL if cloned (userinfo redacted).
    pub repo_url: Option<String>,
    /// Whether external command hooks are trusted.
    pub trust_command_hooks: bool,
    /// Whether updated capabilities await user review.
    pub pending_capability_review: bool,
    /// Skills count.
    pub skills_count: usize,
    /// Commands count.
    pub commands_count: usize,
    /// MCP servers count.
    pub mcp_servers_count: usize,
    /// Declarative hook rules count.
    pub declarative_hooks_count: usize,
    /// External command hooks count.
    pub command_hooks_count: usize,
    /// Non-fatal parse/scan warnings.
    pub warnings: Vec<String>,
    /// Last load/install error text.
    pub last_error: Option<String>,
    /// Namespaced skill names preview.
    pub skills_preview: Vec<String>,
    /// Slash command preview strings `/<plugin>:<cmd>`.
    pub commands_preview: Vec<String>,
    /// Namespaced MCP names `<plugin>:<server>`.
    pub mcp_names: Vec<String>,
    /// Per-skill detail items.
    pub skill_items: Vec<PluginSkillInfo>,
    /// Declarative hook rule items.
    pub hook_rule_items: Vec<HookItemInfo>,
    /// External command hook items.
    pub command_hook_items: Vec<HookItemInfo>,
    /// Plugin MCP server items.
    pub mcp_items: Vec<McpItemInfo>,
}

/// One marketplace plugin entry for UI display.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MarketplaceEntryItem {
    /// Entry name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Version label.
    pub version: String,
    /// Source label text.
    pub source_label: String,
    /// Whether entry can be installed.
    pub supported: bool,
    /// Reason shown for unsupported entries.
    pub unsupported_reason: Option<String>,
}

/// Marketplace item with its entries for UI display.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MarketplaceItem {
    /// Marketplace manifest name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Root directory against which relative sources resolve.
    pub local_root: String,
    /// Whether marketplace is a git clone updated via pull.
    pub is_git: bool,
    /// Parsed entries.
    pub entries: Vec<MarketplaceEntryItem>,
}

/// Active plugin slash command advertised in chat palette.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginCommandItem {
    /// Full command name `<plugin>:<local_name>` (without leading `/`).
    pub name: String,
    /// Description.
    pub description: String,
    /// Optional argument hint.
    pub argument_hint: Option<String>,
    /// Owning plugin id.
    pub plugin_id: String,
    /// Owning plugin name.
    pub plugin_name: String,
    /// Local command name without plugin prefix.
    pub local_name: String,
}

/// Atomic snapshot of plugins, marketplaces and active plugin commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginOverviewData {
    /// Non-archived installed plugins (enabled and disabled).
    pub plugins: Vec<PluginItem>,
    /// Added marketplaces.
    pub marketplaces: Vec<MarketplaceItem>,
    /// Slash commands of ACTIVE (enabled, non-archived) plugins.
    pub commands: Vec<PluginCommandItem>,
    /// Global master switch for all plugin hooks (default `true`; skills/commands unaffected).
    pub hooks_enabled: bool,
}

impl Default for PluginOverviewData {
    fn default() -> Self {
        Self {
            plugins: Vec::new(),
            marketplaces: Vec::new(),
            commands: Vec::new(),
            hooks_enabled: true,
        }
    }
}
