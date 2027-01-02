//! tessari-chat UI: GPUI views over the typed application state.

mod error;
#[cfg(test)]
mod issue3_tps_tests;
pub mod theme;
pub mod views;
#[doc(hidden)]
pub use views::preview_panel::{NativePreviewCommand, NativePreviewRect, NativePreviewWebView};

mod app;
pub mod app_settings;
pub mod cloud_state;
#[cfg(test)]
mod cloud_subscription_reducer_tests;
pub mod commands;
pub mod commands_plugin;
#[cfg(test)]
mod commands_plugin_tests;
pub mod composer_keymap;
pub(crate) mod copy_actions;
pub mod download_history;
pub mod duration_badge;
pub mod engine_choice;
pub(crate) mod launch_cloud_form_rules;
pub(crate) mod launch_cloud_reducer;
pub mod launch_cloud_state;
#[cfg(test)]
mod launch_cloud_state_tests;
pub(crate) mod markdown_table;
pub mod mcp_kv;
#[cfg(test)]
mod mcp_kv_tests;
pub mod mcp_market;
#[cfg(test)]
mod mcp_market_add_state_tests;
#[cfg(test)]
mod mcp_market_tests;
pub mod mcp_state;
#[cfg(test)]
mod mcp_state_tests;
pub mod mcp_tools_panel;
#[cfg(test)]
mod mcp_tools_panel_tests;
pub mod menu_density;
#[cfg(test)]
mod menu_density_tests;
pub(crate) mod model_companion_options;
pub mod model_packs;
pub mod model_tabs;
pub mod paste_block;
pub mod plugin_state;
pub mod project_row;
pub mod provider_icons;
pub mod selectable_text;
pub mod send_queue;
#[cfg(test)]
mod send_queue_tests;
pub mod server_integrations_state;
#[cfg(test)]
mod server_integrations_tests;
pub mod server_state;
#[cfg(test)]
mod server_state_tests;
pub mod sidebar_marquee;
#[cfg(test)]
mod sidebar_marquee_tests;
pub mod sidebar_popover;
#[cfg(test)]
mod sidebar_popover_tests;
pub mod sidebarcontrol;
pub mod skill_toggle;
#[cfg(test)]
mod skill_toggle_tests;
pub mod ssh_state;
#[cfg(test)]
mod ssh_state_tests;
pub mod strata_update;
pub mod tasklist_command;
pub mod terminal;
pub mod tool_blocks;
pub mod tool_diff;
pub mod tool_icons;
pub mod tool_presenters;
pub mod uipanelbridge;
pub mod user_questions;
#[cfg(test)]
mod w8c_tests;
#[cfg(test)]
mod w8d_tests;
#[cfg(test)]
mod w8e2_tests;
#[cfg(test)]
mod w8e3_tests;
pub mod worktree_strategy;
#[cfg(test)]
mod worktree_strategy_tests;

pub use app::{
    ActiveDownload, AppState, CatalogFileInfo, ComposerEffort, ComposerMode, DeleteSubject,
    EngineItem, Message, ModelLoadSettings, ModelSearchItem, RenameSubject, SkillItem, SkillsTab,
    TaskItem,
};
pub use app_settings::{
    AppSettings, AppearanceSettings, ChatFontSize, ComposerDefaults, ContextFillAction,
    ContextSettings, LspDiagnosticsSettings,
};
pub use error::{Error, Result};
pub use launch_cloud_state::{
    card_padding_px, cloud_tab_transition_ms, DESIGN_VARIANCE, MOTION_INTENSITY, VISUAL_DENSITY,
};
pub use mcp_state::{
    McpFormDraft, McpFormField, McpPageMsg, McpPageState, McpServerRowData, McpTestReport,
    McpTestTarget,
};
pub use server_integrations_state::{IntegrationToolDto, ToolConnectOutcome};
pub use server_state::{
    ActivityFilter, ActivityRowStatus, ActivityStatsData, ConnectTab, RequestRowData,
    ServerDraftField, ServerSettingsData, ServerSnapshot, ServerSnippetsData, ServerStatusData,
    ServerTab,
};
pub use user_questions::{
    UserQuestionAnswer, UserQuestionCard, UserQuestionItem, UserQuestionOption, UserQuestionPrompt,
};
pub use views::{estimate_context_tokens, CompactChatReport, CompactionProgressEvent};

#[cfg(test)]
mod queue_nonhang_tests;
