//! Window views: sidebar rail, conversation surface, models, composer-first empty state.

pub(crate) mod chat_chrome;
mod chat_msg_search;
mod chat_tree;
pub(crate) mod chat_typography;
mod cloud_actions;
#[cfg(test)]
mod cloud_catalog_window_tests;
#[cfg(test)]
mod cloud_manage_security_window_tests;
#[cfg(test)]
mod cloud_manage_window_tests;
#[cfg(test)]
mod cloud_page_window_tests;
mod cloud_provider_form;
mod cloud_providers_inputs;
mod cloud_providers_view;
#[cfg(test)]
mod cloud_subscription_window_tests;
mod command_palette_view;
#[cfg(test)]
mod compact_bridge_window_tests;
#[cfg(test)]
mod compact_queue;
#[cfg(test)]
mod compact_sweep_window_tests;
pub mod compaction;
#[cfg(test)]
mod copy_action_tests;
pub mod db_error;
mod engines;
#[cfg(test)]
mod ext_tools_window_tests;
#[cfg(test)]
mod fake_cloud_store;
#[cfg(test)]
mod fake_store_fixtures;
pub mod glass;
#[cfg(test)]
mod hooks_master;
pub(crate) mod image_preview;
#[cfg(test)]
mod issue3_context_window_tests;
mod launch_cloud_tab;
#[cfg(test)]
mod launch_cloud_window_tests;
mod lsp;
mod mcp_actions;
#[cfg(test)]
mod mcp_tabs_consistency_window_tests;
pub mod media;
#[cfg(test)]
mod model_companions_window_tests;
mod model_tab_views;
mod models;
mod monitor;
pub(crate) mod pack_catalog;
mod page_tabs;
#[cfg(test)]
mod pg2p_plugins_window_tests;
#[cfg(test)]
mod plugins_window_store;
#[cfg(test)]
mod plugins_window_store_core;
pub mod preview_panel;
pub(crate) mod project_folder;
pub(crate) mod queue_edit;
mod root;
mod search;
#[cfg(test)]
mod search_companions_window_tests;
mod search_options;
pub(crate) mod send_queue_popover;
mod server_actions;
mod server_activity;
mod server_config;
mod server_connect;
mod server_tools_view;
#[cfg(test)]
mod server_tools_window_tests;
mod server_view;
#[cfg(test)]
mod server_window_tests;
mod settings;
mod settings_appearance;
mod settings_downloads;
mod settings_mcp;
mod settings_mcp_form;
mod settings_mcp_kv;
mod settings_mcp_market;
mod settings_mcp_market_inputs;
mod settings_mcp_tools_panel;
mod settings_models_dir;
mod settings_plugin_detail;
mod settings_plugins;
mod settings_plugins_actions;
mod settings_plugins_card;
mod settings_plugins_forms;
mod settings_plugins_widgets;
pub(crate) mod settings_rows;
mod settings_ssh;
mod settings_ssh_add;
mod settings_ssh_bridge;
mod sidebar;
mod sidebar_busy;
#[cfg(test)]
mod sidebar_busy_window_tests;
pub(crate) mod sidebar_marquee;
#[cfg(test)]
mod sidebar_marquee_window_tests;
pub(crate) mod sidebar_popover;
#[cfg(test)]
mod sidebar_popover_window_tests;
mod skills_plugin_blocks;
mod skills_view;
mod ssh_location_view;
pub(crate) mod startup_restore;
pub(crate) mod stats;
mod strata_family_view;
pub(crate) mod switch_controls;
#[cfg(test)]
mod tasklist_window_tests;
#[cfg(test)]
mod test_store;
mod tool_blocks_view;
mod tool_findings_view;
mod tool_presenter_views;
#[cfg(test)]
mod tool_presenters_window_tests;
mod tool_table_view;
mod user_question_card;
#[cfg(test)]
mod w12_plugin_button_style_tests;
#[cfg(test)]
mod w12_plugin_folder_picker_tests;
#[cfg(test)]
mod w4_live_card_tests;
#[cfg(test)]
mod w4_skill_card_tests;
#[cfg(test)]
mod w4_tool_test_support;
#[cfg(test)]
mod w6_keymap_tests;
#[cfg(test)]
mod w6_paste_more_tests;
#[cfg(test)]
mod w7_duration_tests;
#[cfg(test)]
mod w7_project_row_tests;
#[cfg(test)]
mod w8e6_search_tests;
mod widgets;

pub use compaction::{estimate_context_tokens, CompactChatReport, CompactionProgressEvent};
pub use models::{Accelerators, LoadPreset, ModelCompanionItem, ModelListItem};
pub use root::{ChatStore, DownloadEvent, RootView, StreamEvent};
pub use widgets::{icon_lead, icon_trail};

#[cfg(test)]
pub(crate) mod queue_window_store;
#[cfg(test)]
pub(crate) mod ssh_window_store;
#[cfg(test)]
pub(crate) mod strategy_window_store;
pub(crate) mod worktree_strategy_view;

#[cfg(test)]
mod ui_scroll_isolation_window_tests;

#[cfg(test)]
mod composer_popover_window_tests;

#[cfg(test)]
mod chat_turn_recovery_window_tests;

#[cfg(test)]
mod w2_chat_ux_window_tests;

#[cfg(test)]
mod pg1_settings_tests;

#[cfg(test)]
mod chat_mode_window_tests;
#[cfg(test)]
mod w3_chips_polish_window_tests;

#[cfg(test)]
mod downloads_modal_window_tests;

#[cfg(test)]
mod engine_choice_window_tests;

#[cfg(test)]
mod strata_engine_window_tests;

#[cfg(test)]
mod ui_system_tests;
pub(crate) mod workspace_panel;
