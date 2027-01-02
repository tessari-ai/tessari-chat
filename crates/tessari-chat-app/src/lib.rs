//! Binary support library: composition root types.

#[cfg(test)]
mod agent_autonomy;
#[cfg(test)]
mod attachment_stream;
#[cfg(test)]
mod b6_subagent_tests;
#[cfg(test)]
mod b6_support;
#[cfg(test)]
mod b6_workflow_tests;
mod child_agent;
pub(crate) mod cloud_bridge;
#[cfg(test)]
mod cloud_bridge_tests;
#[cfg(test)]
mod cloud_context_window_issue3_tests;
#[cfg(test)]
mod cloud_engine_guard_tests;
#[cfg(test)]
mod cloud_engine_store_tests;
#[cfg(test)]
mod cloud_engine_test_support;
#[cfg(test)]
mod cloud_engine_tools_store_tests;
#[cfg(test)]
mod cloud_kimi_bridge_tests;
#[cfg(test)]
mod cloud_models_store_tests;
#[cfg(test)]
mod cloud_subscription_bridge_tests;
pub mod command_queue;
#[cfg(test)]
mod context_budget_hook_tests;
pub mod data_layout;
mod delegation_loop;
mod error;
#[cfg(test)]
mod hook_bgv_fixture_tests;
#[cfg(test)]
mod hook_bgv_live_tests;
mod hook_command_batch;
mod hook_delivery;
mod hook_runtime;
#[cfg(test)]
mod hook_test_support;
#[cfg(test)]
mod hook_worker_more_tests;
#[cfg(test)]
mod hook_worker_tests;
#[cfg(test)]
mod hooks_switch;
mod loop_guard;
mod lsp;
pub(crate) mod mcp_bridge;
#[cfg(test)]
mod mcp_bridge_tests;
pub mod mcp_manager;
#[cfg(test)]
mod mcp_manager_fixtures;
#[cfg(test)]
mod mcp_manager_http_fixture;
#[cfg(test)]
mod mcp_manager_oauth_tests;
#[cfg(test)]
mod mcp_manager_stdio_env_tests;
#[cfg(test)]
mod mcp_manager_tests;
pub mod mcp_tool_prefs;
#[cfg(test)]
mod mcp_tool_prefs_tests;
pub mod mcp_tools;
#[cfg(test)]
mod mcp_tools_tests;
pub mod media;
mod plugin_fs;
mod plugin_git;
#[cfg(test)]
mod plugin_git_tests;
mod plugin_install;
#[cfg(test)]
mod plugin_install_tests;
mod plugin_market_install;
mod plugin_marketplace;
#[cfg(test)]
mod plugin_marketplace_tessari_tests;
mod plugin_overview;
mod plugin_sync;
#[cfg(test)]
mod plugin_w4_mcp_tests;
#[cfg(test)]
mod plugin_w4_test_support;
#[cfg(test)]
mod plugin_w4_tests;
mod ptybridge;
pub mod runtime;
#[cfg(test)]
mod send_queue_stream_tests;
mod server_bridge;
#[cfg(test)]
mod skill_gate_tests;
pub mod startup_db;
pub mod store;
#[cfg(test)]
mod store_mcp_market_tests;
#[cfg(test)]
mod store_mcp_restart_tests;
#[cfg(test)]
mod store_mcp_tests;
#[cfg(test)]
mod store_mcp_tool_prefs_tests;
#[cfg(test)]
mod tessari_first_plugin_tests;
pub(crate) mod tool_dispatch;
pub(crate) mod uipanelport;

#[cfg(test)]
mod data_layout_tests;
#[cfg(test)]
mod remote_ssh_stream_tests;
#[cfg(test)]
mod remote_ssh_turn_tests;
#[cfg(test)]
mod remote_test_support;
mod remote_turn;
#[cfg(test)]
mod ssh_bridge_tests;
#[cfg(test)]
mod store_dual_root_discovery_tests;
#[cfg(test)]
mod store_models_dir_tests;
#[cfg(test)]
mod stream_error_survival_tests;
mod subagents;
pub(crate) mod tool_batch;
pub(crate) mod tool_gate;
mod tool_spill;
#[cfg(test)]
mod turn_efficiency_b_tests;
#[cfg(test)]
mod turn_efficiency_tests;
mod workflow_bridge_util;
mod workflow_runner;
#[cfg(test)]
mod worktree_bridge_tests;
#[cfg(test)]
mod worktree_stream_tests;
mod worktree_turn;

pub use error::{Error, Result};
pub use mcp_manager::{McpHealthState, McpManager, McpServerHealth};
pub use runtime::{bridge, tokio_runtime};
pub use store::{llama_server_binary, ActiveEngine, StorageServices, StorageStore};

#[cfg(test)]
mod w5_parity_tests;

#[cfg(test)]
mod w8d_tests;

#[cfg(test)]
mod w8e2_tests;

#[cfg(test)]
mod w8e3_tests;

#[cfg(test)]
mod w8e5_tests;

#[cfg(test)]
mod w8e6_tests;

#[cfg(test)]
mod appearance_tests;
