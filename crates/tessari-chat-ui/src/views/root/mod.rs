//! Root window view module: typed state, root render and domain submodules.

use super::engines::engines_panel;
use super::models::{active_model_panel, library_panel, Accelerators, LoadPreset, ModelListItem};
use super::monitor::monitor_panel;
use super::sidebar::sidebar;
use super::stats::{format_count, format_elapsed, now_millis, top_bar_stats};
use crate::app::{AppState, ComposerMenu, DeleteSubject, Message, RenameSubject};
use crate::send_queue::{QueueActionKind, QueueEffect, QueuedItem, SendQueue};
use crate::theme::Theme;
use gpui::{
    div, px, App, AppContext, Context, Entity, Focusable, FontWeight, InteractiveElement,
    IntoElement, ParentElement, Render, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::{
    Enter, Escape, IndentInline, InputEvent, InputState, MoveDown, MoveUp, Textarea, TextareaState,
};
use gpui_component::{h_flex, v_flex};
use std::sync::Arc;
use tessari_chat_core::chats::{Chat, ChatProject};
use tessari_chat_types::{ChatId, ProjectId};

mod chat_fork;
pub(crate) mod chat_scroll;
mod chat_store_api;
#[path = "composer/part1.rs"]
pub(crate) mod composer_1;
#[path = "composer/part2.rs"]
pub(crate) mod composer_2;
#[path = "composer/part3.rs"]
pub(crate) mod composer_3;
#[path = "composer/immediate.rs"]
pub(crate) mod composer_immediate;
#[path = "composer/terminal_banner.rs"]
pub(crate) mod composer_terminal_banner;
#[path = "download_history_ctrl.rs"]
pub(crate) mod download_history_ctrl;
#[path = "engines/part1.rs"]
pub(crate) mod engines_1;
#[path = "engines/part2.rs"]
pub(crate) mod engines_2;
#[path = "engines/pack_engines.rs"]
pub(crate) mod engines_pack;
#[path = "engines/pack_downloads.rs"]
pub(crate) mod engines_pack_downloads;
#[path = "lifecycle/part1.rs"]
pub(crate) mod lifecycle_1;
#[path = "lifecycle/part2.rs"]
pub(crate) mod lifecycle_2;
#[path = "palette/part1.rs"]
pub(crate) mod palette_1;
mod persistence_hooks;
mod project_folder;
mod prompt_nav;
#[path = "queue/part1.rs"]
pub(crate) mod queue_1;
#[path = "render/part1.rs"]
pub(crate) mod render_1;
#[path = "render/root_view.rs"]
pub(crate) mod render_root_view;
mod revert_draft;
#[path = "stream/part1.rs"]
pub(crate) mod stream_1;
#[path = "stream/part2.rs"]
pub(crate) mod stream_2;
#[path = "stream/part3.rs"]
pub(crate) mod stream_3;
mod tasklist;

pub use self::chat_store_api::ChatStore;
pub(crate) use self::composer_1::composer_bar;
pub(crate) use self::composer_2::{composer_chip, composer_menu, folder_bar};
pub(crate) use self::composer_3::{
    composer_placeholder_text, effort_menu, mode_menu, scroll_to_bottom_button,
};
pub(crate) use self::engines_2::engine_for_file;
pub(crate) use self::render_1::{download_badge, downloads_window};
pub(crate) use self::stream_3::stream_event_to_message;

/// Events of a streaming reply.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// A chunk of assistant text.
    Token(String),
    /// A chunk of the model's reasoning (thinking) text.
    Reasoning(String),
    /// Final usage statistics.
    Usage {
        /// Prompt tokens.
        prompt_tokens: u64,
        /// Completion tokens.
        completion_tokens: u64,
        /// Reasoning tokens inside the completion count (0 when the engine
        /// does not break the completion down).
        reasoning_tokens: u64,
    },
    /// The model asked for a tool (it runs next, inside the working dir).
    ToolCall {
        /// Tool name.
        name: String,
        /// What the call targets (file path, command) for the live row.
        target: String,
        /// Full JSON arguments for target label and draft metrics.
        arguments: String,
    },
    /// A tool call finished executing with real outcome.
    ToolFinished {
        /// Tool name.
        name: String,
        /// Bounded output preview for live row expansion.
        output: String,
        /// Whether execution failed.
        failed: bool,
    },
    /// Live bounded draft of a tool call still streaming its arguments.
    ToolDraft {
        /// Stream index (stable identity of this call in the round).
        index: u64,
        /// Tool name so far.
        name: String,
        /// Target file path so far.
        target: String,
        /// UTF-8 bytes of body argument written so far.
        bytes: u64,
        /// Line count of body argument so far.
        lines: u64,
        /// Up to 3 trailing body lines.
        tail: String,
    },
    /// A write tool needs the user's decision (approvals dock).
    ToolApproval {
        /// Approval request id.
        id: String,
        /// Tool name.
        name: String,
        /// Arguments as a JSON object string.
        arguments: String,
    },
    /// Assistant asked the user a batch of questions (`ask_user_question`).
    UserQuestion(crate::user_questions::UserQuestionPrompt),
    /// The model's chat template rejected a reasoning effort and named the
    /// levels it supports; the UI offers exactly these from now on.
    SupportedEfforts(Vec<String>),
    /// The context window is filling up (W-X5 policy from Settings): the
    /// last prompt used `used_pct` percent; `action` says what to do.
    ContextFill {
        /// Percent of the window the last prompt used.
        used_pct: u8,
        /// The configured action.
        action: crate::app_settings::ContextFillAction,
    },
    /// Automatic compaction lifecycle (progress bar, post-compaction estimate).
    CompactionStatus(crate::views::compaction::CompactionProgressEvent),
    /// The model published the live task checklist.
    TodoList(Vec<crate::app::TaskItem>),
    /// Conversation state after persistence.
    Chat(Chat),
    /// Todo checklist published by todo_write for explicit turn chat.
    TodoListFor {
        chat_id: ChatId,
        tasks: Vec<crate::app::TaskItem>,
    },
    /// Non-error notice emitted by a plugin hook (`notify` / hook status).
    PluginHookNotice(String),
    /// Terminal chat lock state emitted by store when locked chat dispatch attempted.
    TerminalChatLocked { chat_id: ChatId, reason: String },
    /// Plain text items steered from pending queue into the active/next model turn.
    SteeredTexts {
        /// Chat that received the steered texts.
        chat_id: ChatId,
        /// Steered text bodies in delivery order.
        texts: Vec<String>,
    },
}

/// Events of a catalog file download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadEvent {
    /// Total bytes expected (0 = unknown).
    Total {
        /// Total bytes.
        total: u64,
    },
    /// Downloaded bytes so far.
    Progress {
        /// Downloaded bytes.
        downloaded: u64,
    },
    /// The file landed on disk.
    Finished,
}

/// Root view: owns the ephemeral UI state and drives the layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnCancelKind {
    Normal,
    UserStop,
    SendNow,
}

pub struct RootView {
    pub(crate) state: AppState,
    pub(crate) sidebar_width_px: f32,
    pub(crate) sidebar_drag: Option<crate::views::sidebar::resize::state::SidebarDragSession>,
    pub(crate) sidebar_handle_focus: gpui::FocusHandle,
    pub(crate) sidebar_width_menu_open: bool,
    pub(crate) media: super::media::page::MediaPanelState,
    pub(crate) store: Arc<dyn ChatStore>,
    pub(crate) composer: Entity<TextareaState>,
    pub(crate) duration_tracker: crate::duration_badge::DurationTracker,
    pub(crate) timer_lifecycle: crate::duration_badge::TimerLifecycle,
    pub(crate) duration_timer_task_active: bool,
    pub(crate) duration_task_gen: u64,
    pub(crate) paste_model: crate::paste_block::PasteBlockModel,
    pub(crate) paste_preview_id: Option<u64>,
    /// System-prompt editor on the Settings screen.
    pub(crate) settings_prompt_input: Entity<TextareaState>,
    pub(crate) mcp_inputs: super::settings_mcp_form::McpFormInputs,
    pub(crate) mcp_market_inputs: super::settings_mcp_market_inputs::McpMarketInputs,
    pub(crate) mcp_kv_rows: super::settings_mcp_kv::KvRowsState,
    pub(crate) mcp_tool_panel: crate::mcp_tools_panel::McpToolPanelState,
    pub(crate) cloud_ui: crate::launch_cloud_state::LaunchCloudState,
    pub(crate) cloud_inputs: super::cloud_providers_inputs::CloudInputs,
    pub(crate) models_dir_input: gpui::Entity<gpui_component::input::InputState>,
    pub(crate) models_dir_pending_input: Option<String>,
    pub(crate) models_dir_error: Option<String>,
    pub(crate) models_dir_busy: bool,
    pub(crate) lsp_install_busy: Option<String>,
    pub(crate) selected_engine_id: Option<String>,
    pub(crate) lsp_install_notes: std::collections::BTreeMap<String, String>,
    pub(crate) plugin_items: Vec<crate::plugin_state::PluginItem>,
    pub(crate) plugin_marketplaces: Vec<crate::plugin_state::MarketplaceItem>,
    pub(crate) plugin_commands: Vec<crate::plugin_state::PluginCommandItem>,
    pub(crate) plugin_detail_id: Option<String>,
    pub(crate) plugins_tab: crate::plugin_state::PluginsTab,
    pub(crate) plugins_error: Option<String>,
    pub(crate) plugins_notice: Option<String>,
    pub(crate) plugin_install_folder_selected: Option<String>,
    pub(crate) plugin_git_url_input: gpui::Entity<gpui_component::input::InputState>,
    pub(crate) plugin_git_ref_input: gpui::Entity<gpui_component::input::InputState>,
    pub(crate) plugin_link_folder_selected: Option<String>,
    pub(crate) plugin_marketplace_input: gpui::Entity<gpui_component::input::InputState>,
    /// The loaded system prompt has not reached the Textarea yet (applied at
    /// render time, where the window is available).
    settings_prompt_dirty: bool,
    /// Shared input for inline-renaming sidebar items.
    pub(crate) rename_input: Entity<InputState>,
    pub(crate) preset: LoadPreset,
    /// Selected context window size in thousands of tokens (models view).
    pub(crate) context_k: u32,
    /// GPU layer offload for the next load (W-X2).
    pub(crate) gpu_layers: tessari_chat_core::engines::GpuLayers,
    /// CPU threads for the next load; 0 = server default (W-X2).
    pub(crate) threads: u32,
    /// Pin the loaded model in RAM for the next load (W-X2).
    pub(crate) mlock: bool,
    /// Whether the effort-menu TOKEN LIMIT section is expanded.
    pub(crate) token_limit_open: bool,
    /// Draft model path for speculative decoding; None = off (W-X1).
    pub(crate) draft_model_path: Option<String>,
    /// How many tokens the drafter proposes per step (W-X1).
    pub(crate) draft_max_tokens: u8,
    /// KV-cache quantization for keys and values (W-X4).
    pub(crate) kv_cache: tessari_chat_core::engines::CacheType,
    /// Flash attention for the next load (W-X4).
    pub(crate) flash_attn: bool,
    /// Untouched model pages may stay on the SSD (memory-map); false keeps
    /// the whole model resident in RAM (W-X4 tiering).
    pub(crate) ssd_spill: bool,
    /// GPU cache in MiB for MoE experts kept in CPU RAM; 0 = off (W-X4).
    pub(crate) moe_cache_mib: u32,
    /// Keep MoE expert tensors in the CPU buffer (W-X4 tiering).
    pub(crate) experts_in_ram: bool,
    /// Strata drafter: DFlash2 block-diffusion instead of MTP.
    pub(crate) dflash2: bool,
    /// Custom context input; a valid value overrides the chips.
    pub(crate) context_custom: Entity<InputState>,
    /// Remote-engine endpoint input (Engines page).
    pub(crate) remote_url_input: Entity<InputState>,
    /// Remote-engine model input (Engines page).
    pub(crate) remote_model_input: Entity<InputState>,
    /// Model row selected on the model page (drives the Load button).
    pub(crate) selected_model_path: Option<String>,
    /// Online catalog search box.
    pub(crate) catalog_search_input: Entity<InputState>,
    pub(crate) server_port_input: Entity<InputState>,
    pub(crate) server_prefix_input: Entity<InputState>,
    pub(crate) server_key_input: Entity<InputState>,
    pub(crate) server_cors_input: Entity<InputState>,
    pub(crate) server_search_input: Entity<InputState>,
    pub(crate) server_tool_search_input: Entity<InputState>,
    pub(crate) server_refreshing: bool,
    pub(crate) server_seq_counter: u64,
    pub(crate) server_polling_started: bool,
    pub(crate) server_tools_loading: bool,
    pub(crate) server_last_synced: [String; 4],
    pub(crate) server_search_synced: String,
    pub(crate) server_tool_search_synced: String,
    /// Scroll handle of the conversation column (auto-stick to the bottom).
    pub(crate) messages_scroll: chat_scroll::ChatScrollHandle,
    pub(crate) messages_list: gpui::ListState,
    pub(crate) messages_list_chat: Option<ChatId>,
    pub(crate) messages_scroll_handler_set: bool,
    pub(crate) active_model_scroll: gpui::ScrollHandle,
    pub(crate) model_menu_scroll: gpui::ScrollHandle,
    pub(crate) draft_menu_scroll: gpui::ScrollHandle,
    pub(crate) context_menu_scroll: gpui::ScrollHandle,
    pub(crate) settings_scroll: gpui::ScrollHandle,
    pub(crate) mcp_tools_list_scroll: gpui::ScrollHandle,
    pub(crate) user_question_scroll: gpui::ScrollHandle,
    pub(crate) tasks_popover_scroll: gpui::ScrollHandle,
    pub(crate) send_queue_list_scroll: gpui::ScrollHandle,
    pub(crate) error_full_text_scroll: gpui::ScrollHandle,
    pub(crate) palette_options_scroll: gpui::ScrollHandle,
    pub(crate) sidebar_marquee: crate::sidebar_marquee::MarqueeState,
    pub(crate) catalog_results_scroll: gpui::ScrollHandle,
    pub(crate) strata_variant_scroll: gpui::ScrollHandle,
    pub(crate) file_select_scroll: gpui::ScrollHandle,
    /// Whether the conversation view auto-sticks to the bottom. Scrolling
    /// up unpins it (the streaming tokens no longer yank the view), scrolling
    /// down or sending a message pins it back.
    stick_to_bottom: bool,
    /// Last rendered message count (detects new messages for auto-scroll).
    pub(crate) seen_message_count: usize,
    /// Highlighted row of the `/` command palette (arrow-key selection).
    pub(crate) palette_index: usize,
    /// Whether the slash command palette popup is open (owns popup search focus).
    pub(crate) palette_open: bool,
    /// Search input inside the command palette popup (first row of the popup).
    palette_search: Entity<InputState>,
    /// Pending initial search text to push into the popup search input in `render`.
    palette_seed: Option<String>,
    /// Per-question custom answer inputs for the open question card.
    pub(crate) user_question_inputs: Vec<Entity<InputState>>,
    /// Prompt id the custom inputs were created for (recreate on new prompt).
    user_question_inputs_for: Option<String>,
    /// Skill instructions to inject into the NEXT stream only (the
    /// `/{skill} args` composer command sets it before re-sending).
    pending_skill: Option<(String, String)>,
    /// In-memory per-`ChatId` send queue (session lifetime).
    pub(crate) send_queue: SendQueue,
    pub(crate) queue_hydrated_chats: std::collections::BTreeSet<tessari_chat_types::ChatId>,
    pub(crate) queue_sync_reqs: std::collections::VecDeque<self::persistence_hooks::QueueSyncReq>,
    pub(crate) queue_sync_running: bool,
    pub(crate) tasks_timer_started: bool,
    pub(crate) prompt_history: tessari_chat_core::chats::history::PromptHistory,
    pub(crate) revert_tracker: tessari_chat_core::chats::revert::RevertTracker,
    pub(crate) chat_msg_search_open: bool,
    pub(crate) chat_msg_search_input: gpui::Entity<gpui_component::input::InputState>,
    pub(crate) sidebar_search_input: gpui::Entity<gpui_component::input::InputState>,
    pub(crate) settings_nav_search: gpui::Entity<gpui_component::input::InputState>,
    pub(crate) chat_msg_search_all_chats: bool,
    pub(crate) chat_msg_search_hits: Vec<super::chat_msg_search::ChatMsgSearchItem>,
    pub(crate) chat_msg_search_target: Option<tessari_chat_types::MessageId>,
    /// Right preview/browser panel state and native `WKWebView` bridge.
    pub(crate) preview_open: bool,
    pub(crate) workspace_panel: crate::views::workspace_panel::WorkspacePanelState,
    pub(crate) terminal_pane: crate::terminal::state::TerminalPaneState,
    pub(crate) terminal_focus: gpui::FocusHandle,
    pub(crate) terminal_factory_override:
        Option<std::sync::Arc<dyn crate::terminal::port::TerminalFactory>>,
    pub(crate) preview_preferred_width: f32,
    pub(crate) preview_url: Option<String>,
    pub(crate) preview_error: Option<String>,
    pub(crate) preview_address: Entity<InputState>,
    pub(crate) preview_pending_address_sync: Option<String>,
    pub(crate) preview_next_action: Option<crate::views::preview_panel::NativePreviewCommand>,
    pub(crate) preview_native: crate::views::preview_panel::NativePreviewWebView,
    pub(crate) ui_panel_bridge: std::sync::Arc<crate::uipanelbridge::UiPanelBridgeHandle>,
    pub(crate) last_attachment_open_intent:
        Option<crate::views::image_preview::AttachmentOpenIntent>,
    pub(crate) draft_stash: tessari_chat_core::chats::draft::DraftStash,
    pub(crate) pending_composer_apply: Option<String>,
    pub(crate) staged_revert_queue_ids:
        std::collections::BTreeMap<tessari_chat_types::ChatId, Vec<u64>>,
    pub(crate) worktree_strategy: crate::worktree_strategy::StrategyUiState,
    pub(crate) pending_chat_mode: Option<tessari_chat_core::chats::ChatMode>,
    pub(crate) project_settings_open: Option<ProjectId>,
    pub(crate) enlarged_image: Option<String>,
    pub(crate) queue_edit_target: Option<(ChatId, u64)>,
    pub(crate) queue_edit_input: Entity<InputState>,
    /// Free-text UI font family input on Appearance settings.
    pub(crate) appearance_font_input: Entity<InputState>,
    /// Last window background blur mode applied to native window (change-only writes).
    pub(crate) applied_window_bg: Option<gpui::WindowBackgroundAppearance>,
    /// Last appearance snapshot projected into `gpui_component::Theme` (change-only sync).
    pub(crate) applied_component_appearance: Option<crate::app_settings::AppearanceSettings>,
    pub(crate) queue_edit_error: Option<String>,
    pub(crate) tps_refresh_seq: u64,
    pub(crate) worktree_git: std::collections::HashMap<ChatId, bool>,
    pub(crate) ssh_ui: crate::ssh_state::SshUiState,
    pub(crate) ssh_inputs: super::settings_ssh::SshInputs,
    /// Chat of the currently streaming turn when known (`None` while idle).
    pub(crate) active_turn_chat: Option<ChatId>,
    pub(crate) compact_in_flight: bool,
    pub(crate) plugins_hooks_enabled: bool,
    /// Why the active turn is being cancelled (explicit Stop vs `Send now`).
    turn_cancel_kind: TurnCancelKind,
    /// Monotonic turn generation so a stale pump never clobbers a newer one.
    reply_gen: u64,
    pub(crate) pending_immediate_sends:
        std::collections::VecDeque<(Option<ChatId>, String, Vec<String>)>,
    /// In-flight download forwarding tasks, keyed by `repo/file`; dropping a
    /// task cancels the download (the store stream aborts on drop).
    download_tasks: std::collections::HashMap<String, gpui::Task<()>>,
    /// Non-running interrupted pack downloads keyed by download key (shows Resume in modal).
    download_errors: std::collections::HashMap<String, String>,
    /// Monotonic revision of active-pack persistence snapshots.
    pack_pending_rev: u64,
    /// Monotonic write revision for DB download history snapshots.
    history_write_rev: u64,
    /// Per-process sequence for unique history entry ids.
    history_id_seq: u64,
    /// Effective models root display string cache for history destination labels.
    models_root_cache: String,
}

impl Render for RootView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_palette_widgets(window, cx);
        self.sync_composer_placeholder(window, cx);
        self.ensure_user_question_inputs(window, cx);
        if self.settings_prompt_dirty {
            // The loaded system prompt reaches the editor here, where the
            // window is available (dispatch has none).
            self.settings_prompt_dirty = false;
            let prompt = self.state.app_settings.system_prompt.clone();
            self.settings_prompt_input
                .update(cx, |input, cx| input.set_value(prompt, window, cx));
        }
        super::settings_mcp_form::sync_mcp_inputs(self, window, cx);
        super::settings_mcp_market_inputs::sync_market_inputs(self, window, cx);
        super::cloud_providers_inputs::sync_cloud_inputs(self, window, cx);
        self.sync_preview_address_input(window, cx);
        if !self.preview_should_mount() || self.preview_overlay_open() {
            self.preview_native.hide();
        }
        self.render_root(window, cx)
    }
}

#[cfg(test)]
mod cmdattachtests;
#[cfg(test)]
mod cmdattspy;
#[cfg(test)]
#[path = "../root_chatfix_tests.rs"]
mod root_chatfix_tests;

#[cfg(test)]
#[path = "../mcp_window_tests.rs"]
mod mcp_window_tests;

#[cfg(test)]
#[path = "../pg3_plugins_window_tests.rs"]
mod pg3_plugins_window_tests;

#[cfg(test)]
#[path = "../pg6_hooks_window_tests.rs"]
mod pg6_hooks_window_tests;

#[cfg(test)]
#[path = "../mcp_restart_window_tests.rs"]
mod mcp_restart_window_tests;

#[cfg(test)]
#[path = "../skill_toggle_window_tests.rs"]
mod skill_toggle_window_tests;

#[cfg(test)]
#[path = "../skill_card_window_tests.rs"]
mod skill_card_window_tests;

#[cfg(test)]
#[path = "../send_queue_window_tests.rs"]
mod send_queue_window_tests;

#[cfg(test)]
#[path = "../send_queue_popover_window_tests.rs"]
mod send_queue_popover_window_tests;

#[cfg(test)]
#[path = "../menu_density_window_tests.rs"]
mod menu_density_window_tests;

#[cfg(test)]
#[path = "../worktree_strategy_window_tests.rs"]
mod worktree_strategy_window_tests;

#[cfg(test)]
#[path = "../mcp_market_window_tests.rs"]
mod mcp_market_window_tests;

#[cfg(test)]
#[path = "../mcp_kv_window_tests.rs"]
mod mcp_kv_window_tests;

#[cfg(test)]
#[path = "../ssh_settings_window_tests.rs"]
mod ssh_settings_window_tests;

#[cfg(test)]
#[path = "../ssh_location_window_tests.rs"]
mod ssh_location_window_tests;

#[cfg(test)]
#[path = "../mcp_tool_panel_window_tests.rs"]
mod mcp_tool_panel_window_tests;

#[cfg(test)]
#[path = "../models_dir_window_tests.rs"]
mod models_dir_window_tests;

#[cfg(test)]
#[path = "../nested_scroll_tests.rs"]
mod nested_scroll_tests;

#[cfg(test)]
#[path = "../user_question_view_tests.rs"]
mod user_question_view_tests;

#[cfg(test)]
#[path = "palette/scroll_tests.rs"]
mod palette_scroll_tests;
#[cfg(test)]
#[path = "../w10_palette_grid_tests.rs"]
mod w10_palette_grid_tests;
#[cfg(test)]
#[path = "../w8_scroll_freeze_window_tests.rs"]
mod w8_scroll_freeze_window_tests;

#[cfg(test)]
mod download_history_record_tests;
#[cfg(test)]
mod pack_downloads_tests;
#[cfg(test)]
mod pack_resume_tests;
#[cfg(test)]
mod pack_test_store;
#[cfg(test)]
mod pack_test_store_logic;
#[cfg(test)]
mod pack_test_ui;
#[cfg(test)]
mod settings_downloads_tests;

#[derive(Clone, Copy)]
pub(crate) struct ErrorBannerStyle {
    pub bg: gpui::Hsla,
    pub text: gpui::Hsla,
    pub rim: gpui::Hsla,
}

pub(crate) fn error_banner_style(theme: &crate::theme::Theme) -> ErrorBannerStyle {
    ErrorBannerStyle {
        bg: theme.colors.surface_overlay,
        text: theme.colors.text_primary,
        rim: theme.colors.error,
    }
}
