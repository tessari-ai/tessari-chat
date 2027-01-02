//! Application state: typed model, messages and transitions (renderer-free logic).

use std::collections::{HashMap, HashSet};

use tessari_chat_core::chats::{Chat, ChatProject};
use tessari_chat_types::{ChatId, MessageId, ProjectId};

/// What is being inline-renamed in the sidebar, if anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenameSubject {
    /// A conversation title.
    Chat(ChatId),
    /// A project name.
    Project(ProjectId),
}

/// A deletion waiting for the user's confirmation in the modal dialog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeleteSubject {
    /// A conversation (deletes all of its messages with it).
    Chat(ChatId),
    /// A project (its chats become ungrouped).
    Project(ProjectId),
    /// A model file on disk (its absolute path).
    Model(String),
    /// A download history record id (deletes history record only, never files).
    DownloadHistory(String),
}

/// One model from the online catalog (Hugging Face search result).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSearchItem {
    /// Repo id, e.g. `mlx-community/Qwen2.5-7B-Instruct-4bit`.
    pub repo_id: String,
    /// Download count when reported.
    pub downloads: u64,
    /// Likes when reported.
    pub likes: u64,
    /// Last-modified timestamp (ISO) when reported.
    pub last_modified: Option<String>,
}

/// One GGUF file (quant variant) of a catalog repo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogFileInfo {
    /// File name relative to the repo root.
    pub name: String,
    /// Size in bytes when reported (0 = unknown, e.g. LFS blobs).
    pub size_bytes: u64,
}

/// A download in flight (or just finished), keyed by `repo/file`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveDownload {
    /// Key: `repo/file`.
    pub key: String,
    /// Base file name shown in the UI.
    pub file_name: String,
    /// Engine that will run the downloaded model (e.g. llama.cpp).
    pub engine: String,
    /// Downloaded bytes so far.
    pub downloaded: u64,
    /// Total bytes expected, once known.
    pub total: Option<u64>,
    /// Start time (for the average speed).
    pub started_millis: i64,
    /// Whether the file landed on disk.
    pub done: bool,
}

impl ActiveDownload {
    /// Progress in 0.0..=1.0 when the total is known.
    pub fn ratio(&self) -> Option<f64> {
        self.total
            .filter(|total| *total > 0)
            .map(|total| (self.downloaded as f64 / total as f64).clamp(0.0, 1.0))
    }

    /// Average speed in bytes per second since the download started.
    pub fn bytes_per_second(&self, now_millis: i64) -> f64 {
        let elapsed_ms = now_millis.saturating_sub(self.started_millis).max(1);
        self.downloaded as f64 / (elapsed_ms as f64 / 1000.0)
    }
}

/// Typed key identifying a rail control for hover tooltips.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RailItemKey {
    NewChat,
    Library,
    Search,
    Monitor,
    Settings,
    More,
}

impl RailItemKey {
    /// Display label for tooltip text.
    pub fn label(self) -> &'static str {
        match self {
            Self::NewChat => "New chat",
            Self::Library => "Library",
            Self::Search => "Search",
            Self::Monitor => "Monitor",
            Self::Settings => "Settings",
            Self::More => "More",
        }
    }
}

/// Ephemeral UI + view state over the durable domain (chats live in storage).
#[derive(Default)]
pub struct AppState {
    /// Loaded conversations, most recent first.
    pub chats: Vec<Chat>,
    /// Loaded projects, most recently updated first.
    pub projects: Vec<ChatProject>,
    /// Whether the project list has been loaded at least once.
    pub projects_loaded: bool,
    /// Projects whose chat groups are collapsed in the sidebar.
    pub collapsed_projects: HashSet<ProjectId>,
    /// Sidebar item currently being inline-renamed.
    pub renaming: Option<RenameSubject>,
    /// Deletion awaiting confirmation, shown as a modal dialog.
    pub confirm_delete: Option<DeleteSubject>,
    /// Currently open conversation.
    pub current: Option<ChatId>,
    /// Whether user explicitly chose a chat (protects it from background ChatUpserted).
    pub explicit_chat_selection: bool,
    /// Open flyout menu from collapsed rail (chat list or specific project).
    pub rail_flyout: Option<RailFlyout>,
    /// Composer draft (ephemeral).
    pub draft: String,
    /// Composer effort selector (strata tools row).
    pub effort: ComposerEffort,
    /// Reasoning levels the loaded model's chat template supports, learned
    /// from the server's rejection (None = not learned yet, offer all).
    pub supported_efforts: Option<Vec<String>>,
    /// Which settings screen is shown.
    pub settings_screen: SettingsScreen,
    /// The app settings row (context compaction, system prompt, defaults).
    pub app_settings: crate::app_settings::AppSettings,
    /// Composer mode selector (strata tools row).
    pub mode: ComposerMode,
    /// Which composer selector menu is open.
    pub composer_menu: Option<ComposerMenu>,
    /// Messages folded to a one-line preview in the conversation view.
    pub collapsed_messages: HashSet<tessari_chat_types::MessageId>,
    /// Skills registry (all sources), refreshed at load and on demand.
    pub skills: Vec<SkillItem>,
    /// Whether the registry has been loaded at least once.
    pub skills_loaded: bool,
    /// Active skills tab.
    pub skills_tab: SkillsTab,
    /// Installed engines registry, loaded at startup and after each action.
    pub engines: Vec<EngineItem>,
    /// Newest installable llama.cpp build (from the last update check).
    pub engine_latest: Option<String>,
    /// Visible installable build tags (newest first) from the last check.
    pub engine_releases: Vec<(String, u64)>,
    /// Newest manifest-provider versions (provider id -> tag), fetched by
    /// the Engines page check.
    pub provider_tags: Vec<(String, String)>,
    /// An engine install/update/remove/check is running.
    pub engine_busy: bool,
    /// Ollama presence as last probed: (CLI installed, server answering,
    /// served models). Loaded when the Engines page opens.
    pub ollama_status: Option<(bool, bool, Vec<String>)>,
    /// Strata presence as last probed: (CLI installed, binary path, version,
    /// installed model count). Loaded when the Engines page opens.
    pub strata_status: Option<(bool, String, String, usize)>,
    /// Result text of the last managed Strata update check (non-color status line).
    pub strata_update_note: String,
    /// Available newer Strata version to offer installing (None when up to date or unchecked).
    pub strata_update_available_version: Option<String>,
    /// Managed qwen4_fast runtime installed flag, version and latest note.
    pub q4fast_installed: bool,
    pub q4fast_version: String,
    pub q4fast_note: String,
    pub q4fast_update_available: Option<String>,
    /// Managed Basalt runtime installed flag, version and note (platform note when unsupported).
    pub basalt_installed: bool,
    pub basalt_version: String,
    pub basalt_note: String,
    pub basalt_update_available: Option<String>,
    /// Recent app events for the Monitor log (oldest first).
    pub event_log: Vec<String>,
    /// Explicit open/closed overrides of tool groups keyed by group anchor
    /// message id. Absent = group `default_open` (latest open, earlier closed).
    pub tool_group_overrides: HashMap<tessari_chat_types::MessageId, bool>,
    /// Explicitly expanded call-output detail rows (keyed by `ToolCallItem.key`).
    pub tool_row_open: HashSet<String>,
    /// Explicitly expanded persisted `Thinking` blocks (keyed by message id).
    pub reasoning_open_messages: HashSet<tessari_chat_types::MessageId>,
    /// Sidebar search filter (ephemeral).
    pub chat_filter: String,
    /// Whether the chat list has been loaded at least once.
    pub chats_loaded: bool,
    /// Last error, kept as data with recovery (cleared on next action).
    pub last_error: Option<String>,
    /// Whether the error banner shows the full text or a one-line preview.
    pub error_expanded: bool,
    /// In-progress assistant reply (ephemeral streaming buffer).
    pub streaming: Option<StreamingReply>,
    pub pending_user_question: Option<crate::user_questions::UserQuestionCard>,
    /// Write-tool calls waiting for approval, docked above the composer.
    pub pending_approvals: Vec<ToolApprovalRequest>,
    /// User message shown immediately after sending, before storage confirms it.
    pub pending_user: Option<String>,
    /// Attachments riding with the pending/sent user message.
    pub pending_attachments: Vec<String>,
    /// Attachments staged in the composer (files / photos), not sent yet.
    pub draft_attachments: Vec<String>,
    /// Active engine model label.
    pub engine_label: Option<String>,
    /// Sidebar navigation.
    pub nav: NavSection,
    /// Local model Server page state.
    pub server: crate::server_state::ServerPageState,
    /// Discovered models (library view).
    pub models: Vec<crate::views::ModelListItem>,
    /// Models discovered at least once.
    pub models_loaded: bool,
    /// Path of the model being loaded, if any.
    pub loading_model: Option<String>,
    /// Path of the loaded model (set on ModelLoadStarted) — the W-X5
    /// ExpandWindow reload doubles its saved context.
    pub loaded_model_path: Option<String>,
    /// Library rows whose details are expanded.
    pub expanded_models: HashSet<String>,
    /// Whether the active-model select menu is open.
    pub model_menu_open: bool,
    /// Whether the speculative-draft select menu is open.
    pub draft_menu_open: bool,
    /// Whether the context-size select menu is open.
    pub context_menu_open: bool,
    /// Whether the custom context input is the active choice.
    pub context_custom_mode: bool,
    /// W-X5 notice: the last prompt used this percent of the window and the
    /// configured action fired (or is offered).
    pub context_notice: Option<(u8, crate::app_settings::ContextFillAction)>,
    /// Estimated context tokens right after compaction until fresh provider usage arrives.
    pub compacted_context_estimate: Option<u64>,
    /// Percent full before the latest compaction (for before/after banner copy).
    pub last_compaction_before_pct: Option<u8>,
    /// True while auto-compaction summary is running inside a model turn stream.
    pub auto_compact_in_flight: bool,
    /// Latest todo checklist of the currently selected chat (persists after turn end).
    pub chat_tasks: Vec<TaskItem>,
    pub terminal_overflow_reason: Option<String>,
    pub terminal_overflow_by_chat: std::collections::HashMap<ChatId, String>,
    pub tasks_load_epoch: std::collections::HashMap<ChatId, u64>,
    pub todo_expanded_rows: std::collections::BTreeSet<usize>,
    /// Per-chat cached todo checklists so switching chats shows each chat's list.
    pub tasks_by_chat: std::collections::HashMap<ChatId, Vec<TaskItem>>,
    pub tasks_revision_floor: std::collections::HashMap<ChatId, u64>,
    /// Whether the floating todo-list popover is open.
    pub tasks_popover_open: bool,
    /// Context window of the active engine, when known (top bar capacity).
    pub context_window: Option<u64>,
    /// Last usage report (prompt, completion) for the top bar context figure.
    pub last_usage: Option<(u64, u64)>,
    /// Session token totals (prompt, completion) for the current chat.
    pub session_tokens: (u64, u64),
    /// Stats of the most recent finished reply: (tokens, tok/s, elapsed ms).
    /// Final stats of the last finished reply: (total output tokens, active-gen
    /// tok/s, active generation elapsed ms, reasoning tokens kept apart).
    pub last_reply_stats: Option<(u64, f64, i64, u64)>,
    /// tok/s of the most recent finished reply (top bar figure after close).
    pub last_tok_per_second: Option<f64>,
    /// Online catalog (Hugging Face) search results.
    pub catalog_results: Vec<ModelSearchItem>,
    /// Whether a catalog search is in flight.
    pub catalog_searching: bool,
    /// Whether at least one search has completed (gates the popular preload).
    pub catalog_searched: bool,
    /// The repo whose details/files are expanded.
    pub catalog_selected: Option<String>,
    /// GGUF files of the selected repo.
    pub catalog_files: Vec<CatalogFileInfo>,
    /// Whether the file list of the selected repo is loading.
    pub catalog_loading_files: bool,
    /// Which GGUF file the download select chose (defaults to the first).
    pub catalog_download_choice: Option<String>,
    /// Whether the download-file select menu is open.
    pub catalog_file_menu_open: bool,
    /// Downloads in flight or just finished.
    pub downloads: Vec<ActiveDownload>,
    /// Persisted download history (newest first), mirrored from the app database.
    pub download_history: Vec<crate::download_history::DownloadHistoryEntry>,
    /// Whether the downloads queue window is visible.
    pub show_downloads: bool,
    pub catalog_tab: crate::model_tabs::ModelTab,
    pub library_tab: crate::model_tabs::ModelTab,
    pub strata_catalog: Vec<crate::model_tabs::StrataCatalogRow>,
    pub strata_catalog_loading: bool,
    pub strata_catalog_loaded: bool,
    pub strata_selected_family: Option<String>,
    pub strata_variant_choice: Option<String>,
    pub strata_variant_menu_open: bool,
    pub sidebar_more_open: bool,
    /// Collapsed sidebar rail mode (`false` = expanded Glass sidebar).
    pub sidebar_collapsed: bool,
    /// Active project drill-in block inside sidebar (`None` = main project/chat overview).
    pub sidebar_drill_in: Option<ProjectId>,
    /// Hovered rail control for contextual tooltip (`None` when pointer off rail).
    pub rail_hovered: Option<RailItemKey>,
    /// MCP management page pure state.
    pub mcp: crate::mcp_state::McpPageState,
    /// Ephemeral local notice for `/mcp status` and `/mcp test` (never persisted to chat).
    pub mcp_status_notice: Option<String>,
    /// Ephemeral local notice for disabled skill slash invocations (never persisted).
    pub skill_status_notice: Option<String>,
    pub copy_toast_visible: bool,
    pub copy_toast_seq: u64,
}

/// Composer effort selector (strata-style reasoning effort). Wired into the
/// chat request as the `reasoning_effort` field (Off = server default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComposerEffort {
    /// Reasoning disabled.
    Off,
    /// Fewer reasoning resources.
    Low,
    /// Between Low and High (offered only when the model supports it).
    Medium,
    /// Maximum effort.
    #[default]
    High,
    /// Above High.
    XHigh,
}

impl ComposerEffort {
    /// Cycles Off → Low → Medium → High → X-High → Off.
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Low,
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High => Self::XHigh,
            Self::XHigh => Self::Off,
        }
    }

    /// Display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::XHigh => "X-High",
        }
    }

    /// Wire value used by engines and by the supported-levels lists servers
    /// report in rejections.
    pub fn wire_value(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

/// Composer mode selector (strata-style agent access policy). Kept in state
/// for the agent-loop policy wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposerMode {
    /// Just talk — no file reads, no commands.
    ChatOnly,
    /// Confirm before commands or edits.
    AskFirst,
    /// Read and plan, never change anything.
    ReadOnly,
    /// Full access: reads, edits, runs commands.
    #[default]
    Auto,
}

impl ComposerMode {
    /// Cycles Chat only → Ask first → Read only → Auto → Chat only.
    pub fn next(self) -> Self {
        match self {
            Self::ChatOnly => Self::AskFirst,
            Self::AskFirst => Self::ReadOnly,
            Self::ReadOnly => Self::Auto,
            Self::Auto => Self::ChatOnly,
        }
    }

    /// Display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::ChatOnly => "Chat only",
            Self::AskFirst => "Ask first",
            Self::ReadOnly => "Read only",
            Self::Auto => "Auto",
        }
    }
}

/// One skill from the registry (system / installed / custom).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillItem {
    /// Registry key: `source:path`.
    pub id: String,
    /// Display name (from SKILL.md).
    pub name: String,
    /// One-line description.
    pub description: String,
    /// Which group owns the entry: system / installed / custom.
    pub source: String,
    /// Directory holding the skill's SKILL.md.
    pub path: String,
    /// Whether skill is enabled for chat offers and loads.
    pub enabled: bool,
    /// Optional load or metadata validation error shown on the card.
    pub load_error: Option<String>,
}

/// Per-model load settings: restored when the model is picked again,
/// saved on every load (W-X2/W-X1 knobs + placement preset + context).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelLoadSettings {
    /// Memory placement preset.
    pub preset: crate::views::LoadPreset,
    /// Context window in thousands of tokens.
    pub context_k: u32,
    /// GPU layer offload.
    pub gpu_layers: tessari_chat_core::engines::GpuLayers,
    /// CPU threads; 0 = auto.
    pub threads: u32,
    /// Pin the model in RAM.
    pub mlock: bool,
    /// Speculative-decoding draft model path, when set.
    pub draft_model_path: Option<String>,
    /// Draft tokens per verification step.
    pub draft_max_tokens: u8,
    /// KV-cache quantization for keys and values (W-X4).
    pub kv_cache: tessari_chat_core::engines::CacheType,
    /// Flash attention for the next load (W-X4).
    pub flash_attn: bool,
    /// Untouched model pages may stay on the SSD (memory-map); false keeps
    /// the whole model resident in RAM (W-X4 tiering).
    pub ssd_spill: bool,
    /// GPU cache (MiB) for MoE experts kept in CPU RAM; 0 = off (W-X4).
    pub moe_cache_mib: u32,
    /// Keep MoE expert tensors in the CPU buffer (W-X4 tiering).
    pub experts_in_ram: bool,
    /// Strata drafter: DFlash2 block-diffusion instead of MTP.
    pub dflash2: bool,
}

/// One installed inference engine from the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineItem {
    /// Registry key: the engine id (`llama.cpp`).
    pub id: String,
    /// Engine family (`language` / `remote`).
    pub kind: String,
    /// Installed build/version.
    pub version: String,
    /// Absolute path of the installed engine directory.
    pub install_path: String,
}

/// Skills tab selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SkillsTab {
    /// Every skill from every source, one list.
    #[default]
    All,
    /// Skills copied into the user's skills folder.
    Installed,
    /// Skills shipped with the application.
    System,
    /// Skills registered by folder path.
    Custom,
    /// Skills and components contributed by active plugins.
    Plugins,
}

/// Which composer selector menu is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComposerMenu {
    /// The effort selector menu.
    Effort,
    /// The mode selector menu.
    Mode,
    /// The attachments "+" menu (files / photos).
    Attach,
    /// The execution strategy (`Local` vs `Worktree`) menu.
    Strategy,
}

/// Sidebar sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NavSection {
    /// Conversations.
    #[default]
    Chats,
    /// Model library: browse, inspect and remove discovered models.
    Library,
    /// Active model: choose, launch, watch and stop the running model.
    ActiveModel,
    /// Live system resources and model state.
    Monitor,
    /// Online model catalog: search and download.
    ModelSearch,
    /// Third-party engines: install, update, remove.
    Engines,
    /// Skills registry (system / installed / custom).
    Skills,
    /// App settings: context compaction, system prompt, defaults.
    Settings,
    /// Local model HTTP server and client integrations.
    Server,
    /// Cloud providers management page (create, configure and test providers).
    CloudProviders,
    /// Media Studio: local image, video, music and speech generation studio.
    Media,
}

/// Which settings screen is shown in the Settings section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsScreen {
    /// When to compact / expand a filling context window.
    #[default]
    Context,
    /// The default system prompt for chats.
    SystemPrompt,
    /// Default composer effort/mode and load preset.
    Defaults,
    /// MCP servers management (CRUD, JSON import, healthcheck, OAuth sign-in).
    Mcp,
    /// Post-edit LSP diagnostics and language server installation.
    Lsp,
    /// Models download folder and library target (never moves DB or skills).
    Models,
    /// Download manager and persistent download history.
    Downloads,
    /// SSH host registry and remote host settings.
    Ssh,
    /// Appearance preferences (chat text size).
    Appearance,
    /// Plugins registry and marketplace management.
    Plugins,
}

/// A write-tool call waiting for the user's decision (approvals dock).
#[derive(Debug, Clone)]
pub struct ToolApprovalRequest {
    /// Approval request id.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Arguments as a JSON object string.
    pub arguments: String,
}

/// One task of the live checklist published via the todo_write tool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TaskItem {
    /// Task text.
    pub content: String,
    /// Whether the task is done.
    pub done: bool,
}

/// A reply being streamed in, with live throughput.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveToolDraft {
    pub index: u64,
    pub name: String,
    pub target: String,
    pub bytes: u64,
    pub lines: u64,
    pub tail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingReply {
    /// Text received so far.
    pub text: String,
    /// Reasoning (thinking) text received so far.
    pub reasoning: String,
    /// Whether the reasoning block is expanded (click to toggle).
    pub reasoning_shown: bool,
    /// Generated tokens counted from the stream.
    pub tokens: u64,
    /// Prompt tokens reported by the engine.
    pub prompt_tokens: u64,
    /// Reasoning tokens reported inside the completion count - kept apart
    /// as the reasoning sub-count in reply stats (output tokens already include them).
    pub reasoning_tokens: u64,
    /// Active-generation timeline anchor in epoch ms: advanced by each completed
    /// tool-wait pause duration on resume so `now - started_millis` excludes tool waits.
    pub started_millis: i64,
    /// Active-generation stopwatch state: `Some` while the model is generating
    /// (from `ReplyStarted` / resumed on generation deltas), `None` while paused
    /// for tool execution (after `ReplyTool`); `last_token_millis` then holds the
    /// pause-begin timestamp so tok/s stays frozen during tool runs.
    pub first_token_millis: Option<i64>,
    pub last_token_millis: i64,
    /// Tools the model called during this reply.
    pub tools_used: Vec<String>,
    /// Live write/argument drafts keyed by stream index (updated in place, no text dedup).
    pub live_drafts: Vec<LiveToolDraft>,
    /// Live task checklist published via todo_write.
    pub tasks: Vec<TaskItem>,
    /// Ordered live segments (thinking, preamble text, per-round tool groups).
    pub live_segments: Vec<crate::tool_blocks::live::LiveSegment>,
    /// Sum of reported completion tokens across rounds of this turn.
    pub reported_completion_tokens: u64,
    /// Sum of reported reasoning tokens inside completion across rounds.
    pub reported_reasoning_tokens: u64,
    /// Byte offset in `text` already covered by reported completion usage.
    pub round_text_base_bytes: usize,
    /// Byte offset in `reasoning` already covered by reported completion usage.
    pub round_reasoning_base_bytes: usize,
    /// Stable anchor for the trailing live draft group of this turn.
    pub draft_group_anchor: MessageId,
}

impl StreamingReply {
    /// Tokens per second over the elapsed wall time (tabular display value).
    /// Visible tokens generated (completion minus reasoning): what actually
    /// reached the user. Reasoning is metered separately.
    pub fn visible_tokens(&self) -> u64 {
        self.reported_completion_tokens
            .saturating_sub(self.reported_reasoning_tokens)
            .saturating_add(crate::tool_blocks::live::estimate_tokens(
                self.unreported_text(),
            ))
    }

    fn unreported_text(&self) -> &str {
        self.text.get(self.round_text_base_bytes..).unwrap_or("")
    }

    fn unreported_reasoning(&self) -> &str {
        self.reasoning
            .get(self.round_reasoning_base_bytes..)
            .unwrap_or("")
    }

    /// Marks active model generation at `now_millis`: opens a generation span
    /// (folding any elapsed tool-wait pause into `started_millis`) or keeps the
    /// current active span running on a non-empty content delta.
    pub fn note_generation_activity_at(&mut self, now_millis: i64) {
        if self.first_token_millis.is_none() {
            let pause_ms = now_millis.saturating_sub(self.last_token_millis).max(0);
            self.started_millis = self.started_millis.saturating_add(pause_ms);
            self.first_token_millis = Some(now_millis);
        }
        self.last_token_millis = now_millis;
    }

    /// Pauses active generation accounting for tool execution at `now_millis`;
    /// no-op when already paused so the frozen window never shifts.
    pub fn note_tool_wait_start_at(&mut self, now_millis: i64) {
        if self.first_token_millis.is_some() {
            self.last_token_millis = now_millis;
            self.first_token_millis = None;
        }
    }

    fn active_generation_ms(&self, now_millis: i64) -> i64 {
        let span = match self.first_token_millis {
            Some(_) => now_millis.saturating_sub(self.started_millis),
            None => self.last_token_millis.saturating_sub(self.started_millis),
        };
        span.max(0)
    }

    /// Output tokens per second of active model generation time, excluding tool
    /// execution pauses (100 ms floor). Numerator is `self.tokens` - total output
    /// tokens including reasoning (reported completion plus unreported text and
    /// reasoning estimates) - the same basis as the displayed token count.
    pub fn tokens_per_second(&self, now_millis: i64) -> f64 {
        let window_ms = self.active_generation_ms(now_millis).max(100);
        let tokens_u32 = u32::try_from(self.tokens).unwrap_or(u32::MAX);
        let ms_u32 = u32::try_from(window_ms).unwrap_or(u32::MAX);
        f64::from(tokens_u32) / (f64::from(ms_u32) / 1000.0)
    }

    /// Live displayed throughput that drops to zero after token-flow silence.
    pub(crate) fn display_tokens_per_second(&self, now_millis: i64) -> f64 {
        crate::views::chat_chrome::model::live_tok_per_second(
            self.tokens,
            self.active_generation_ms(now_millis),
            self.last_token_millis,
            now_millis,
        )
    }
}

fn recalc_live_tokens(reply: &mut StreamingReply) {
    let t_est = crate::tool_blocks::live::estimate_tokens(reply.unreported_text());
    let r_est = crate::tool_blocks::live::estimate_tokens(reply.unreported_reasoning());
    reply.tokens = reply
        .reported_completion_tokens
        .saturating_add(t_est)
        .saturating_add(r_est);
}

/// Intent/fact messages; every state write flows through `update`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RailFlyout {
    Chats,
    Project(tessari_chat_types::ProjectId),
}

pub enum Message {
    /// Chat list loaded from storage.
    ChatsLoaded(Vec<Chat>),
    /// A conversation was selected.
    SelectChat(ChatId),
    ToggleRailFlyout(RailFlyout),
    CloseRailFlyout,
    /// New chat requested.
    NewChat,
    /// Composer draft changed.
    DraftChanged(String),
    /// Assistant asked the user a batch of questions via `ask_user_question`.
    UserQuestionReceived(crate::user_questions::UserQuestionPrompt),
    /// Toggle one option label on question `question` of the open question card.
    ToggleUserQuestionOption {
        question: usize,
        label: String,
    },
    /// Update custom free-form answer text on question `question`.
    SetUserQuestionCustom {
        question: usize,
        text: String,
    },
    /// Card failed local validation on Submit (message shown inline).
    UserQuestionValidationFailed(String),
    /// Question card resolved or closed by user action.
    UserQuestionCleared,
    /// Cycles the composer effort selector.
    CycleEffort,
    /// Cycles the composer mode selector.
    CycleMode,
    /// Opens one composer selector menu (closes it when already open).
    ToggleComposerMenu(ComposerMenu),
    /// Sets the composer effort.
    SetEffort(ComposerEffort),
    /// The model's chat template named its supported reasoning levels.
    SupportedEfforts(Vec<String>),
    /// Switch the settings screen.
    SetSettingsScreen(SettingsScreen),
    /// Pure MCP page transition.
    McpPage(crate::mcp_state::McpPageMsg),
    /// Sets or clears the local MCP status notice bar text.
    McpStatusNotice(Option<String>),
    /// Sets or clears the local disabled-skill notice bar text.
    SkillStatusNotice(Option<String>),
    /// Steered texts consumed by store step boundary; UI removes them from pending `send_queue`.
    SteeredQueueTexts {
        chat_id: tessari_chat_types::ChatId,
        texts: Vec<String>,
    },
    /// The app settings row arrived from storage.
    AppSettingsLoaded(crate::app_settings::AppSettings),
    /// The app settings row changed (already persisted by the view).
    AppSettingsChanged(crate::app_settings::AppSettings),
    /// Sets the composer mode.
    SetMode(ComposerMode),
    /// User message shown immediately after sending (cleared when stored).
    PendingUser(Option<String>),
    /// Stages a composer attachment (files / photos picker, drag & drop).
    AddDraftAttachment(String),
    /// Removes a staged composer attachment (the chip's ✕).
    RemoveDraftAttachment(String),
    /// Filter changed.
    FilterChanged(String),
    /// A chat was persisted (created or appended).
    ChatUpserted(Chat),
    /// A chat's mode setting was persisted; update only its list entry.
    ChatModeUpdated(Chat),
    /// A conversation was deleted (already removed from storage).
    ChatDeleted(ChatId),
    /// Project list loaded from storage.
    ProjectsLoaded(Vec<ChatProject>),
    /// A project was persisted (created or renamed).
    ProjectUpserted(ChatProject),
    /// A project was deleted; its chats are ungrouped in storage already.
    ProjectDeleted(ProjectId),
    /// Toggles a project's group between collapsed and expanded.
    ToggleProject(ProjectId),
    /// Enters project drill-in block inside sidebar for project id (`C11`).
    OpenProjectDrillIn(ProjectId),
    /// Exits project drill-in back to main sidebar view (`C11`).
    CloseProjectDrillIn,
    /// Starts inline-renaming a sidebar item.
    StartRename(RenameSubject),
    /// Cancels an in-progress inline rename.
    CancelRename,
    /// Asks the user to confirm a deletion (opens the modal dialog).
    ConfirmDelete(DeleteSubject),
    /// Cancels the pending deletion.
    CancelDelete,
    /// Online catalog search started.
    CatalogSearchStarted,
    /// Online catalog search results arrived.
    CatalogSearched(Vec<ModelSearchItem>),
    /// Expands one catalog repo (loads its file list).
    SelectCatalogRepo(String),
    /// GGUF file list of the selected repo arrived.
    CatalogFilesLoaded(Vec<CatalogFileInfo>),
    /// Toggles the download-file select menu.
    ToggleCatalogFileMenu,
    /// Selects the active search tab (`All`, `Tessari.AI`, `Strata`).
    SelectCatalogTab(crate::model_tabs::ModelTab),
    SelectStrataFamily(String),
    ToggleStrataVariantMenu,
    SelectStrataVariant(String),
    /// Selects the active Library tab.
    SelectLibraryTab(crate::model_tabs::ModelTab),
    /// Marks the Strata catalog load as started.
    StrataCatalogLoading,
    /// Delivers loaded Strata catalog rows.
    StrataCatalogLoaded(Vec<crate::model_tabs::StrataCatalogRow>),
    /// Toggles the sidebar `More` popup menu.
    ToggleSidebarMore,
    /// Toggles sidebar between expanded Glass panel and collapsed Glass rail.
    ToggleSidebarCollapsed,
    /// Set expanded left sidebar width in logical pixels (clamped `220..=480`, persisted on commit).
    SetSidebarWidthPx(u16),
    /// Explicitly set left sidebar collapsed/expanded state.
    SetSidebarCollapsed(bool),
    /// Sets hovered rail item for tooltip (`None` clears).
    RailHover(Option<RailItemKey>),
    /// Closes the sidebar `More` popup menu.
    CloseSidebarMore,
    /// Shows the centered `Copied` toast with a new sequence number.
    ShowCopyToast,
    /// Hides the `Copied` toast only if its sequence is still current.
    HideCopyToast(u64),
    /// Chooses which GGUF file the Download button fetches.
    SetCatalogDownloadChoice(String),
    /// A file download started.
    DownloadStarted {
        /// Key: `repo/file`.
        key: String,
        /// Base file name.
        file_name: String,
        /// Engine that will run the downloaded model.
        engine: String,
    },
    /// The expected total size became known.
    DownloadTotal {
        /// Key: `repo/file`.
        key: String,
        /// Total bytes (0 = unknown).
        total: u64,
    },
    /// Download progress (downloaded bytes so far).
    DownloadProgress {
        /// Key: `repo/file`.
        key: String,
        /// Downloaded bytes.
        downloaded: u64,
    },
    /// A download finished (the file is on disk).
    DownloadFinished {
        /// Key: `repo/file`.
        key: String,
    },
    /// Replaces the in-memory download history list with loaded/updated records.
    DownloadHistoryLoaded(Vec<crate::download_history::DownloadHistoryEntry>),
    /// A failed download row leaves the active list (its record goes to history).
    DownloadFailed {
        key: String,
    },
    /// A download was cancelled by the user (row + task are dropped).
    DownloadCancelled {
        /// Key: `repo/file`.
        key: String,
    },
    /// The installed-engines registry changed (load/install/remove).
    EnginesLoaded(Vec<EngineItem>),
    /// The update check answered with the newest installable build tag.
    /// The engine check finished: newest tag plus the visible tag list the
    /// user installs pinned versions from (tag, size in MB).
    EngineLatestChecked {
        /// Newest installable tag, if any.
        latest: Option<String>,
        /// Newest installable tags with sizes, newest first.
        releases: Vec<(String, u64)>,
    },
    /// Newest manifest-provider versions (provider id -> tag).
    ProviderTagsLoaded(Vec<(String, String)>),
    /// Toggles a tool group relative to its current effective open state.
    ToggleToolGroup {
        anchor: tessari_chat_types::MessageId,
        default_open: bool,
    },
    /// Toggles one tool call's output detail row by its stable key.
    ToggleToolRow(String),
    /// Toggles a persisted `Thinking` disclosure block by message id.
    ToggleMessageReasoning(tessari_chat_types::MessageId),
    /// Ollama presence probed (installed, running, models).
    OllamaStatusLoaded((bool, bool, Vec<String>)),
    /// Strata presence probed (installed, binary path, version, models).
    StrataStatusLoaded((bool, String, String, usize)),
    /// Managed Strata update check finished: (status note, optional version to offer).
    StrataUpdateChecked(String, Option<String>),
    /// Recent app events for the Monitor log.
    EventLogLoaded(Vec<String>),
    /// An engine action started or finished (buttons follow this).
    EngineBusy(bool),
    /// Toggles the downloads queue window.
    ToggleDownloadsWindow,
    /// Folds/unfolds one message in the conversation view.
    ToggleMessageCollapsed(tessari_chat_types::MessageId),
    /// The skills registry arrived (load or refresh).
    SkillsLoaded(Vec<SkillItem>),
    /// Switches the skills tab.
    SelectSkillsTab(SkillsTab),
    /// Active engine label loaded.
    EngineLabel(String),
    /// Sidebar navigation changed.
    Nav(NavSection),
    SelectServerTab(crate::server_state::ServerTab),
    ServerFilterChanged(crate::server_state::ActivityFilter),
    ServerSearchChanged(String),
    ServerToolSearchChanged(String),
    SelectServerRequest(u64),
    SetServerConnectModal(bool),
    ServerConnectTabChanged(crate::server_state::ConnectTab),
    ToggleServerAdvanced,
    ServerDraftChanged(crate::server_state::ServerDraftField, String),
    ServerLanDraftToggled,
    ServerAutoStartDraftToggled,
    ServerSnapshotLoaded {
        seq: u64,
        snapshot: Box<crate::server_state::ServerSnapshot>,
    },
    ServerBusyChanged(bool),
    ServerActionError(Option<String>),
    ServerActionNotice(Option<String>),
    ServerSaveCompleted,
    ServerIntegrationsLoaded(Vec<crate::server_integrations_state::IntegrationToolDto>),
    ServerToolCardClicked(String),
    ServerCloseToolModals,
    ServerReviewConflict(Option<String>),
    ServerReviewError(Option<String>),
    /// Models discovered.
    ModelsLoaded(Vec<crate::views::ModelListItem>),
    /// A model load started.
    ModelLoadStarted(String),
    /// A model finished loading (engine label).
    ModelLoadFinished(String),
    /// The active model was unloaded; no engine serves replies.
    ModelUnloaded,
    /// Context window of the active engine became known.
    ContextWindow(Option<u64>),
    /// The context window is filling up (W-X5); the notice shows the action.
    ContextFill {
        /// Percent of the window the last prompt used.
        used_pct: u8,
        /// The configured action.
        action: crate::app_settings::ContextFillAction,
    },
    /// Automatic compaction lifecycle event from the store stream.
    CompactionStatus(crate::views::compaction::CompactionProgressEvent),
    /// Assistant reply started streaming.
    ReplyStarted,
    /// Next chunk of the assistant reply.
    ReplyToken {
        /// Text delta.
        delta: String,
    },
    /// Next chunk of the model's reasoning.
    ReplyReasoning {
        /// Reasoning delta.
        delta: String,
    },
    /// Toggles the reasoning block of the streaming reply.
    ToggleReasoning,
    /// Usage statistics arrived.
    ReplyUsage {
        /// Prompt tokens.
        prompt_tokens: u64,
        /// Completion tokens (including reasoning, when reported).
        completion_tokens: u64,
        /// Reasoning tokens inside the completion count.
        reasoning_tokens: u64,
    },
    /// The model called a tool during the reply.
    ReplyTool {
        /// Tool name.
        name: String,
        /// What the call targets (file path, command) for the live row.
        target: String,
        /// Full JSON arguments of the call for accurate label and metrics.
        arguments: String,
    },
    /// A tool call finished executing (per-call real completion status).
    ReplyToolFinished {
        /// Tool name.
        name: String,
        /// Bounded output text for live preview.
        output: String,
        /// Whether execution failed.
        failed: bool,
    },
    /// Live argument draft updated for a tool call at `index`.
    ReplyToolDraft {
        index: u64,
        name: String,
        target: String,
        bytes: u64,
        lines: u64,
        tail: String,
    },
    /// A write tool needs the user's decision.
    ToolApproval {
        /// Approval request id.
        id: String,
        /// Tool name.
        name: String,
        /// Arguments as a JSON object string.
        arguments: String,
    },
    /// An approval request was answered (dismiss the dock card).
    ApprovalResolved {
        /// Approval request id.
        id: String,
    },
    /// The model published the live task checklist.
    TodoList(Vec<TaskItem>),
    /// Toggle the floating todo-list popover open/closed.
    ToggleTasksPopover,
    ToggleTodoRowExpanded(usize),
    /// Close the floating todo-list popover.
    CloseTasksPopover,
    /// Persisted checklist loaded for `chat_id` (ignored for `chat_tasks` if chat switched).
    ChatTasksVersionedLoaded {
        chat_id: ChatId,
        tasks: Vec<TaskItem>,
        load_epoch: u64,
        revision: u64,
    },
    OpenTasksPopover,
    ChatTasksLocalUpdated {
        chat_id: ChatId,
        tasks: Vec<TaskItem>,
        revision: u64,
    },
    ChatTasksLoaded {
        chat_id: ChatId,
        tasks: Vec<TaskItem>,
        load_epoch: u64,
    },
    TodoListForChat {
        chat_id: ChatId,
        tasks: Vec<TaskItem>,
    },
    TerminalChatLockState {
        chat_id: ChatId,
        reason: Option<String>,
    },
    /// Assistant reply finished.
    ReplyFinished,
    /// An operation failed; the message is user-facing.
    Error(String),
    /// Dismiss the current error.
    DismissError,
    /// Expand/collapse the full error text in the banner.
    ToggleErrorExpanded,
}

/// The supported level closest to the current choice on the effort ladder
/// (Off=0..XHigh=4); ties prefer the higher level. Unknown server names are
/// ignored; nothing supported yields Off.
fn nearest_effort(current: ComposerEffort, levels: &[String]) -> ComposerEffort {
    fn ladder(effort: ComposerEffort) -> i8 {
        match effort {
            ComposerEffort::Off => 0,
            ComposerEffort::Low => 1,
            ComposerEffort::Medium => 2,
            ComposerEffort::High => 3,
            ComposerEffort::XHigh => 4,
        }
    }
    levels
        .iter()
        .filter_map(|level| match level.as_str() {
            "low" => Some(ComposerEffort::Low),
            "medium" => Some(ComposerEffort::Medium),
            "high" => Some(ComposerEffort::High),
            "xhigh" => Some(ComposerEffort::XHigh),
            _ => None,
        })
        .min_by_key(|effort| {
            let distance = (ladder(*effort) - ladder(current)).abs();
            // Tie-break toward the higher level: distance, then inverted rung.
            (distance, -(ladder(*effort)))
        })
        .unwrap_or(ComposerEffort::Off)
}

impl AppState {
    /// Context occupancy (used tokens, estimated flag) against a positive
    /// `context_window`: latest reported prompt/input tokens (or prior session
    /// prompt / local estimate before first usage). Never mixes cumulative
    /// multi-round completion tokens into occupancy. Shared by bottom meter,
    /// top bar and Monitor context card.
    /// Consistent context meter label and bar-fill percent (label and % share `used`).
    pub fn context_meter_view(&self) -> Option<(String, u64)> {
        let window = self.context_window.filter(|w| *w > 0)?;
        let (used, estimated) = self.context_occupancy()?;
        let (label, _pct, bar_pct) =
            crate::views::stats::context_meter_label(used, window, estimated);
        Some((label, bar_pct))
    }

    pub fn context_occupancy(&self) -> Option<(u64, bool)> {
        self.context_window.filter(|w| *w > 0)?;
        if let Some(est) = self.compacted_context_estimate {
            return Some((est, true));
        }
        Some(if let Some(reply) = self.streaming.as_ref() {
            if reply.prompt_tokens > 0 {
                (reply.prompt_tokens, false)
            } else {
                let est = crate::tool_blocks::live::estimate_tokens(&reply.text)
                    .saturating_add(crate::tool_blocks::live::estimate_tokens(&reply.reasoning))
                    .max(1);
                let anchor = self
                    .last_usage
                    .map(|(p, _)| p)
                    .unwrap_or(0)
                    .max(self.session_tokens.0);
                (anchor.saturating_add(est).max(1), true)
            }
        } else if let Some((p, _)) = self.last_usage {
            (p, false)
        } else {
            (self.session_tokens.0.max(1), true)
        })
    }

    /// Applies a transition (deterministic, testable without a renderer).
    pub fn begin_tasks_load(&mut self, chat_id: ChatId) -> u64 {
        let entry = self.tasks_load_epoch.entry(chat_id).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    fn apply_todo_list_for_chat(&mut self, explicit_chat: Option<ChatId>, tasks: Vec<TaskItem>) {
        if let Some(reply) = &mut self.streaming {
            reply.tasks = tasks.clone();
        }
        let target = explicit_chat.or(self.current);
        if let Some(id) = target {
            self.tasks_by_chat.insert(id, tasks.clone());
            self.begin_tasks_load(id);
            if self.current == Some(id) {
                self.chat_tasks = tasks;
            }
        } else {
            self.chat_tasks = tasks;
        }
    }

    pub fn update(&mut self, message: Message) {
        let prev_current_for_tasks = self.current;
        match message {
            Message::ChatsLoaded(mut chats) => {
                // An async `load_chats` started before a new turn/compaction may
                // land AFTER newer `ChatUpserted` rows; never let an older snapshot
                // with fewer messages clobber the newer in-memory chat (CB-09).
                for incoming in &mut chats {
                    if let Some(existing) = self.chats.iter().find(|c| c.id() == incoming.id()) {
                        if existing.messages().len() > incoming.messages().len() {
                            *incoming = existing.clone();
                        }
                    }
                }
                self.chats = chats;
                self.chats_loaded = true;
            }
            Message::ToggleRailFlyout(kind) => {
                self.rail_flyout = if self.rail_flyout == Some(kind) {
                    None
                } else {
                    Some(kind)
                };
                self.sidebar_more_open = false;
                self.rail_hovered = None;
            }
            Message::CloseRailFlyout => {
                self.rail_flyout = None;
            }
            Message::SelectChat(id) => {
                self.current = Some(id);
                self.explicit_chat_selection = true;
                self.rail_flyout = None;
                self.session_tokens = (0, 0);
                self.last_reply_stats = None;
                self.compacted_context_estimate = None;
                self.last_compaction_before_pct = None;
                self.chat_tasks = self.tasks_by_chat.get(&id).cloned().unwrap_or_default();
                self.terminal_overflow_reason = self.terminal_overflow_by_chat.get(&id).cloned();
                self.tasks_popover_open = false;
            }
            Message::NewChat => {
                self.current = None;
                self.explicit_chat_selection = false;
                self.session_tokens = (0, 0);
                self.last_reply_stats = None;
                self.compacted_context_estimate = None;
                self.last_compaction_before_pct = None;
                self.chat_tasks = Vec::new();
                self.terminal_overflow_reason = None;
                self.tasks_popover_open = false;
            }
            Message::DraftChanged(draft) => self.draft = draft,
            Message::UserQuestionReceived(prompt) => {
                self.pending_user_question = Some(crate::user_questions::new_card(prompt));
            }
            Message::ToggleUserQuestionOption { question, label } => {
                if let Some(card) = &mut self.pending_user_question {
                    crate::user_questions::toggle_option(card, question, &label);
                }
            }
            Message::SetUserQuestionCustom { question, text } => {
                if let Some(card) = &mut self.pending_user_question {
                    crate::user_questions::set_custom(card, question, &text);
                }
            }
            Message::UserQuestionValidationFailed(message) => {
                if let Some(card) = &mut self.pending_user_question {
                    card.error = Some(message);
                }
            }
            Message::UserQuestionCleared => self.pending_user_question = None,
            Message::CycleEffort => self.effort = self.effort.next(),
            Message::CycleMode => self.mode = self.mode.next(),
            Message::ToggleComposerMenu(menu) => {
                self.composer_menu = if self.composer_menu == Some(menu) {
                    None
                } else {
                    Some(menu)
                };
            }
            Message::SetEffort(effort) => {
                self.effort = effort;
                self.composer_menu = None;
            }
            Message::SetSettingsScreen(screen) => self.settings_screen = screen,
            Message::McpPage(msg) => self.mcp.update(msg),
            Message::McpStatusNotice(notice) => self.mcp_status_notice = notice,
            Message::SkillStatusNotice(notice) => self.skill_status_notice = notice,
            Message::SteeredQueueTexts { .. } => {}
            Message::AppSettingsLoaded(settings) => {
                self.app_settings = settings;
            }
            Message::AppSettingsChanged(settings) => {
                self.app_settings = settings;
            }
            Message::ProviderTagsLoaded(tags) => {
                self.provider_tags = tags;
            }
            Message::SupportedEfforts(levels) => {
                // Learned from the engine's rejection: offer exactly these.
                self.supported_efforts = Some(levels);
                if let Some(levels) = &self.supported_efforts {
                    if !levels.contains(&self.effort.wire_value().to_string()) {
                        // Fall to the NEAREST supported level, not Off —
                        // the user's choice stays meaningful (a High user
                        // lands on X-High or Medium, not "no effort").
                        self.effort = nearest_effort(self.effort, levels);
                    }
                }
            }
            Message::SetMode(mode) => {
                self.mode = mode;
                self.composer_menu = None;
            }
            Message::PendingUser(message) => self.pending_user = message,
            Message::AddDraftAttachment(path) => {
                if !self.draft_attachments.contains(&path) {
                    self.draft_attachments.push(path);
                }
            }
            Message::RemoveDraftAttachment(path) => {
                self.draft_attachments.retain(|staged| staged != &path);
            }
            Message::FilterChanged(filter) => self.chat_filter = filter,
            Message::EngineLabel(label) => {
                self.engine_label = Some(label);
                self.loaded_model_path = None;
            }
            Message::Nav(nav) => {
                self.nav = nav;
                self.sidebar_more_open = false;
            }
            Message::SelectServerTab(tab) => self.server.tab = tab,
            Message::ServerFilterChanged(filter) => self.server.filter = filter,
            Message::ServerSearchChanged(q) => self.server.query = q,
            Message::ServerToolSearchChanged(q) => self.server.tool_query = q,
            Message::SelectServerRequest(seq) => self.server.selected_seq = Some(seq),
            Message::SetServerConnectModal(open) => self.server.connect_modal_open = open,
            Message::ServerConnectTabChanged(tab) => self.server.connect_tab = tab,
            Message::ToggleServerAdvanced => {
                self.server.advanced_open = !self.server.advanced_open;
            }
            Message::ServerDraftChanged(field, value) => {
                self.server.update_draft_field(field, value);
            }
            Message::ServerLanDraftToggled => {
                self.server.draft_share_lan = !self.server.draft_share_lan;
                self.server.dirty_config = true;
            }
            Message::ServerAutoStartDraftToggled => {
                self.server.draft_auto_start = !self.server.draft_auto_start;
                self.server.dirty_config = true;
            }
            Message::ServerSnapshotLoaded { seq, snapshot } => {
                self.server.apply_snapshot(seq, snapshot);
            }
            Message::ServerBusyChanged(busy) => self.server.busy = busy,
            Message::ServerActionError(err) => {
                self.server.error = err;
                self.server.notice = None;
            }
            Message::ServerActionNotice(n) => {
                self.server.notice = n;
                self.server.error = None;
            }
            Message::ServerSaveCompleted => {
                self.server.dirty_config = false;
                self.server.error = None;
                self.server.notice = Some("Server settings saved".to_string());
            }
            Message::ServerIntegrationsLoaded(list) => self.server.integrations = list,
            Message::ServerToolCardClicked(id) => self.server.open_tool_card(&id),
            Message::ServerCloseToolModals => {
                self.server.review_tool_id = None;
                self.server.guide_tool_id = None;
                self.server.review_conflict = None;
                self.server.review_error = None;
            }
            Message::ServerReviewConflict(c) => {
                self.server.review_conflict = c;
                self.server.review_error = None;
            }
            Message::ServerReviewError(e) => {
                self.server.review_error = e;
                self.server.review_conflict = None;
            }
            Message::ModelsLoaded(models) => {
                self.models = models;
                self.models_loaded = true;
            }
            Message::ModelLoadStarted(path) => {
                self.loaded_model_path = Some(path.clone());
                self.context_notice = None;
                self.compacted_context_estimate = None;
                self.last_compaction_before_pct = None;
                self.loading_model = Some(
                    std::path::Path::new(&path)
                        .file_stem()
                        .map(|stem| stem.to_string_lossy().into_owned())
                        .unwrap_or(path),
                );
                // A different model may accept different reasoning levels.
                self.supported_efforts = None;
            }
            Message::ModelLoadFinished(label) => {
                self.loading_model = None;
                self.engine_label = Some(label);
                // Restore what THIS model taught us earlier (persisted), so
                // the menu doesn't flip between "everything" and "learned".
                if let Some(path) = &self.loaded_model_path {
                    self.supported_efforts = self.app_settings.effort_levels.get(path).cloned();
                    if let Some(levels) = &self.supported_efforts {
                        if !levels.contains(&self.effort.wire_value().to_string()) {
                            self.effort = nearest_effort(self.effort, levels);
                        }
                    }
                }
            }
            Message::ModelUnloaded => {
                self.engine_label = None;
                self.context_window = None;
                self.streaming = None;
                self.loaded_model_path = None;
                self.context_notice = None;
                self.compacted_context_estimate = None;
                self.last_compaction_before_pct = None;
                self.auto_compact_in_flight = false;
            }
            Message::ContextWindow(window) => self.context_window = window,
            Message::ContextFill { used_pct, action } => {
                self.context_notice = Some((used_pct, action));
            }
            Message::CompactionStatus(status) => match status {
                crate::views::compaction::CompactionProgressEvent::Started { .. } => {
                    self.auto_compact_in_flight = true;
                }
                crate::views::compaction::CompactionProgressEvent::Completed {
                    before_used_pct,
                    after_used_pct,
                    after_tokens_est,
                } => {
                    self.auto_compact_in_flight = false;
                    self.last_compaction_before_pct = Some(before_used_pct);
                    self.compacted_context_estimate = Some(after_tokens_est);
                    self.context_notice = Some((
                        after_used_pct,
                        crate::app_settings::ContextFillAction::CompactHistory,
                    ));
                }
                crate::views::compaction::CompactionProgressEvent::Failed { .. } => {
                    self.auto_compact_in_flight = false;
                }
            },
            Message::ChatUpserted(chat) => {
                let id = chat.id();
                let mut merged = chat;
                if let Some(existing) = self.chats.iter().find(|c| c.id() == id) {
                    if existing.messages().len() > merged.messages().len() {
                        // CB-09 parity: keep newer in-memory rows; apply metadata from incoming upsert.
                        let mut keep = existing.clone();
                        let _ = keep.set_title(merged.title());
                        keep.set_project_id(merged.project_id());
                        keep.set_chat_mode(merged.chat_mode());
                        merged = keep;
                    }
                }
                let pending_persisted = self.pending_user.as_ref().is_some_and(|pending| {
                    merged.messages().iter().any(|m| {
                        m.role() == tessari_chat_core::chats::Role::User
                            && m.content() == pending.as_str()
                    })
                });
                self.chats.retain(|existing| existing.id() != id);
                self.chats.insert(0, merged);
                if !self.explicit_chat_selection {
                    self.current = Some(self.chats[0].id());
                }
                self.last_error = None;
                if pending_persisted {
                    self.pending_user = None;
                    self.pending_attachments.clear();
                }
                if self.renaming == Some(RenameSubject::Chat(id)) {
                    self.renaming = None;
                }
            }
            Message::ChatModeUpdated(chat) => {
                let id = chat.id();
                if let Some(existing) = self.chats.iter_mut().find(|c| c.id() == id) {
                    *existing = chat;
                }
            }
            Message::ChatDeleted(id) => {
                self.chats.retain(|existing| existing.id() != id);
                if self.current == Some(id) {
                    self.current = None;
                    self.explicit_chat_selection = false;
                }
                if self.renaming == Some(RenameSubject::Chat(id)) {
                    self.renaming = None;
                }
            }
            Message::ProjectsLoaded(projects) => {
                self.projects = projects;
                self.projects_loaded = true;
            }
            Message::ProjectUpserted(project) => {
                self.projects
                    .retain(|existing| existing.id() != project.id());
                self.projects.insert(0, project);
                self.renaming = None;
            }
            Message::ProjectDeleted(id) => {
                self.projects.retain(|existing| existing.id() != id);
                self.collapsed_projects.remove(&id);
                for chat in &mut self.chats {
                    if chat.project_id() == Some(id) {
                        chat.set_project_id(None);
                    }
                }
                if self.renaming == Some(RenameSubject::Project(id)) {
                    self.renaming = None;
                }
            }
            Message::ToggleProject(id) => {
                if !self.collapsed_projects.insert(id) {
                    self.collapsed_projects.remove(&id);
                }
            }
            Message::OpenProjectDrillIn(id) => {
                self.sidebar_drill_in = Some(id);
                self.sidebar_more_open = false;
            }
            Message::CloseProjectDrillIn => {
                self.sidebar_drill_in = None;
            }
            Message::StartRename(subject) => self.renaming = Some(subject),
            Message::CancelRename => self.renaming = None,
            Message::ConfirmDelete(subject) => self.confirm_delete = Some(subject),
            Message::CancelDelete => self.confirm_delete = None,
            Message::CatalogSearchStarted => self.catalog_searching = true,
            Message::CatalogSearched(results) => {
                self.catalog_searching = false;
                self.catalog_searched = true;
                self.catalog_results = results;
                self.catalog_selected = None;
                self.catalog_files = Vec::new();
            }
            Message::SelectCatalogRepo(repo) => {
                self.catalog_selected = Some(repo);
                self.catalog_files = Vec::new();
                self.catalog_loading_files = true;
            }
            Message::CatalogFilesLoaded(files) => {
                self.catalog_loading_files = false;
                self.catalog_download_choice =
                    crate::model_companion_options::default_catalog_choice(&files);
                self.catalog_files = files;
                self.catalog_file_menu_open = false;
            }
            Message::SelectStrataFamily(family) => {
                if !self.strata_catalog.iter().any(|r| r.family == family) {
                    return;
                }
                if self.strata_selected_family.as_deref() == Some(family.as_str()) {
                    self.strata_selected_family = None;
                    self.strata_variant_choice = None;
                    self.strata_variant_menu_open = false;
                } else {
                    self.strata_variant_choice = self
                        .strata_catalog
                        .iter()
                        .find(|r| r.family == family)
                        .map(|r| r.catalog_id.clone());
                    self.strata_selected_family = Some(family);
                    self.strata_variant_menu_open = false;
                }
            }
            Message::ToggleStrataVariantMenu => {
                self.strata_variant_menu_open =
                    self.strata_selected_family.is_some() && !self.strata_variant_menu_open;
            }
            Message::SelectStrataVariant(catalog_id) => {
                let in_open_family = self.strata_selected_family.as_deref().is_some_and(|fam| {
                    self.strata_catalog
                        .iter()
                        .any(|r| r.family == fam && r.catalog_id == catalog_id)
                });
                if in_open_family {
                    self.strata_variant_choice = Some(catalog_id);
                    self.strata_variant_menu_open = false;
                }
            }
            Message::SelectCatalogTab(tab) => {
                self.catalog_tab = tab;
                self.catalog_selected = None;
                self.catalog_files = Vec::new();
                self.catalog_file_menu_open = false;
                self.strata_selected_family = None;
                self.strata_variant_choice = None;
                self.strata_variant_menu_open = false;
            }
            Message::SelectLibraryTab(tab) => self.library_tab = tab,
            Message::StrataCatalogLoading => self.strata_catalog_loading = true,
            Message::StrataCatalogLoaded(rows) => {
                self.strata_catalog = rows;
                self.strata_catalog_loading = false;
                self.strata_catalog_loaded = true;
                if let Some(fam) = self.strata_selected_family.clone() {
                    let mut family_rows = self.strata_catalog.iter().filter(|r| r.family == fam);
                    let first_id = family_rows.next().map(|r| r.catalog_id.clone());
                    let choice_valid = self
                        .strata_variant_choice
                        .as_deref()
                        .is_some_and(|id| family_rows.any(|r| r.catalog_id == id));
                    if first_id.is_none() {
                        self.strata_selected_family = None;
                        self.strata_variant_choice = None;
                        self.strata_variant_menu_open = false;
                    } else if !choice_valid {
                        self.strata_variant_choice = first_id;
                    }
                }
            }
            Message::ToggleSidebarMore => {
                self.rail_flyout = None;
                self.sidebar_more_open = !self.sidebar_more_open;
            }
            Message::ToggleSidebarCollapsed => {
                self.rail_flyout = None;
                self.sidebar_collapsed = !self.sidebar_collapsed;
                self.sidebar_more_open = false;
                self.rail_hovered = None;
            }
            Message::SetSidebarCollapsed(collapsed) => {
                self.rail_flyout = None;
                self.sidebar_collapsed = collapsed;
                self.sidebar_more_open = false;
                self.rail_hovered = None;
            }
            Message::SetSidebarWidthPx(_) => {}
            Message::RailHover(key) => self.rail_hovered = key,
            Message::CloseSidebarMore => self.sidebar_more_open = false,
            Message::ShowCopyToast => {
                self.copy_toast_seq = self.copy_toast_seq.wrapping_add(1);
                self.copy_toast_visible = true;
            }
            Message::HideCopyToast(seq) => {
                if self.copy_toast_seq == seq {
                    self.copy_toast_visible = false;
                }
            }
            Message::ToggleCatalogFileMenu => {
                self.catalog_file_menu_open = !self.catalog_file_menu_open;
            }
            Message::SetCatalogDownloadChoice(name) => {
                self.catalog_download_choice = Some(name);
                self.catalog_file_menu_open = false;
            }
            Message::DownloadStarted {
                key,
                file_name,
                engine,
            } => {
                self.downloads.retain(|download| download.key != key);
                self.downloads.push(ActiveDownload {
                    key,
                    file_name,
                    engine,
                    downloaded: 0,
                    total: None,
                    started_millis: now_millis(),
                    done: false,
                });
            }
            Message::DownloadTotal { key, total } => {
                if let Some(download) = self.downloads.iter_mut().find(|d| d.key == key) {
                    download.total = (total > 0).then_some(total);
                }
            }
            Message::DownloadProgress { key, downloaded } => {
                if let Some(download) = self.downloads.iter_mut().find(|d| d.key == key) {
                    download.downloaded = downloaded;
                }
            }
            Message::DownloadFinished { key } => {
                if let Some(download) = self.downloads.iter_mut().find(|d| d.key == key) {
                    if let Some(total) = download.total {
                        download.downloaded = total;
                    }
                    download.done = true;
                }
            }
            Message::DownloadCancelled { key } => {
                self.downloads.retain(|download| download.key != key);
            }
            Message::DownloadHistoryLoaded(entries) => {
                self.download_history = entries;
            }
            Message::DownloadFailed { key } => {
                self.downloads.retain(|download| download.key != key);
            }
            Message::ToggleDownloadsWindow => {
                self.show_downloads = !self.show_downloads;
            }
            Message::ToggleMessageCollapsed(id) => {
                if !self.collapsed_messages.insert(id) {
                    self.collapsed_messages.remove(&id);
                }
            }
            Message::SkillsLoaded(skills) => {
                self.skills = skills;
                self.skills_loaded = true;
            }
            Message::EnginesLoaded(engines) => {
                self.engines = engines;
                self.engine_busy = false;
            }
            Message::EngineLatestChecked { latest, releases } => {
                self.engine_latest = latest;
                self.engine_releases = releases;
                self.engine_busy = false;
            }
            Message::EngineBusy(busy) => self.engine_busy = busy,
            Message::OllamaStatusLoaded(status) => self.ollama_status = Some(status),
            Message::StrataStatusLoaded(status) => self.strata_status = Some(status),
            Message::StrataUpdateChecked(note, available) => {
                self.strata_update_note = note;
                self.strata_update_available_version = available;
            }
            Message::ToggleToolGroup {
                anchor,
                default_open,
            } => {
                let next = !crate::tool_blocks::is_group_open(
                    &self.tool_group_overrides,
                    anchor,
                    default_open,
                );
                self.tool_group_overrides.insert(anchor, next);
            }
            Message::ToggleToolRow(key) => {
                if !self.tool_row_open.insert(key.clone()) {
                    self.tool_row_open.remove(&key);
                }
            }
            Message::ToggleMessageReasoning(id) => {
                if !self.reasoning_open_messages.insert(id) {
                    self.reasoning_open_messages.remove(&id);
                }
            }
            Message::EventLogLoaded(events) => self.event_log = events,
            Message::SelectSkillsTab(tab) => self.skills_tab = tab,
            Message::ReplyStarted => {
                self.context_notice = None;
                let now = now_millis();
                self.streaming = Some(StreamingReply {
                    text: String::new(),
                    reasoning: String::new(),
                    // Collapsed by default: the toggle line shows the live
                    // tail of the thinking; a click expands the full block.
                    reasoning_shown: false,
                    tokens: 0,
                    prompt_tokens: 0,
                    reasoning_tokens: 0,
                    started_millis: now,
                    first_token_millis: Some(now),
                    last_token_millis: now,
                    tools_used: Vec::new(),
                    live_drafts: Vec::new(),
                    tasks: Vec::new(),
                    live_segments: Vec::new(),
                    reported_completion_tokens: 0,
                    reported_reasoning_tokens: 0,
                    round_text_base_bytes: 0,
                    round_reasoning_base_bytes: 0,
                    draft_group_anchor: MessageId::new(),
                });
                self.pending_approvals.clear();
            }
            Message::ReplyToken { delta } => {
                if let Some(reply) = &mut self.streaming {
                    let now = now_millis();
                    reply.text.push_str(&delta);
                    if !delta.is_empty() {
                        reply.note_generation_activity_at(now);
                        match reply.live_segments.last_mut() {
                            Some(crate::tool_blocks::live::LiveSegment::Text { text, .. }) => {
                                text.push_str(&delta);
                            }
                            _ => reply.live_segments.push(
                                crate::tool_blocks::live::LiveSegment::Text {
                                    id: MessageId::new(),
                                    text: delta,
                                },
                            ),
                        }
                    }
                    recalc_live_tokens(reply);
                }
            }
            Message::ReplyReasoning { delta } => {
                if let Some(reply) = &mut self.streaming {
                    reply.reasoning.push_str(&delta);
                    if !delta.is_empty() {
                        reply.note_generation_activity_at(now_millis());
                        match reply.live_segments.last_mut() {
                            Some(crate::tool_blocks::live::LiveSegment::Thinking {
                                text, ..
                            }) => {
                                text.push_str(&delta);
                            }
                            _ => reply.live_segments.push(
                                crate::tool_blocks::live::LiveSegment::Thinking {
                                    id: MessageId::new(),
                                    text: delta,
                                },
                            ),
                        }
                    }
                    recalc_live_tokens(reply);
                }
            }
            Message::ToggleReasoning => {
                if let Some(reply) = &mut self.streaming {
                    reply.reasoning_shown = !reply.reasoning_shown;
                }
            }
            Message::ReplyTool {
                name,
                target,
                arguments,
            } => {
                if let Some(reply) = &mut self.streaming {
                    reply.note_tool_wait_start_at(now_millis());
                    let line = if target.is_empty() {
                        name.clone()
                    } else {
                        format!("{name} {target}")
                    };
                    reply.tools_used.push(line);
                    if let Some(pos) = reply.live_drafts.iter().position(|d| d.name == name) {
                        reply.live_drafts.remove(pos);
                    }
                    let parsed = crate::tool_blocks::target_from_args(&name, &arguments);
                    let raw_target = if !parsed.is_empty() { parsed } else { target };
                    let compact_target =
                        crate::tool_blocks::live::compact_target_label(&raw_target);
                    let size_label = crate::tool_blocks::write_size_label(&name, &arguments);
                    use crate::tool_blocks::live::LiveSegment;
                    let (anchor, pos) = match reply.live_segments.last() {
                        Some(LiveSegment::Tools { anchor, calls }) => (*anchor, calls.len()),
                        _ => {
                            let a = MessageId::new();
                            reply.live_segments.push(LiveSegment::Tools {
                                anchor: a,
                                calls: Vec::new(),
                            });
                            (a, 0)
                        }
                    };
                    let item = crate::tool_blocks::ToolCallItem {
                        key: format!("{anchor}:{pos}"),
                        result_message_id: None,
                        call_id: None,
                        name: name.clone(),
                        verb: crate::tool_blocks::row_verb(&name),
                        target: compact_target,
                        status: crate::tool_blocks::CallStatus::Pending,
                        output: String::new(),
                        size_label,
                        arguments,
                    };
                    if let Some(LiveSegment::Tools { calls, .. }) = reply.live_segments.last_mut() {
                        calls.push(item);
                    }
                }
            }
            Message::ReplyToolFinished {
                name,
                output,
                failed,
            } => {
                if let Some(reply) = &mut self.streaming {
                    for seg in reply.live_segments.iter_mut().rev() {
                        if let crate::tool_blocks::live::LiveSegment::Tools { calls, .. } = seg {
                            if let Some(call) = calls.iter_mut().find(|c| {
                                c.name == name
                                    && c.status == crate::tool_blocks::CallStatus::Pending
                            }) {
                                call.status = if failed {
                                    crate::tool_blocks::CallStatus::Failed
                                } else {
                                    crate::tool_blocks::status_of(&name, &output)
                                };
                                call.output = output;
                                break;
                            }
                        }
                    }
                }
            }
            Message::ReplyToolDraft {
                index,
                name,
                target,
                bytes,
                lines,
                tail,
            } => {
                if let Some(reply) = &mut self.streaming {
                    let entry = LiveToolDraft {
                        index,
                        name,
                        target,
                        bytes,
                        lines,
                        tail,
                    };
                    if let Some(slot) = reply.live_drafts.iter_mut().find(|d| d.index == index) {
                        *slot = entry;
                    } else {
                        reply.live_drafts.push(entry);
                    }
                }
            }
            Message::ToolApproval {
                id,
                name,
                arguments,
            } => {
                self.pending_approvals.push(ToolApprovalRequest {
                    id,
                    name,
                    arguments,
                });
            }
            Message::ApprovalResolved { id } => {
                self.pending_approvals.retain(|request| request.id != id);
            }
            Message::TodoList(tasks) => {
                self.apply_todo_list_for_chat(None, tasks);
            }
            Message::TodoListForChat { chat_id, tasks } => {
                self.apply_todo_list_for_chat(Some(chat_id), tasks);
            }
            Message::TerminalChatLockState { chat_id, reason } => {
                match &reason {
                    Some(r) => {
                        self.terminal_overflow_by_chat.insert(chat_id, r.clone());
                    }
                    None => {
                        self.terminal_overflow_by_chat.remove(&chat_id);
                    }
                }
                if self.current == Some(chat_id) {
                    self.terminal_overflow_reason = reason;
                }
            }
            Message::ToggleTodoRowExpanded(idx) => {
                if !self.todo_expanded_rows.remove(&idx) {
                    self.todo_expanded_rows.insert(idx);
                }
            }
            Message::ToggleTasksPopover => {
                self.tasks_popover_open = !self.tasks_popover_open;
            }
            Message::CloseTasksPopover => {
                self.tasks_popover_open = false;
            }
            Message::ChatTasksLoaded {
                chat_id,
                tasks,
                load_epoch,
            } => {
                let current_epoch = self.tasks_load_epoch.get(&chat_id).copied().unwrap_or(0);
                if load_epoch >= current_epoch {
                    self.tasks_by_chat.insert(chat_id, tasks.clone());
                    if self.current == Some(chat_id) {
                        self.chat_tasks = tasks;
                    }
                }
            }
            Message::ChatTasksVersionedLoaded {
                chat_id,
                tasks,
                load_epoch,
                revision,
            } => {
                let current_epoch = self.tasks_load_epoch.get(&chat_id).copied().unwrap_or(0);
                let floor_rev = self
                    .tasks_revision_floor
                    .get(&chat_id)
                    .copied()
                    .unwrap_or(0);
                let rev_ok = revision == 0 || revision >= floor_rev;
                if load_epoch >= current_epoch && rev_ok {
                    self.tasks_by_chat.insert(chat_id, tasks.clone());
                    if revision > floor_rev {
                        self.tasks_revision_floor.insert(chat_id, revision);
                    }
                    if self.current == Some(chat_id) {
                        self.chat_tasks = tasks;
                    }
                }
            }
            Message::OpenTasksPopover => {
                self.tasks_popover_open = true;
            }
            Message::ChatTasksLocalUpdated {
                chat_id,
                tasks,
                revision,
            } => {
                let _ = self.begin_tasks_load(chat_id);
                self.tasks_by_chat.insert(chat_id, tasks.clone());
                let cur_floor = self
                    .tasks_revision_floor
                    .get(&chat_id)
                    .copied()
                    .unwrap_or(0);
                if revision > cur_floor {
                    self.tasks_revision_floor.insert(chat_id, revision);
                }
                if self.current == Some(chat_id) {
                    self.chat_tasks = tasks.clone();
                    if let Some(reply) = &mut self.streaming {
                        reply.tasks = tasks;
                    }
                }
            }
            Message::ReplyUsage {
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
            } => {
                if let Some(reply) = &mut self.streaming {
                    if prompt_tokens > 0 {
                        reply.prompt_tokens = prompt_tokens;
                    }
                    reply.reported_completion_tokens = reply
                        .reported_completion_tokens
                        .saturating_add(completion_tokens);
                    reply.reported_reasoning_tokens = reply
                        .reported_reasoning_tokens
                        .saturating_add(reasoning_tokens);
                    reply.reasoning_tokens = reply.reported_reasoning_tokens;
                    reply.round_text_base_bytes = reply.text.len();
                    reply.round_reasoning_base_bytes = reply.reasoning.len();
                    recalc_live_tokens(reply);
                }
                if prompt_tokens > 0 {
                    self.last_usage = Some((prompt_tokens, completion_tokens));
                    self.compacted_context_estimate = None;
                }
                // Prompt tokens are RE-SENT every agent round, so summing
                // them inflates "this chat" into the thousands; the context
                // size is the LATEST prompt, while generated tokens (incl.
                // reasoning) genuinely accumulate. Zero-prompt usage frames
                // never overwrite a real prompt size or post-compact estimate.
                let next_prompt = if prompt_tokens > 0 {
                    prompt_tokens
                } else {
                    self.session_tokens.0
                };
                self.session_tokens = (
                    next_prompt,
                    self.session_tokens.1.saturating_add(completion_tokens),
                );
            }
            Message::ReplyFinished => {
                // The worker persisted the full reply through the store;
                // the ephemeral buffer simply closes. Its final throughput
                // and totals stay visible under the message list.
                if let Some(reply) = &mut self.streaming {
                    let now = now_millis();
                    let tps = reply.tokens_per_second(now);
                    let active_ms = reply.active_generation_ms(now).max(0);
                    self.last_tok_per_second = Some(tps);
                    self.last_reply_stats =
                        Some((reply.tokens, tps, active_ms, reply.reasoning_tokens));
                }
                self.streaming = None;
                self.pending_user = None;
                self.pending_user_question = None;
                self.pending_attachments.clear();
            }
            Message::Error(message) => {
                self.streaming = None;
                self.pending_user = None;
                self.pending_attachments.clear();
                self.engine_busy = false;
                // A failed model load must not leave the UI in the loading
                // state — otherwise no other model can be launched.
                self.loading_model = None;
                self.error_expanded = false;
                self.last_error = Some(message);
            }
            Message::DismissError => self.last_error = None,
            Message::ToggleErrorExpanded => self.error_expanded = !self.error_expanded,
        }

        if self.current != prev_current_for_tasks {
            self.chat_tasks = self
                .current
                .and_then(|id| self.tasks_by_chat.get(&id).cloned())
                .unwrap_or_default();
        }
    }

    /// Conversations matching the current filter.
    pub fn visible_chats(&self) -> impl Iterator<Item = &Chat> {
        let filter = self.chat_filter.trim().to_lowercase();
        self.chats
            .iter()
            .filter(move |chat| filter.is_empty() || chat.title().to_lowercase().contains(&filter))
    }

    /// Ungrouped conversations matching the current filter (sidebar root list).
    pub fn visible_ungrouped_chats(&self) -> impl Iterator<Item = &Chat> {
        self.visible_chats()
            .filter(|chat| chat.project_id().is_none())
    }

    /// Conversations of one project matching the current filter.
    pub fn visible_chats_in<'a>(
        &'a self,
        project_id: ProjectId,
    ) -> impl Iterator<Item = &'a Chat> + 'a {
        self.visible_chats()
            .filter(move |chat| chat.project_id() == Some(project_id))
    }

    /// The open conversation, if any.
    pub fn current_chat(&self) -> Option<&Chat> {
        self.current
            .and_then(|id| self.chats.iter().find(|chat| chat.id() == id))
    }
}

pub(crate) fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or_default()
}

/// Bottom bar primary sections: (section, label, monochrome text icon).
pub fn sidebar_primary_nav() -> [(NavSection, &'static str, &'static str); 4] {
    [
        (NavSection::Library, "Library", "\u{2b21}"),
        (NavSection::ModelSearch, "Search", "\u{2315}"),
        (NavSection::Monitor, "Monitor", "\u{25f7}"),
        (NavSection::Settings, "Settings", "\u{2699}"),
    ]
}

/// Sections moved under the bottom bar `More` popup menu.
pub fn sidebar_more_nav() -> [(NavSection, &'static str, &'static str); 4] {
    [
        (NavSection::Engines, "Engines", "\u{25a3}"),
        (NavSection::Skills, "Skills", "\u{2692}"),
        (NavSection::Server, "Server", "\u{25a5}"),
        (NavSection::CloudProviders, "Providers", "\u{2601}"),
    ]
}

/// Text to send again for a message row: the user message itself, or the nearest preceding user turn for an assistant reply.
pub fn resend_target_text(
    messages: &[tessari_chat_core::chats::ChatMessage],
    target: tessari_chat_types::MessageId,
) -> Option<String> {
    use tessari_chat_core::chats::Role;
    let position = messages.iter().position(|m| m.id() == target)?;
    if messages[position].role() == Role::User {
        return Some(messages[position].content().to_string());
    }
    messages[..position]
        .iter()
        .rev()
        .find(|m| m.role() == Role::User)
        .map(|m| m.content().to_string())
}

/// Whether auto-follow of chat scroll stays enabled given distance from bottom in px.
/// Production pin state for the virtualized list comes from `ListState` `scroll_anchor` (`is_scrolled`).
#[cfg(test)]
pub fn next_stick_to_bottom(_current: bool, distance_to_bottom_px: f64) -> bool {
    distance_to_bottom_px <= 24.0
}

/// Effective context size in K tokens from chip preset and custom input state.
pub fn effective_context_k_value(custom_mode: bool, custom_text: &str, preset_k: u32) -> u32 {
    if custom_mode {
        custom_text
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|v| *v > 0)
            .unwrap_or(preset_k)
    } else {
        preset_k
    }
}

#[cfg(test)]
mod tests {
    use tessari_chat_core::chats::Role;

    use super::*;

    fn chat(title: &str) -> Chat {
        let mut chat = Chat::new(ChatId::new(), std::time::SystemTime::now());
        chat.set_title(title).unwrap();
        chat
    }

    #[test]
    fn filter_matches_title_case_insensitively() {
        let mut state = AppState::default();
        state.update(Message::ChatsLoaded(vec![
            chat("Rust notes"),
            chat("Cooking"),
        ]));
        state.update(Message::FilterChanged("RUST".to_string()));
        let visible: Vec<_> = state.visible_chats().map(|chat| chat.title()).collect();
        assert_eq!(visible, vec!["Rust notes"]);
    }

    #[test]
    fn chat_mode_updated_updates_list_entry_without_touching_current_or_attachments() {
        use tessari_chat_core::chats::ChatMode;

        let mut state = AppState::default();
        let mut a = chat("A");
        let mut b = chat("B");
        a.set_chat_mode(ChatMode::Coding);
        b.set_chat_mode(ChatMode::Chat);
        let id_a = a.id();
        let id_b = b.id();
        state.update(Message::ChatsLoaded(vec![a.clone(), b.clone()]));
        state.update(Message::SelectChat(id_a));
        state.update(Message::PendingUser(Some("pending".to_string())));
        state.pending_attachments = vec!["/tmp/photo.png".to_string()];
        state.draft = "draft stays".to_string();
        state.last_error = Some("prior error".to_string());

        let mut updated_b = b.clone();
        updated_b.set_chat_mode(ChatMode::Coding);
        state.update(Message::ChatModeUpdated(updated_b));

        assert_eq!(state.current, Some(id_a), "current stays on chat A");
        assert_eq!(state.chats[0].id(), id_a, "list order unchanged");
        assert_eq!(state.chats[1].id(), id_b, "chat B still second");
        assert_eq!(
            state.chats[1].chat_mode(),
            ChatMode::Coding,
            "chat B mode updated in place"
        );
        assert_eq!(
            state.chats[0].chat_mode(),
            ChatMode::Coding,
            "chat A already Coding"
        );
        assert_eq!(
            state.pending_attachments,
            vec!["/tmp/photo.png".to_string()]
        );
        assert_eq!(state.draft, "draft stays");
        assert_eq!(state.pending_user.as_deref(), Some("pending"));
        assert_eq!(state.last_error.as_deref(), Some("prior error"));

        let mut updated_a = a.clone();
        updated_a.set_chat_mode(ChatMode::Chat);
        state.update(Message::ChatModeUpdated(updated_a));
        assert_eq!(
            state.chats[0].chat_mode(),
            ChatMode::Chat,
            "chat A flipped to Chat"
        );
        assert_eq!(
            state.chats[1].chat_mode(),
            ChatMode::Coding,
            "chat B still Coding"
        );
        assert_eq!(state.chats.len(), 2);
    }

    #[test]
    fn upsert_moves_chat_to_front_and_selects_it() {
        let mut state = AppState::default();
        let first = chat("one");
        let id = first.id();
        state.update(Message::ChatsLoaded(vec![first]));
        state.update(Message::ChatUpserted(chat("two")));
        assert_eq!(state.chats.len(), 2);
        assert_eq!(state.chats[0].title(), "two");
        state.update(Message::SelectChat(id));
        assert_eq!(state.current_chat().unwrap().title(), "one");
    }

    #[test]
    fn draft_and_error_lifecycle() {
        let mut state = AppState::default();
        state.update(Message::DraftChanged("hello".to_string()));
        assert_eq!(state.draft, "hello");
        state.update(Message::Error("boom".to_string()));
        assert!(state.last_error.is_some());
        state.update(Message::DismissError);
        assert!(state.last_error.is_none());
    }

    #[test]
    fn streaming_reply_accumulates_and_measures_tps() {
        let mut state = AppState::default();
        state.update(Message::ReplyStarted);
        state.update(Message::ReplyToken {
            delta: "hel".into(),
        });
        state.update(Message::ReplyToken { delta: "lo".into() });
        state.update(Message::ReplyUsage {
            prompt_tokens: 3,
            completion_tokens: 2,
            reasoning_tokens: 0,
        });
        let reply = state.streaming.as_ref().unwrap();
        assert_eq!(reply.text, "hello");
        assert_eq!(reply.tokens, 2);
        // ISSUE-20261226-3: tok/s is total output tokens over active generation
        // time (span open from ReplyStarted to now): 2 tokens over 1.0 s = 2.0.
        assert_eq!(reply.tokens_per_second(reply.started_millis + 1000), 2.0);
        state.update(Message::ReplyFinished);
        assert!(state.streaming.is_none());
    }

    #[test]
    fn usage_and_window_feed_the_top_bar() {
        let mut state = AppState::default();
        state.update(Message::ContextWindow(Some(262_144)));
        state.update(Message::ReplyStarted);
        state.update(Message::ReplyUsage {
            prompt_tokens: 28_800,
            completion_tokens: 120,
            reasoning_tokens: 40,
        });
        assert_eq!(state.context_window, Some(262_144));
        assert_eq!(state.last_usage, Some((28_800, 120)));
        assert_eq!(state.streaming.as_ref().unwrap().reasoning_tokens, 40);
        state.update(Message::ReplyFinished);
        // The figure persists after the reply closes.
        assert_eq!(state.last_usage, Some((28_800, 120)));
    }

    #[test]
    fn role_enum_still_derives_debug() {
        // Guard: roles flow into the composer send path unchanged.
        assert_eq!(format!("{:?}", Role::User), "User");
    }

    fn project(name: &str) -> ChatProject {
        ChatProject::new(ProjectId::new(), name, std::time::SystemTime::now())
    }

    #[test]
    fn project_lifecycle_updates_state() {
        let mut state = AppState::default();
        let project = project("Work");
        let id = project.id();
        state.update(Message::ProjectsLoaded(vec![project]));
        assert_eq!(state.projects.len(), 1);

        // Deleting a project ungroups its chats in the view state too.
        let mut grouped = chat("grouped");
        grouped.set_project_id(Some(id));
        state.update(Message::ChatsLoaded(vec![grouped]));
        state.update(Message::ConfirmDelete(DeleteSubject::Project(id)));
        assert_eq!(state.confirm_delete, Some(DeleteSubject::Project(id)));
        state.update(Message::CancelDelete);
        assert_eq!(state.confirm_delete, None);
        state.update(Message::ProjectDeleted(id));
        assert!(state.projects.is_empty());
        assert!(state.collapsed_projects.is_empty());
        assert_eq!(state.chats[0].project_id(), None);
    }

    #[test]
    fn project_groups_collapse_and_expand() {
        let mut state = AppState::default();
        let id = ProjectId::new();
        state.update(Message::ToggleProject(id));
        assert!(state.collapsed_projects.contains(&id));
        state.update(Message::ToggleProject(id));
        assert!(!state.collapsed_projects.contains(&id));
    }

    #[test]
    fn rename_subject_tracks_sidebar_item() {
        let mut state = AppState::default();
        let original = chat("one");
        let chat_id = original.id();
        state.update(Message::ChatsLoaded(vec![original]));
        state.update(Message::StartRename(RenameSubject::Chat(chat_id)));
        assert_eq!(state.renaming, Some(RenameSubject::Chat(chat_id)));
        // The upserted row with the SAME id (rename persisted) closes the editor.
        let renamed = Chat::from_parts(
            chat_id,
            "renamed".to_string(),
            std::time::SystemTime::now(),
            std::time::SystemTime::now(),
            Vec::new(),
            None,
            None,
        );
        state.update(Message::ChatUpserted(renamed));
        assert_eq!(state.renaming, None);
    }

    fn download(key: &str) -> ActiveDownload {
        ActiveDownload {
            key: key.to_string(),
            file_name: "model.gguf".to_string(),
            engine: "llama.cpp".to_string(),
            downloaded: 0,
            total: None,
            started_millis: 1_000,
            done: false,
        }
    }

    #[test]
    fn download_progress_tracks_total_and_speed() {
        let mut state = AppState::default();
        state.update(Message::DownloadStarted {
            key: "a/m.gguf".to_string(),
            file_name: "m.gguf".to_string(),
            engine: "llama.cpp".to_string(),
        });
        state.update(Message::DownloadTotal {
            key: "a/m.gguf".to_string(),
            total: 2_000,
        });
        state.update(Message::DownloadProgress {
            key: "a/m.gguf".to_string(),
            downloaded: 1_000,
        });
        // Pin the clock: DownloadStarted stamps real wall time, which would
        // make the speed assertion below depend on the machine's date.
        let item = state
            .downloads
            .iter_mut()
            .find(|d| d.key == "a/m.gguf")
            .expect("download tracked");
        item.started_millis = 1_000;
        let item = &*item;
        assert_eq!(item.total, Some(2_000));
        assert!((item.ratio().unwrap() - 0.5).abs() < f64::EPSILON);
        // 1000 bytes over 1 second.
        assert!((item.bytes_per_second(2_000) - 1000.0).abs() < f64::EPSILON);
        state.update(Message::DownloadFinished {
            key: "a/m.gguf".to_string(),
        });
        assert!(state.downloads[0].done);
    }

    #[test]
    fn message_collapses_and_unfolds() {
        let mut state = AppState::default();
        let id = tessari_chat_types::MessageId::new();
        state.update(Message::ToggleMessageCollapsed(id));
        assert!(state.collapsed_messages.contains(&id));
        state.update(Message::ToggleMessageCollapsed(id));
        assert!(!state.collapsed_messages.contains(&id));
    }

    #[test]
    fn download_ratio_is_none_without_total() {
        let item = download("a/m.gguf");
        assert!(item.ratio().is_none());
    }

    #[test]
    fn approvals_dock_lifecycle() {
        let mut state = AppState::default();
        state.update(Message::ToolApproval {
            id: "ap-0-0".to_string(),
            name: "write_file".to_string(),
            arguments: r#"{"path":"a.txt"}"#.to_string(),
        });
        assert_eq!(state.pending_approvals.len(), 1);
        state.update(Message::ApprovalResolved {
            id: "ap-0-0".to_string(),
        });
        assert!(state.pending_approvals.is_empty());
        // A new reply resets the dock.
        state.update(Message::ToolApproval {
            id: "ap-1-0".to_string(),
            name: "delete_file".to_string(),
            arguments: r#"{"path":"a.txt"}"#.to_string(),
        });
        state.update(Message::ReplyStarted);
        assert!(state.pending_approvals.is_empty());
        assert!(state.streaming.is_some());
    }

    #[test]
    fn repeated_identical_tool_calls_are_not_deduplicated_in_live_activity() {
        let mut state = AppState::default();
        state.update(Message::ReplyStarted);
        for _ in 0..3 {
            state.update(Message::ReplyTool {
                name: "write".to_string(),
                target: "a.rs".to_string(),
                arguments: r#"{"file_path":"a.rs"}"#.to_string(),
            });
        }
        let reply = state.streaming.as_ref().expect("streaming active");
        assert_eq!(
            reply.tools_used.len(),
            3,
            "three identical write calls stay three rows"
        );
    }

    #[test]
    fn group_row_and_reasoning_toggles_flip_effective_state_deterministically() {
        let mut state = AppState::default();
        let group = tessari_chat_types::MessageId::new();
        assert!(crate::tool_blocks::is_group_open(
            &state.tool_group_overrides,
            group,
            true,
        ));
        state.update(Message::ToggleToolGroup {
            anchor: group,
            default_open: true,
        });
        assert!(!crate::tool_blocks::is_group_open(
            &state.tool_group_overrides,
            group,
            true,
        ));
        state.update(Message::ToggleToolGroup {
            anchor: group,
            default_open: true,
        });
        assert!(crate::tool_blocks::is_group_open(
            &state.tool_group_overrides,
            group,
            true,
        ));

        state.update(Message::ToggleToolRow("row-k".to_string()));
        assert!(state.tool_row_open.contains("row-k"));
        state.update(Message::ToggleToolRow("row-k".to_string()));
        assert!(!state.tool_row_open.contains("row-k"));

        let think_id = tessari_chat_types::MessageId::new();
        state.update(Message::ToggleMessageReasoning(think_id));
        assert!(state.reasoning_open_messages.contains(&think_id));
        state.update(Message::ToggleMessageReasoning(think_id));
        assert!(!state.reasoning_open_messages.contains(&think_id));
    }

    #[test]
    fn live_drafts_keyed_by_index_keep_parallel_calls_without_loss() {
        let mut state = AppState::default();
        state.update(Message::ReplyStarted);
        state.update(Message::ReplyToolDraft {
            index: 0,
            name: "write".to_string(),
            target: "a.rs".to_string(),
            bytes: 10,
            lines: 1,
            tail: "one".to_string(),
        });
        state.update(Message::ReplyToolDraft {
            index: 1,
            name: "write".to_string(),
            target: "b.rs".to_string(),
            bytes: 20,
            lines: 2,
            tail: "two".to_string(),
        });
        // Same index updates in place; distinct indices are never deduplicated by text.
        state.update(Message::ReplyToolDraft {
            index: 0,
            name: "write".to_string(),
            target: "a.rs".to_string(),
            bytes: 35,
            lines: 2,
            tail: "updated".to_string(),
        });
        let reply = state.streaming.as_ref().expect("streaming active");
        assert_eq!(reply.live_drafts.len(), 2);
        assert_eq!(reply.live_drafts[0].bytes, 35);
        assert_eq!(reply.live_drafts[1].target, "b.rs");
    }

    #[test]
    fn model_tabs_update_independently_and_strata_catalog_lifecycle() {
        use crate::model_tabs::{ModelTab, StrataCatalogRow};
        let mut state = AppState::default();
        assert_eq!(state.catalog_tab, ModelTab::All);
        assert_eq!(state.library_tab, ModelTab::All);

        state.update(Message::SelectLibraryTab(ModelTab::Strata));
        assert_eq!(state.library_tab, ModelTab::Strata);
        assert_eq!(state.catalog_tab, ModelTab::All);

        state.catalog_selected = Some("org/repo".to_string());
        state.update(Message::SelectCatalogTab(ModelTab::TessariAi));
        assert_eq!(state.catalog_tab, ModelTab::TessariAi);
        assert_eq!(state.library_tab, ModelTab::Strata);
        assert_eq!(state.catalog_selected, None);

        state.update(Message::StrataCatalogLoading);
        assert!(state.strata_catalog_loading);
        assert!(!state.strata_catalog_loaded);
        let row = StrataCatalogRow {
            family: "qwen".to_string(),
            family_title: "Qwen".to_string(),
            model: "Q2_0".to_string(),
            catalog_id: "q2_0".to_string(),
            about: "a".to_string(),
            download_bytes: 100,
            ram_needed_gb: None,
            on_this_pc: "fits".to_string(),
            installed: false,
        };
        state.update(Message::StrataCatalogLoaded(vec![row.clone()]));
        assert!(!state.strata_catalog_loading);
        assert!(state.strata_catalog_loaded);
        assert_eq!(state.strata_catalog, vec![row]);
    }

    #[test]
    fn strata_family_and_variant_picker_state_transitions() {
        use crate::model_tabs::{ModelTab, StrataCatalogRow};
        let row = |id: &str, fam: &str, model: &str| StrataCatalogRow {
            family: fam.to_string(),
            family_title: format!("Title {fam}"),
            model: model.to_string(),
            catalog_id: id.to_string(),
            about: "about".to_string(),
            download_bytes: 100,
            ram_needed_gb: None,
            on_this_pc: "fits".to_string(),
            installed: false,
        };
        let mut state = AppState {
            strata_catalog: vec![
                row("c-compact", "qwen", "Compact"),
                row("c-balanced", "qwen", "Balanced"),
                row("g-s", "glimmer", "IQ3_S"),
            ],
            ..AppState::default()
        };

        // Opening a family selects its first variant and closes variant dropdown.
        state.strata_variant_menu_open = true;
        state.update(Message::SelectStrataFamily("qwen".to_string()));
        assert_eq!(state.strata_selected_family.as_deref(), Some("qwen"));
        assert_eq!(state.strata_variant_choice.as_deref(), Some("c-compact"));
        assert!(
            !state.strata_variant_menu_open,
            "opening a family closes stale variant menu"
        );

        // Toggle dropdown + pick a specific variant closes dropdown and keeps family open.
        state.update(Message::ToggleStrataVariantMenu);
        assert!(state.strata_variant_menu_open);
        state.update(Message::SelectStrataVariant("c-balanced".to_string()));
        assert_eq!(state.strata_variant_choice.as_deref(), Some("c-balanced"));
        assert!(!state.strata_variant_menu_open);

        // Foreign variant id (from another family) is ignored.
        state.update(Message::SelectStrataVariant("g-s".to_string()));
        assert_eq!(state.strata_variant_choice.as_deref(), Some("c-balanced"));

        // Switching to another family resets choice to that family's first variant.
        state.update(Message::SelectStrataFamily("glimmer".to_string()));
        assert_eq!(state.strata_selected_family.as_deref(), Some("glimmer"));
        assert_eq!(state.strata_variant_choice.as_deref(), Some("g-s"));

        // Clicking open family again collapses it and clears variant menu.
        state.strata_variant_menu_open = true;
        state.update(Message::SelectStrataFamily("glimmer".to_string()));
        assert_eq!(state.strata_selected_family, None);
        assert_eq!(state.strata_variant_choice, None);
        assert!(!state.strata_variant_menu_open);

        // Catalog refresh keeps a still-valid selection and repairs a removed variant.
        state.update(Message::SelectStrataFamily("qwen".to_string()));
        state.update(Message::SelectStrataVariant("c-balanced".to_string()));
        state.update(Message::StrataCatalogLoaded(vec![
            row("c-compact", "qwen", "Compact"),
            row("g-s", "glimmer", "IQ3_S"),
        ]));
        assert_eq!(state.strata_selected_family.as_deref(), Some("qwen"));
        assert_eq!(
            state.strata_variant_choice.as_deref(),
            Some("c-compact"),
            "removed variant choice repaired to first remaining variant of open family"
        );

        // Changing catalog tab clears expanded Strata family state.
        state.update(Message::SelectCatalogTab(ModelTab::All));
        assert_eq!(state.strata_selected_family, None);
        assert_eq!(state.strata_variant_choice, None);
        assert!(!state.strata_variant_menu_open);
    }

    #[test]
    fn sidebar_bottom_nav_split_and_more_popup_transitions() {
        let primary = sidebar_primary_nav();
        assert_eq!(
            primary.map(|(_, label, _)| label),
            ["Library", "Search", "Monitor", "Settings"]
        );
        assert_eq!(
            primary.map(|(s, _, _)| s),
            [
                NavSection::Library,
                NavSection::ModelSearch,
                NavSection::Monitor,
                NavSection::Settings
            ]
        );
        let more = sidebar_more_nav();
        assert_eq!(
            more.map(|(s, _, _)| s),
            [
                NavSection::Engines,
                NavSection::Skills,
                NavSection::Server,
                NavSection::CloudProviders
            ]
        );
        assert_eq!(
            more.map(|(_, label, _)| label),
            ["Engines", "Skills", "Server", "Providers"]
        );

        let mut state = AppState::default();
        assert!(!state.sidebar_more_open);
        state.update(Message::ToggleSidebarMore);
        assert!(state.sidebar_more_open);
        state.update(Message::ToggleSidebarMore);
        assert!(!state.sidebar_more_open);
        state.update(Message::ToggleSidebarMore);
        assert!(state.sidebar_more_open);
        state.update(Message::Nav(NavSection::Skills));
        assert!(!state.sidebar_more_open);
        assert_eq!(state.nav, NavSection::Skills);
        state.update(Message::ToggleSidebarMore);
        assert!(state.sidebar_more_open);
        state.update(Message::Nav(NavSection::Server));
        assert_eq!(state.nav, NavSection::Server);
        assert!(!state.sidebar_more_open);
        state.update(Message::ToggleSidebarMore);
        state.update(Message::CloseSidebarMore);
        assert!(!state.sidebar_more_open);
    }

    #[test]
    fn copy_toast_only_hides_for_latest_sequence() {
        let mut state = AppState::default();
        assert!(!state.copy_toast_visible);
        state.update(Message::ShowCopyToast);
        assert!(state.copy_toast_visible);
        let first = state.copy_toast_seq;
        state.update(Message::ShowCopyToast);
        let second = state.copy_toast_seq;
        assert!(second > first);
        state.update(Message::HideCopyToast(first));
        assert!(
            state.copy_toast_visible,
            "stale timer must not hide newer toast"
        );
        state.update(Message::HideCopyToast(second));
        assert!(!state.copy_toast_visible);
    }

    #[test]
    fn resend_target_text_picks_user_message_or_preceding_user_turn() {
        use tessari_chat_core::chats::{ChatMessage, Role};
        let mk = |role, text: &str| {
            ChatMessage::new(
                tessari_chat_types::MessageId::new(),
                tessari_chat_types::ChatId::new(),
                role,
                text,
                std::time::SystemTime::now(),
            )
            .expect("valid message")
        };
        let u1 = mk(Role::User, "first question");
        let u1_id = u1.id();
        let a1 = mk(Role::Assistant, "first answer");
        let a1_id = a1.id();
        let u2 = mk(Role::User, "second question");
        let u2_id = u2.id();
        let messages = vec![u1, a1, u2];
        assert_eq!(
            resend_target_text(&messages, u1_id).as_deref(),
            Some("first question")
        );
        assert_eq!(
            resend_target_text(&messages, a1_id).as_deref(),
            Some("first question")
        );
        assert_eq!(
            resend_target_text(&messages, u2_id).as_deref(),
            Some("second question")
        );
        assert_eq!(
            resend_target_text(&messages, tessari_chat_types::MessageId::new()),
            None
        );
    }

    #[test]
    fn stick_to_bottom_unpins_when_away_and_repins_at_bottom() {
        assert!(next_stick_to_bottom(true, 0.0));
        assert!(next_stick_to_bottom(true, 20.0));
        assert!(
            !next_stick_to_bottom(true, 120.0),
            "user scrolled up: auto-scroll must stop"
        );
        assert!(
            !next_stick_to_bottom(false, 300.0),
            "stays unpinned while far from bottom"
        );
        assert!(
            next_stick_to_bottom(false, 10.0),
            "scrolling back to bottom re-pins"
        );
    }

    #[test]
    fn effective_context_k_ignores_hidden_custom_text_unless_custom_mode() {
        assert_eq!(
            effective_context_k_value(false, "16", 64),
            64,
            "stale hidden input text must not override restored preset/chip"
        );
        assert_eq!(effective_context_k_value(false, "16", 128), 128);
        assert_eq!(
            effective_context_k_value(true, "32", 16),
            32,
            "typed custom K wins in custom mode"
        );
        assert_eq!(
            effective_context_k_value(true, "", 64),
            64,
            "empty custom input falls back to current context_k"
        );
        assert_eq!(
            effective_context_k_value(true, "abc", 32),
            32,
            "invalid custom text falls back to context_k"
        );
        assert_eq!(
            effective_context_k_value(true, " 0 ", 32),
            32,
            "zero is not a usable context size"
        );
    }

    #[test]
    fn stale_chats_loaded_never_drops_newer_compaction_user_rows() {
        use std::time::{Duration, SystemTime};
        let mut state = AppState::default();
        let mut stale = chat("compaction stale guard");
        let cid = stale.id();
        let m1 = tessari_chat_core::chats::ChatMessage::new(
            tessari_chat_types::MessageId::new(),
            cid,
            Role::Assistant,
            "first",
            SystemTime::now(),
        )
        .unwrap_or_else(|e| panic!("m1: {e}"));
        stale.append(m1, SystemTime::now());
        let mut fresh = stale.clone();
        let m2 = tessari_chat_core::chats::ChatMessage::new(
            tessari_chat_types::MessageId::new(),
            cid,
            Role::User,
            "/compact",
            SystemTime::now() + Duration::from_millis(5),
        )
        .unwrap_or_else(|e| panic!("m2: {e}"));
        fresh.append(m2, SystemTime::now());
        state.chats = vec![fresh];
        state.update(Message::ChatsLoaded(vec![stale]));
        assert_eq!(
            state.chats[0].messages().len(),
            2,
            "stale snapshot must not drop newer rows"
        );
    }

    #[test]
    fn zero_prompt_usage_after_compaction_keeps_estimate_and_last_usage() {
        let mut state = AppState {
            context_window: Some(1_048_576),
            ..Default::default()
        };
        state.update(Message::ReplyUsage {
            prompt_tokens: 850_000,
            completion_tokens: 100,
            reasoning_tokens: 10,
        });
        assert_eq!(state.last_usage, Some((850_000, 100)));
        state.update(Message::CompactionStatus(
            crate::views::compaction::CompactionProgressEvent::Completed {
                before_used_pct: 81,
                after_used_pct: 3,
                after_tokens_est: 31_000,
            },
        ));
        assert_eq!(state.context_occupancy(), Some((31_000, true)));
        state.update(Message::ReplyUsage {
            prompt_tokens: 0,
            completion_tokens: 5,
            reasoning_tokens: 0,
        });
        assert_eq!(state.compacted_context_estimate, Some(31_000));
        assert_eq!(state.last_usage, Some((850_000, 100)));
        assert_eq!(state.session_tokens.0, 850_000);
        assert_eq!(state.context_occupancy(), Some((31_000, true)));
    }
}
