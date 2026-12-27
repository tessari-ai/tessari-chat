//! Pure MCP settings page state, messages and masked row DTOs (no GPUI or storage deps).

use std::collections::BTreeMap;

use tessari_chat_types::{McpAuthMode, McpTransport};

use crate::mcp_market::{McpMarketMsg, McpMarketState};

/// Exact usage line for `/mcp` syntax errors.
pub const MCP_USAGE_TEXT: &str = "usage: /mcp [list|status|test [<server-name>]]";
/// First-use empty state copy (reason + value + action).
pub const MCP_EMPTY_STATE_TEXT: &str =
    "No MCP servers configured. Add a stdio command or remote URL, or paste mcpServers JSON.";
/// Mask placeholder never written back to DB as a secret value.
pub const MCP_UI_SECRET_MASK: &str = "****";

/// One masked MCP server row for the Settings page and slash summaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerRowData {
    pub id: String,
    pub name: String,
    pub transport: McpTransport,
    pub command: Option<String>,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub url: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub enabled: bool,
    pub auth_mode: McpAuthMode,
    pub client_id: Option<String>,
    pub scope: Option<String>,
    pub callback_port: Option<u16>,
    pub has_client_secret: bool,
    pub protocol: String,
    pub timeout_ms: Option<u64>,
    pub status_label: String,
    pub status_line: String,
}

impl Default for McpServerRowData {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            transport: McpTransport::Stdio,
            command: None,
            args: Vec::new(),
            env: BTreeMap::new(),
            url: None,
            headers: BTreeMap::new(),
            enabled: false,
            auth_mode: McpAuthMode::None,
            client_id: None,
            scope: None,
            callback_port: None,
            has_client_secret: false,
            protocol: "auto".to_string(),
            timeout_ms: None,
            status_label: "Disabled".to_string(),
            status_line: "Disabled".to_string(),
        }
    }
}

/// Edit/create form draft. Secret fields stay empty on edit so they never overwrite stored values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpFormDraft {
    pub editing_id: Option<String>,
    pub name: String,
    pub transport: McpTransport,
    pub command: String,
    pub args_text: String,
    pub env_text: String,
    pub url: String,
    pub headers_text: String,
    pub enabled: bool,
    pub auth_mode: McpAuthMode,
    pub client_id: String,
    pub client_secret: String,
    pub has_client_secret: bool,
    pub scope: String,
    pub callback_port: String,
    pub protocol: String,
    pub timeout_ms: String,
    pub secret_unchanged: bool,
}

impl Default for McpFormDraft {
    fn default() -> Self {
        Self {
            editing_id: None,
            name: String::new(),
            transport: McpTransport::Stdio,
            command: String::new(),
            args_text: String::new(),
            env_text: String::new(),
            url: String::new(),
            headers_text: String::new(),
            enabled: false,
            auth_mode: McpAuthMode::None,
            client_id: String::new(),
            client_secret: String::new(),
            has_client_secret: false,
            scope: String::new(),
            callback_port: String::new(),
            protocol: "auto".to_string(),
            timeout_ms: String::new(),
            secret_unchanged: false,
        }
    }
}

fn env_lines_from(map: &BTreeMap<String, String>, sep: &str) -> String {
    map.keys()
        .map(|k| format!("{k}{sep}"))
        .collect::<Vec<_>>()
        .join("\n")
}

impl McpFormDraft {
    /// Builds an edit draft from a masked row: secret values empty, existing keys listed.
    pub fn from_row(row: &McpServerRowData) -> Self {
        Self {
            editing_id: Some(row.id.clone()),
            name: row.name.clone(),
            transport: row.transport,
            command: row.command.clone().unwrap_or_default(),
            args_text: row.args.join("\n"),
            env_text: Self::masked_env_lines(&row.env),
            url: row.url.clone().unwrap_or_default(),
            headers_text: Self::masked_header_lines(&row.headers),
            enabled: row.enabled,
            auth_mode: row.auth_mode,
            client_id: row.client_id.clone().unwrap_or_default(),
            client_secret: String::new(),
            has_client_secret: row.has_client_secret,
            scope: row.scope.clone().unwrap_or_default(),
            callback_port: row.callback_port.map(|p| p.to_string()).unwrap_or_default(),
            protocol: row.protocol.clone(),
            timeout_ms: row.timeout_ms.map(|t| t.to_string()).unwrap_or_default(),
            secret_unchanged: true,
        }
    }

    /// Validates user input on submit; errors never echo typed secret values.
    pub fn validate(&self) -> Result<(), String> {
        let name = self.name.trim();
        if name.is_empty() || name.chars().count() > 128 || name.chars().any(char::is_control) {
            return Err(
                "Name is required (1 to 128 characters, no control characters)".to_string(),
            );
        }
        match self.transport {
            McpTransport::Stdio => {
                if self.command.trim().is_empty() {
                    return Err("Command is required for stdio servers".to_string());
                }
            }
            McpTransport::Http => {
                let url = self.url.trim();
                let ok_scheme = url.starts_with("https://") || url.starts_with("http://");
                let rest = url.split_once("://").map(|(_, r)| r).unwrap_or("");
                if !ok_scheme || rest.is_empty() || url.chars().any(char::is_whitespace) {
                    return Err("URL must be a valid http:// or https:// address".to_string());
                }
            }
        }
        if !matches!(self.protocol.as_str(), "auto" | "legacy" | "2026-07-28") {
            return Err("Protocol must be one of auto, legacy or 2026-07-28".to_string());
        }
        validate_env_lines(&self.env_text)?;
        validate_header_lines(&self.headers_text)?;
        if !self.callback_port.trim().is_empty() {
            match self.callback_port.trim().parse::<u16>() {
                Ok(p) if p >= 1 => {}
                _ => return Err("Callback port must be a port number from 1 to 65535".to_string()),
            }
        }
        if !self.timeout_ms.trim().is_empty() {
            match self.timeout_ms.trim().parse::<u64>() {
                Ok(t) if t >= 1 => {}
                _ => return Err("Tool timeout (timeout_ms) must be a positive integer".to_string()),
            }
        }
        Ok(())
    }

    pub fn masked_env_lines(map: &BTreeMap<String, String>) -> String {
        env_lines_from(map, "=")
    }

    pub fn masked_header_lines(map: &BTreeMap<String, String>) -> String {
        env_lines_from(map, ": ")
    }
}

/// Parses `KEY=VALUE` lines into a map; errors carry line number only, never the value.
pub fn parse_env_lines(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for (idx, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let Some((k, v)) = raw.split_once('=') else {
            return Err(format!("Environment line {}: expected KEY=VALUE", idx + 1));
        };
        let key = k.trim();
        if key.is_empty() || key.chars().any(char::is_whitespace) {
            return Err(format!(
                "Environment line {}: key must be non-empty without spaces",
                idx + 1
            ));
        }
        out.insert(key.to_string(), v.to_string());
    }
    Ok(out)
}

/// Parses `Key: Value` lines into a map; errors carry line number only.
pub fn parse_header_lines(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for (idx, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let Some((k, v)) = raw.split_once(':') else {
            return Err(format!("Headers line {}: expected Key: Value", idx + 1));
        };
        let key = k.trim();
        if key.is_empty() || key.chars().any(char::is_whitespace) {
            return Err(format!(
                "Headers line {}: header name must be non-empty without spaces",
                idx + 1
            ));
        }
        out.insert(key.to_string(), v.trim().to_string());
    }
    Ok(out)
}

fn validate_env_lines(text: &str) -> Result<(), String> {
    parse_env_lines(text).map(|_| ())
}

fn validate_header_lines(text: &str) -> Result<(), String> {
    parse_header_lines(text).map(|_| ())
}

/// Text field key on `McpFormDraft` (typed UI message routing, no stringly keys).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpFormField {
    Name,
    Command,
    Args,
    Env,
    Url,
    Headers,
    ClientId,
    ClientSecret,
    Scope,
    CallbackPort,
    TimeoutMs,
    ImportJson,
}

/// Target selector for a healthcheck request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpTestTarget {
    All,
    Id(String),
    Name(String),
}

/// Result of an MCP healthcheck bridge call: refreshed rows plus exact local notice text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpTestReport {
    pub rows: Vec<McpServerRowData>,
    pub notice: String,
}

/// Messages driving the pure MCP page reducer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpPageMsg {
    Loading,
    Loaded(Vec<McpServerRowData>),
    LoadFailed(String),
    AddNew,
    EditStarted(Box<McpServerRowData>),
    SecretEdited(String),
    HeaderEdited(String),
    FormFieldEdited(McpFormField, String),
    TransportChanged(McpTransport),
    ProtocolChanged(String),
    AuthModeChanged(McpAuthMode),
    EnabledDraftToggled,
    FormCancelled,
    SaveStarted,
    SaveFailed(String),
    Saved(Vec<McpServerRowData>),
    ImportStarted,
    ImportFailed(String),
    ImportSucceeded(Vec<McpServerRowData>),
    DeleteRequested(String),
    DeleteCancelled,
    Deleted(String),
    EnabledToggled(Vec<McpServerRowData>),
    ActionError(String),
    ClearBusy,
    Market(McpMarketMsg),
}

/// Pure MCP page state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct McpPageState {
    pub servers: Vec<McpServerRowData>,
    pub loading: bool,
    pub busy: bool,
    pub loaded_once: bool,
    pub error: Option<String>,
    pub form_error: Option<String>,
    pub import_error: Option<String>,
    pub notice: Option<String>,
    pub pending_delete: Option<String>,
    pub form_open: bool,
    pub form: McpFormDraft,
    pub import_text: String,
    pub market: McpMarketState,
}

impl McpPageState {
    pub fn update(&mut self, msg: McpPageMsg) {
        match msg {
            McpPageMsg::Loading => {
                self.loading = true;
                self.error = None;
            }
            McpPageMsg::Loaded(rows) => {
                self.servers = rows;
                self.loading = false;
                self.loaded_once = true;
                self.error = None;
                self.busy = false;
            }
            McpPageMsg::LoadFailed(err) => {
                self.loading = false;
                self.loaded_once = true;
                self.error = Some(err);
            }
            McpPageMsg::AddNew => {
                self.form = McpFormDraft::default();
                self.form_open = true;
                self.form_error = None;
                self.pending_delete = None;
            }
            McpPageMsg::EditStarted(row) => {
                self.form = McpFormDraft::from_row(&row);
                self.form_open = true;
                self.form_error = None;
                self.pending_delete = None;
            }
            McpPageMsg::SecretEdited(text) => {
                self.form.env_text = text;
                self.form.secret_unchanged = false;
            }
            McpPageMsg::HeaderEdited(text) => {
                self.form.headers_text = text;
                self.form.secret_unchanged = false;
            }
            McpPageMsg::FormFieldEdited(field, text) => match field {
                McpFormField::Name => self.form.name = text,
                McpFormField::Command => self.form.command = text,
                McpFormField::Args => self.form.args_text = text,
                McpFormField::Env => {
                    self.form.env_text = text;
                    self.form.secret_unchanged = false;
                }
                McpFormField::Url => self.form.url = text,
                McpFormField::Headers => {
                    self.form.headers_text = text;
                    self.form.secret_unchanged = false;
                }
                McpFormField::ClientId => self.form.client_id = text,
                McpFormField::ClientSecret => {
                    self.form.client_secret = text;
                    self.form.secret_unchanged = false;
                }
                McpFormField::Scope => self.form.scope = text,
                McpFormField::CallbackPort => self.form.callback_port = text,
                McpFormField::TimeoutMs => self.form.timeout_ms = text,
                McpFormField::ImportJson => self.import_text = text,
            },
            McpPageMsg::TransportChanged(t) => self.form.transport = t,
            McpPageMsg::ProtocolChanged(p) => self.form.protocol = p,
            McpPageMsg::AuthModeChanged(a) => self.form.auth_mode = a,
            McpPageMsg::EnabledDraftToggled => self.form.enabled = !self.form.enabled,
            McpPageMsg::FormCancelled => {
                self.form_open = false;
                self.form_error = None;
                self.form = McpFormDraft::default();
            }
            McpPageMsg::SaveStarted => {
                self.busy = true;
                self.form_error = None;
                self.error = None;
            }
            McpPageMsg::SaveFailed(err) => {
                self.busy = false;
                self.form_error = Some(err);
            }
            McpPageMsg::Saved(rows) => {
                self.servers = rows;
                self.busy = false;
                self.form_error = None;
                self.error = None;
                self.form_open = false;
                self.form = McpFormDraft::default();
            }
            McpPageMsg::ImportStarted => {
                self.busy = true;
                self.import_error = None;
            }
            McpPageMsg::ImportFailed(err) => {
                self.busy = false;
                self.import_error = Some(err);
            }
            McpPageMsg::ImportSucceeded(rows) => {
                self.servers = rows;
                self.busy = false;
                self.import_error = None;
                self.import_text.clear();
            }
            McpPageMsg::DeleteRequested(id) => {
                self.pending_delete = Some(id);
            }
            McpPageMsg::DeleteCancelled => {
                self.pending_delete = None;
            }
            McpPageMsg::Deleted(id) => {
                self.servers.retain(|r| r.id != id);
                if self.pending_delete.as_deref() == Some(id.as_str()) {
                    self.pending_delete = None;
                }
            }
            McpPageMsg::EnabledToggled(rows) => {
                self.servers = rows;
                self.busy = false;
                self.error = None;
            }
            McpPageMsg::ActionError(err) => {
                self.busy = false;
                self.error = Some(err);
            }
            McpPageMsg::ClearBusy => self.busy = false,
            McpPageMsg::Market(m) => crate::mcp_market::apply_market_to_page(m, self),
        }
    }

    /// Returns the server id approved for deletion only when confirmation is pending.
    pub fn confirm_delete_target(&self) -> Option<String> {
        self.pending_delete.clone()
    }
}

/// Builds the `/mcp status` summary line from rows' status labels.
pub fn summarize_mcp_rows(rows: &[McpServerRowData]) -> String {
    let mut connected = 0usize;
    let mut needs_auth = 0usize;
    let mut failed = 0usize;
    let mut disabled = 0usize;
    for r in rows {
        match r.status_label.as_str() {
            "Connected" => connected += 1,
            "Needs auth" => needs_auth += 1,
            "Failed" => failed += 1,
            _ => disabled += 1,
        }
    }
    format!(
        "MCP status: Connected: {connected} Needs auth: {needs_auth} Failed: {failed} Disabled: {disabled}"
    )
}

/// ASCII monochrome status marker for a status label (never color-only, never emoji).
pub fn status_marker(label: &str) -> &'static str {
    match label {
        "Connected" => "[*]",
        "Needs auth" => "[!]",
        "Failed" => "[x]",
        _ => "[-]",
    }
}
