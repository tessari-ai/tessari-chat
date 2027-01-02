//! Pure state types and transitions for workspace side panel (SG-03).

use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkspaceTab {
    #[default]
    Files,
    Browser,
    Terminal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleSource {
    App,
    ModelServer,
    AgentTools,
    MediaEngine,
}

impl ConsoleSource {
    pub fn all() -> [Self; 4] {
        [
            Self::App,
            Self::ModelServer,
            Self::AgentTools,
            Self::MediaEngine,
        ]
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::App => "app",
            Self::ModelServer => "model_server",
            Self::AgentTools => "agent_tools",
            Self::MediaEngine => "media_engine",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::App => "App console",
            Self::ModelServer => "Model server",
            Self::AgentTools => "Agent tools",
            Self::MediaEngine => "Media engine",
        }
    }
}

pub fn default_console_sources() -> Vec<String> {
    vec!["app".to_string(), "model_server".to_string()]
}

/// Resolves persisted option: None uses default sources, Some(list) uses explicit list (including empty).
pub fn resolved_console_sources(opt: &Option<Vec<String>>) -> Vec<String> {
    match opt {
        Some(v) => v.clone(),
        None => default_console_sources(),
    }
}

pub fn toggle_source_in_list(list: &[String], id: &str) -> Vec<String> {
    let mut out = Vec::new();
    for src in ConsoleSource::all() {
        let sid = src.id();
        let present = list.iter().any(|s| s == sid);
        let wanted = if sid == id { !present } else { present };
        if wanted {
            out.push(sid.to_string());
        }
    }
    for item in list {
        let known = ConsoleSource::all().iter().any(|s| s.id() == item);
        if !known && item != id && !out.contains(item) {
            out.push(item.clone());
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct PlayerState {
    pub path: Option<PathBuf>,
    pub playing: bool,
    pub position_ms: u64,
    pub duration_ms: u64,
}

impl Default for PlayerState {
    fn default() -> Self {
        Self {
            path: None,
            playing: false,
            position_ms: 0,
            duration_ms: 10_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceConsole {
    pub id: String,
    pub source_id: String,
    pub title: String,
    pub lines: Vec<String>,
}

fn console_for_source(src: ConsoleSource) -> WorkspaceConsole {
    WorkspaceConsole {
        id: src.id().to_string(),
        source_id: src.id().to_string(),
        title: src.label().to_string(),
        lines: vec![format!("{} ready", src.label())],
    }
}

#[derive(Debug, Clone)]
pub struct WorkspacePanelState {
    pub tab: WorkspaceTab,
    pub selected_path: Option<PathBuf>,
    pub image_zoom: f32,
    pub player: PlayerState,
    pub consoles: Vec<WorkspaceConsole>,
    pub active_console_id: Option<String>,
    pub root_override: Option<PathBuf>,
    pub explorer_rel_dir: String,
    pub export_dir: Option<PathBuf>,
    pub last_export: Option<PathBuf>,
    pub notice: Option<String>,
}

impl Default for WorkspacePanelState {
    fn default() -> Self {
        Self {
            tab: WorkspaceTab::Files,
            selected_path: None,
            image_zoom: 1.0,
            player: PlayerState::default(),
            consoles: vec![
                console_for_source(ConsoleSource::App),
                console_for_source(ConsoleSource::ModelServer),
            ],
            active_console_id: Some("app".to_string()),
            root_override: None,
            explorer_rel_dir: String::new(),
            export_dir: None,
            last_export: None,
            notice: None,
        }
    }
}

impl WorkspacePanelState {
    #[cfg(test)]
    pub fn open_console_ids(&self) -> Vec<String> {
        self.consoles.iter().map(|c| c.id.clone()).collect()
    }

    pub fn zoom_in(&mut self) {
        self.image_zoom = (self.image_zoom * 1.25).clamp(0.25, 5.0);
    }

    pub fn zoom_out(&mut self) {
        self.image_zoom = (self.image_zoom / 1.25).clamp(0.25, 5.0);
    }

    #[cfg(test)]
    pub fn close_console(&mut self, id: &str) {
        self.consoles.retain(|c| c.id != id);
        self.fix_active_console();
    }

    #[cfg(test)]
    pub fn select_console(&mut self, id: &str) {
        if self.consoles.iter().any(|c| c.id == id) {
            self.active_console_id = Some(id.to_string());
        }
    }

    pub fn apply_source_selection(&mut self, enabled: &[String]) {
        self.consoles
            .retain(|c| enabled.iter().any(|s| s == &c.source_id));
        for src in ConsoleSource::all() {
            let sid = src.id();
            if enabled.iter().any(|s| s == sid) && !self.consoles.iter().any(|c| c.source_id == sid)
            {
                self.consoles.push(console_for_source(src));
            }
        }
        self.fix_active_console();
    }

    fn fix_active_console(&mut self) {
        let active_present = self
            .active_console_id
            .as_ref()
            .map(|cur| self.consoles.iter().any(|c| &c.id == cur))
            .unwrap_or(false);
        if !active_present {
            self.active_console_id = self.consoles.first().map(|c| c.id.clone());
        }
    }
}
