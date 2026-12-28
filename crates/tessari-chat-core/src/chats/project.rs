//! Project aggregate: a named group of chats.

use std::time::SystemTime;

use tessari_chat_types::ProjectId;

use super::ChatMode;

/// A named group that chats can be organized into.
#[derive(Debug, Clone)]
pub struct ChatProject {
    id: ProjectId,
    name: String,
    created_at: SystemTime,
    updated_at: SystemTime,
    default_working_dir: Option<String>,
    default_chat_mode: ChatMode,
}

impl ChatProject {
    /// Opens a new project.
    pub fn new(id: ProjectId, name: impl Into<String>, now: SystemTime) -> Self {
        Self {
            id,
            name: name.into(),
            created_at: now,
            updated_at: now,
            default_working_dir: None,
            default_chat_mode: ChatMode::default(),
        }
    }

    /// Rebuilds an aggregate from stored parts (storage layer conversion).
    pub fn from_parts(
        id: ProjectId,
        name: String,
        created_at: SystemTime,
        updated_at: SystemTime,
    ) -> Self {
        Self {
            id,
            name,
            created_at,
            updated_at,
            default_working_dir: None,
            default_chat_mode: ChatMode::default(),
        }
    }

    /// Default working directory assigned to NEW chats in this project (`None` when unset).
    pub fn default_working_dir(&self) -> Option<&str> {
        self.default_working_dir.as_deref()
    }

    /// Sets the default folder inherited by new chats (builder style).
    pub fn with_default_working_dir(mut self, dir: Option<String>) -> Self {
        self.default_working_dir = dir;
        self
    }

    /// Default `Chat`/`Coding` mode assigned to NEW chats in this project.
    pub fn default_chat_mode(&self) -> ChatMode {
        self.default_chat_mode
    }

    /// Sets the default chat mode inherited by new chats (builder style).
    pub fn with_default_chat_mode(mut self, mode: ChatMode) -> Self {
        self.default_chat_mode = mode;
        self
    }

    /// Project id.
    pub fn id(&self) -> ProjectId {
        self.id
    }

    /// Display name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Sets the display name (validation: non-empty after trim).
    pub fn set_name(&mut self, name: impl Into<String>) -> crate::Result<()> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(crate::Error::Validation("project name is empty"));
        }
        self.name = name;
        Ok(())
    }

    /// Creation timestamp.
    pub fn created_at(&self) -> SystemTime {
        self.created_at
    }

    /// Last update timestamp (rename or membership change).
    pub fn updated_at(&self) -> SystemTime {
        self.updated_at
    }

    /// Touches `updated_at` after a membership change.
    pub fn touch(&mut self, now: SystemTime) {
        self.updated_at = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_and_renames() {
        let mut project = ChatProject::new(ProjectId::new(), "Work", SystemTime::now());
        assert_eq!(project.name(), "Work");
        project.set_name("Research").unwrap();
        assert_eq!(project.name(), "Research");
        assert!(project.set_name("  ").is_err());
    }
}
