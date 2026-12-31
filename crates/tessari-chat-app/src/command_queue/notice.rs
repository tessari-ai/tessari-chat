//! Non-user context notices for background job and queued command completion.

use tessari_chat_core::chats::Role;

fn escape_xml_attr(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Structured background job completion payload (rendered like OpenCode `<background-result>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundNotice {
    pub job_id: String,
    pub state: String,
    pub summary: String,
}

impl BackgroundNotice {
    pub fn render_xml(&self) -> String {
        format!(
            "<background-result id=\"{}\" state=\"{}\">\n{}\n</background-result>",
            escape_xml_attr(&self.job_id),
            escape_xml_attr(&self.state),
            self.summary
        )
    }
}

/// Non-user notification events delivered to agent context, never as user speech.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueNotice {
    BackgroundCompleted(BackgroundNotice),
    CommandCompleted { command_id: u64, result: String },
}

impl QueueNotice {
    /// Context row role used when persisting this notice for the model (never `Role::User`).
    pub fn context_role(&self) -> Role {
        Role::System
    }

    pub fn context_text(&self) -> String {
        match self {
            Self::BackgroundCompleted(n) => n.render_xml(),
            Self::CommandCompleted { command_id, result } => {
                format!("<command-result id=\"{command_id}\">\n{result}\n</command-result>")
            }
        }
    }
}
