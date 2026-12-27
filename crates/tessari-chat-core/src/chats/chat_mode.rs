//! Per-chat `Chat` vs `Coding` mode: controls whether plugin hooks may run.

/// Conversation mode persisted per chat (`Chat` default, `Coding` runs hooks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatMode {
    /// Plain conversation: plugin hooks never fire or persist hook rows.
    #[default]
    Chat,
    /// Coding session: plugin hooks run (subject to global master switch).
    Coding,
}

impl ChatMode {
    /// Stable token stored in `ChatEntity.chat_mode`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Coding => "coding",
        }
    }

    /// Parses stored token; missing or unknown tokens fall back to `Chat` (hooks off).
    pub fn from_token(token: &str) -> Self {
        if token == Self::Coding.as_str() {
            Self::Coding
        } else {
            Self::Chat
        }
    }

    /// True when plugin hooks are allowed to run for this chat.
    pub const fn hooks_enabled(self) -> bool {
        matches!(self, Self::Coding)
    }

    /// True for the default `Chat` mode (used for `skip_serializing_if`).
    pub const fn is_chat(self) -> bool {
        matches!(self, Self::Chat)
    }
}

#[cfg(test)]
mod tests {
    use super::ChatMode;

    #[test]
    fn chat_mode_default_tokens_and_hook_permission() {
        let default = ChatMode::default();
        assert_eq!(default, ChatMode::Chat);
        assert_eq!(default.as_str(), "chat");
        assert!(!default.hooks_enabled(), "Chat mode must disable hooks");
        assert!(default.is_chat());

        let coding = ChatMode::Coding;
        assert_eq!(coding.as_str(), "coding");
        assert!(coding.hooks_enabled(), "Coding mode must allow hooks");
        assert!(!coding.is_chat());
    }

    #[test]
    fn chat_mode_from_token_maps_coding_and_falls_back_to_chat() {
        assert_eq!(ChatMode::from_token("coding"), ChatMode::Coding);
        assert_eq!(ChatMode::from_token("chat"), ChatMode::Chat);
        assert_eq!(ChatMode::from_token(""), ChatMode::Chat);
        assert_eq!(ChatMode::from_token("unexpected"), ChatMode::Chat);
    }
}
