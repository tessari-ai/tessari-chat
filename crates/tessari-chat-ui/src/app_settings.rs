//! App-level settings: context compaction, the default system prompt and
//! composer/load defaults. One row in the storage settings domain
//! (`app_settings` key); every field serde-defaults so old rows read fine.

use crate::app::{ComposerEffort, ComposerMode};
use crate::views::LoadPreset;

/// What the app does when a chat's context fills up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextFillAction {
    /// Grow the context window (up to the model's maximum) and say so.
    ExpandWindow,
    /// Compact history: keep the last N messages, summarize the rest (W-X5).
    CompactHistory,
    /// Only notify; the user decides.
    NotifyOnly,
}

impl ContextFillAction {
    /// Display label for the settings screen.
    pub fn label(self) -> &'static str {
        match self {
            Self::ExpandWindow => "Expand the context window",
            Self::CompactHistory => "Compact the history (keep recent)",
            Self::NotifyOnly => "Only notify me",
        }
    }

    /// All variants in display order.
    pub fn all() -> [Self; 3] {
        [Self::ExpandWindow, Self::CompactHistory, Self::NotifyOnly]
    }
}

/// When and how to react to a filling context window.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ContextSettings {
    /// Act when less than this percent of the context remains (1..=90).
    pub compact_threshold_pct: u8,
    /// What acting means.
    pub action: ContextFillAction,
    /// CompactHistory: how many recent messages always survive.
    pub keep_recent_messages: u16,
}

impl Default for ContextSettings {
    fn default() -> Self {
        Self {
            compact_threshold_pct: 20,
            action: ContextFillAction::ExpandWindow,
            keep_recent_messages: 20,
        }
    }
}

/// Default composer/load choices applied on launch and to new chats.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ComposerDefaults {
    /// Default reasoning effort.
    pub effort: ComposerEffort,
    /// Default access mode.
    pub mode: ComposerMode,
    /// Default load preset.
    pub preset: LoadPreset,
}

impl Default for ComposerDefaults {
    fn default() -> Self {
        Self {
            effort: ComposerEffort::High,
            mode: ComposerMode::Auto,
            preset: LoadPreset::Balanced,
        }
    }
}

/// Chat body text size preset for Appearance settings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatFontSize {
    /// Compact text size.
    Small,
    /// Default body size (14 px, matching the previous Large preset per C08).
    #[default]
    Normal,
    /// Larger text size.
    Large,
    /// Largest text size.
    ExtraLarge,
}

impl ChatFontSize {
    /// Body text size in logical pixels.
    pub fn px(self) -> f32 {
        match self {
            Self::Small => crate::tool_blocks::live::chat_body_font_size_px(),
            Self::Normal => 14.0,
            Self::Large => 16.0,
            Self::ExtraLarge => 18.0,
        }
    }

    /// Human label on segmented chip.
    pub fn label(self) -> &'static str {
        match self {
            Self::Small => "Small",
            Self::Normal => "Normal",
            Self::Large => "Large",
            Self::ExtraLarge => "Extra Large",
        }
    }

    /// ASCII slug for element ids and debug selectors.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Normal => "normal",
            Self::Large => "large",
            Self::ExtraLarge => "extra_large",
        }
    }

    /// All variants in display order.
    pub fn all() -> [Self; 4] {
        [Self::Small, Self::Normal, Self::Large, Self::ExtraLarge]
    }
}

/// Opt-in post-edit LSP diagnostics settings (local trusted folders only).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LspDiagnosticsSettings {
    /// Master opt-in switch (default `false` - never runs when false).
    pub enabled: bool,
    /// User-approved canonicalizable folder paths where LSP checks may run.
    pub trusted_roots: Vec<String>,
    /// Optional absolute `rust-analyzer` binary path (`""` = auto resolve).
    pub rust_analyzer_path: String,
    /// Optional absolute `typescript-language-server` binary path (`""` = auto resolve).
    pub ts_server_path: String,
    /// Optional absolute `pyright-langserver` binary path (`""` = auto resolve).
    pub pyright_path: String,
}

impl LspDiagnosticsSettings {
    /// Sets the binary override slot for an LSP server kind id (`rust`, `typescript`, `python`).
    /// Returns `true` when `server_id` is recognized.
    pub fn set_binary_override(&mut self, server_id: &str, path: String) -> bool {
        match server_id {
            "rust" => self.rust_analyzer_path = path,
            "typescript" => self.ts_server_path = path,
            "python" => self.pyright_path = path,
            _ => return false,
        }
        true
    }
}

/// The whole app-settings row.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AppSettings {
    /// Context compaction policy.
    pub context: ContextSettings,
    /// Default system prompt for chats (empty = none).
    pub system_prompt: String,
    /// Composer/load defaults.
    pub defaults: ComposerDefaults,
    /// Registry id of the preferred GGUF engine (`""` = auto: newest stock
    /// llama.cpp, manifest providers as fallback). Set from the Engines page.
    pub gguf_engine: String,
    /// Reasoning levels learned per model path (engine rejections), so a
    /// model switch doesn't flicker the effort menu back to "everything".
    pub effort_levels: std::collections::HashMap<String, Vec<String>>,
    /// Path of the last selected model in the launch page: restored (with
    /// its saved launch settings) after a restart so the context size and
    /// accelerators don't reset to defaults.
    pub last_model_path: String,
    /// Custom models download/library folder (`""` = default `<data root>/models`; never moves DB or skills).
    pub models_dir: String,
    /// Chat body text size (Appearance -> Chat).
    pub chat_font_size: ChatFontSize,
    /// Opt-in post-edit LSP diagnostics (`enabled=false` by default).
    pub lsp_diagnostics: LspDiagnosticsSettings,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_json_yields_defaults() {
        let parsed: AppSettings = serde_json::from_str("{}").expect("empty settings parse");
        assert_eq!(parsed, AppSettings::default());
        assert_eq!(parsed.context.compact_threshold_pct, 20);
        assert!(
            !parsed.lsp_diagnostics.enabled,
            "LSP diagnostics default OFF"
        );
        assert!(parsed.lsp_diagnostics.trusted_roots.is_empty());
    }

    #[test]
    fn partial_json_keeps_other_defaults() {
        let parsed: AppSettings = serde_json::from_str(r#"{"system_prompt":"Answer briefly."}"#)
            .expect("partial settings parse");
        assert_eq!(parsed.system_prompt, "Answer briefly.");
        assert_eq!(parsed.context.action, ContextFillAction::ExpandWindow);
        assert_eq!(parsed.defaults.effort, ComposerEffort::High);
    }

    #[test]
    fn models_dir_defaults_empty_and_survives_json_roundtrip() {
        let parsed: AppSettings = serde_json::from_str(r#"{"system_prompt":"hi"}"#)
            .unwrap_or_else(|e| panic!("parse default settings: {e}"));
        assert_eq!(
            parsed.models_dir, "",
            "missing models_dir defaults to empty (default folder)"
        );
        let custom = AppSettings {
            models_dir: "/Volumes/ssd/models".to_string(),
            ..Default::default()
        };
        let encoded = serde_json::to_string(&custom).unwrap_or_else(|e| panic!("encode: {e}"));
        let decoded: AppSettings =
            serde_json::from_str(&encoded).unwrap_or_else(|e| panic!("decode: {e}"));
        assert_eq!(decoded.models_dir, "/Volumes/ssd/models");
        assert_eq!(decoded, custom);
    }
}

#[cfg(test)]
mod chat_font_size_scale_tests {
    use super::ChatFontSize;

    #[test]
    fn chat_font_size_scale_exact_px_table_and_above_baselines() {
        let presets = [
            ChatFontSize::Small,
            ChatFontSize::Normal,
            ChatFontSize::Large,
            ChatFontSize::ExtraLarge,
        ];
        let baselines = [11.0_f32, 12.0, 14.0, 16.0];
        let got: Vec<f32> = presets.iter().map(|p| p.px()).collect();
        assert_eq!(got, vec![12.0, 14.0, 16.0, 18.0], "font scale preset table");
        for (i, p) in presets.iter().enumerate() {
            assert!(
                p.px() > baselines[i],
                "preset {p:?} must be larger than baseline {}",
                baselines[i]
            );
            if i > 0 {
                assert!(
                    p.px() > presets[i - 1].px(),
                    "presets must be strictly increasing"
                );
            }
        }
    }
}
