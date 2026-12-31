//! Font family presets (`Copy` enums) so `Theme` stays `Copy` while carrying typed choices.

/// Built-in UI font family presets mapping to `&'static str` family names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FontFamilyPreset {
    /// macOS system UI font (`.SystemUIFont`).
    #[default]
    SystemDefault,
    /// SF Pro Text.
    SfProText,
    /// SF Pro Display.
    SfProDisplay,
    /// Helvetica Neue.
    HelveticaNeue,
    /// Inter.
    Inter,
    /// Avenir Next.
    AvenirNext,
    /// Menlo monospace.
    Menlo,
    /// Custom family entered by user (`RootView` substitutes `ui_font_family` string).
    Custom,
}

impl FontFamilyPreset {
    /// Preset options shown in Appearance settings (excluding `Custom` marker).
    pub fn presets() -> [Self; 7] {
        [
            Self::SystemDefault,
            Self::SfProText,
            Self::SfProDisplay,
            Self::HelveticaNeue,
            Self::Inter,
            Self::AvenirNext,
            Self::Menlo,
        ]
    }

    /// Display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::SystemDefault => "System (SF)",
            Self::SfProText => "SF Pro Text",
            Self::SfProDisplay => "SF Pro Display",
            Self::HelveticaNeue => "Helvetica Neue",
            Self::Inter => "Inter",
            Self::AvenirNext => "Avenir Next",
            Self::Menlo => "Menlo (Mono)",
            Self::Custom => "Custom",
        }
    }

    /// Slug for selectors.
    pub fn slug(self) -> &'static str {
        match self {
            Self::SystemDefault => "system_default",
            Self::SfProText => "sf_pro_text",
            Self::SfProDisplay => "sf_pro_display",
            Self::HelveticaNeue => "helvetica_neue",
            Self::Inter => "inter",
            Self::AvenirNext => "avenir_next",
            Self::Menlo => "menlo",
            Self::Custom => "custom",
        }
    }

    /// Family name string (`""` for `Custom` — caller substitutes user string).
    pub fn family_name(self) -> &'static str {
        match self {
            Self::SystemDefault => ".SystemUIFont",
            Self::SfProText => "SF Pro Text",
            Self::SfProDisplay => "SF Pro Display",
            Self::HelveticaNeue => "Helvetica Neue",
            Self::Inter => "Inter",
            Self::AvenirNext => "Avenir Next",
            Self::Menlo => "Menlo",
            Self::Custom => "",
        }
    }
}

/// Code font presets (`Copy` strings so `Theme` stays `Copy`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeFontPreset {
    /// Menlo (default macOS monospace).
    #[default]
    Menlo,
    /// Monaco.
    Monaco,
    /// SF Mono.
    SfMono,
}

impl CodeFontPreset {
    /// All code font presets.
    pub fn all() -> [Self; 3] {
        [Self::Menlo, Self::Monaco, Self::SfMono]
    }

    /// Label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Menlo => "Menlo",
            Self::Monaco => "Monaco",
            Self::SfMono => "SF Mono",
        }
    }

    /// Slug for selectors.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Menlo => "menlo",
            Self::Monaco => "monaco",
            Self::SfMono => "sf_mono",
        }
    }

    /// Family name string.
    pub fn family_name(self) -> &'static str {
        match self {
            Self::Menlo => "Menlo",
            Self::Monaco => "Monaco",
            Self::SfMono => "SF Mono",
        }
    }
}
