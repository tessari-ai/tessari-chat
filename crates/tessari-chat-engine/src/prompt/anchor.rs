//! Series reference-anchor modes, head-and-shoulders crop math and frame-0 chaining rule.

use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

/// Series anchor selection modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorMode {
    None,
    FullFrame,
    PortraitHeadShoulders,
}

impl AnchorMode {
    /// Map UI/guide anchor labels (Russian from reference or English aliases) to enum.
    pub fn from_label(text: &str) -> Option<Self> {
        let cleaned = text.trim().trim_matches('"').trim();
        let t = cleaned.to_lowercase();
        if t.starts_with("без референса")
            || t.starts_with("без якоря")
            || t == "none"
            || t.starts_with("no reference")
        {
            Some(Self::None)
        } else if t.contains("портрет") || t.starts_with("portrait") {
            Some(Self::PortraitHeadShoulders)
        } else if t.starts_with("полный кадр")
            || t.starts_with("full frame")
            || t.starts_with("full-frame")
        {
            Some(Self::FullFrame)
        } else {
            None
        }
    }

    /// Canonical user-facing RU label used in reference UI.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Без референса (по описанию)",
            Self::FullFrame => "Полный кадр (как сейчас)",
            Self::PortraitHeadShoulders => "Портрет (лицо и плечи)",
        }
    }

    /// Whether any reference anchor image is used at all.
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Exact reference head-and-shoulders crop box `(left, top, right, bottom)` (`0.6w x 0.45h` top-center).
pub fn portrait_crop_box(width: u32, height: u32) -> (u32, u32, u32, u32) {
    // Python `int(w * 0.6)` truncates toward zero for positive values; mirror with `.trunc().to_u32()`.
    let crop_w = (f64::from(width) * 0.6)
        .trunc()
        .to_u32()
        .unwrap_or(width)
        .min(width);
    let crop_h = (f64::from(height) * 0.45)
        .trunc()
        .to_u32()
        .unwrap_or(height)
        .min(height);
    let left = width.saturating_sub(crop_w) / 2;
    (left, 0, left.saturating_add(crop_w), crop_h)
}

/// Whether frame `frame_index` of a series should chain the first generated frame as anchor.
pub fn should_chain_anchor(frame_index: usize, anchor_enabled: bool, is_collage: bool) -> bool {
    anchor_enabled && !is_collage && frame_index > 0
}
