//! Unified button intent/size token contract shared across Glass and Classic themes.

use gpui::{transparent_black, Hsla};

use crate::theme::Theme;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonVariant {
    Primary,
    Secondary,
    Ghost,
    Destructive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonSize {
    Sm,
    Md,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButtonStyle {
    pub bg: Hsla,
    pub text: Hsla,
    pub rim: Hsla,
    pub radius: f32,
    pub height: f32,
    pub pad_x: f32,
    pub bold: bool,
}

/// Single source of truth for button fills, text, rim, radius and height per intent/size.
pub fn ui_button_style(
    variant: ButtonVariant,
    size: ButtonSize,
    selected: bool,
    theme: &Theme,
) -> ButtonStyle {
    let t = theme.colors;
    let height = match size {
        ButtonSize::Sm => 30.0,
        ButtonSize::Md => 36.0,
    };
    let pad_x = match size {
        ButtonSize::Sm => 12.0,
        ButtonSize::Md => 14.0,
    };
    let radius = theme.radius_interactive;
    let secondary_bg = if theme.is_glass() {
        t.glass_hover_pill
    } else {
        t.surface_hover
    };

    match variant {
        ButtonVariant::Primary => ButtonStyle {
            bg: t.accent,
            text: t.text_on_accent,
            rim: t.accent,
            radius,
            height,
            pad_x,
            bold: true,
        },
        ButtonVariant::Secondary => {
            if selected {
                return ButtonStyle {
                    bg: t.accent,
                    text: t.text_on_accent,
                    rim: t.accent,
                    radius,
                    height,
                    pad_x,
                    bold: true,
                };
            }
            ButtonStyle {
                bg: secondary_bg,
                text: t.text_primary,
                rim: if theme.is_glass() {
                    t.hairline_rim
                } else {
                    t.border
                },
                radius,
                height,
                pad_x,
                bold: false,
            }
        }
        ButtonVariant::Ghost => ButtonStyle {
            bg: if selected {
                if theme.is_glass() {
                    t.glass_active_pill
                } else {
                    t.surface_hover
                }
            } else {
                transparent_black()
            },
            text: t.text_primary,
            rim: transparent_black(),
            radius,
            height,
            pad_x,
            bold: selected,
        },
        ButtonVariant::Destructive => ButtonStyle {
            bg: t.error,
            text: t.text_on_accent,
            rim: t.error,
            radius,
            height,
            pad_x,
            bold: true,
        },
    }
}
