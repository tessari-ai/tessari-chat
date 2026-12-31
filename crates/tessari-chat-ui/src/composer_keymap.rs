//! Chat composer keybindings (C16 / CB-16: `Ctrl+Enter` submit alongside `Cmd+Enter`).

use gpui::{actions, App, KeyBinding, Keystroke};

actions!(composer_keymap, [ImmediateSend]);
use gpui_component::input::Enter;

/// Context string used by `gpui-component` / `gpui-base` text inputs.
pub const INPUT_CONTEXT: &str = "Input";

/// Registers composer submit shortcuts in `"Input"` context:
/// `ctrl-enter` (physical Ctrl+Enter on macOS and Linux) maps to secondary Enter submit,
/// identical to `cmd-enter` on macOS (`composer_bar` handles `Enter { secondary: true }` via `send_draft`).
/// Plain Enter (`shift: false, secondary: false`) and Shift+Enter newline rules are untouched.
pub fn init(cx: &mut App) {
    cx.bind_keys([KeyBinding::new(
        "ctrl-enter",
        Enter {
            secondary: true,
            shift: false,
        },
        Some(INPUT_CONTEXT),
    )]);
    cx.bind_keys([
        KeyBinding::new("shift-ctrl-enter", ImmediateSend, Some(INPUT_CONTEXT)),
        KeyBinding::new("shift-cmd-enter", ImmediateSend, Some(INPUT_CONTEXT)),
    ]);
}

/// Pure keymap query helper for tests: returns `(secondary, shift)` of highest-precedence
/// `Enter` action binding for keystroke string.
pub fn find_enter_binding_flags(app: &App, keystroke_str: &'static str) -> Option<(bool, bool)> {
    let ks: Keystroke = Keystroke::parse(keystroke_str).ok()?;
    app.all_bindings_for_input(&[ks]).into_iter().find_map(|b| {
        b.action()
            .as_any()
            .downcast_ref::<Enter>()
            .map(|e| (e.secondary, e.shift))
    })
}

/// Visible/tooltip hotkey hint listing normal and immediate send shortcuts.
pub const SEND_HOTKEY_HINT_TEXT: &str =
    "Enter: newline · Ctrl+Enter / Cmd+Enter: send · Shift+Ctrl+Enter / Shift+Cmd+Enter: send now (skip queue)";

pub fn send_hotkey_hint_text() -> &'static str {
    SEND_HOTKEY_HINT_TEXT
}

/// Pure routing decision for hotkey modifier combinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendRoute {
    DefaultSendOrNewline,
    ImmediateBypassQueue,
}

pub fn route_immediate_hotkey(shift: bool, ctrl_or_cmd: bool) -> SendRoute {
    if shift && ctrl_or_cmd {
        SendRoute::ImmediateBypassQueue
    } else {
        SendRoute::DefaultSendOrNewline
    }
}

/// Whether `keystroke_str` resolves to `ImmediateSend` in current keymap.
pub fn find_immediate_send_binding(app: &App, keystroke_str: &'static str) -> bool {
    let Ok(ks) = Keystroke::parse(keystroke_str) else {
        return false;
    };
    app.all_bindings_for_input(&[ks]).into_iter().any(|b| {
        b.action()
            .as_any()
            .downcast_ref::<ImmediateSend>()
            .is_some()
    })
}

/// Visible hotkey hint label element placed near composer.
pub fn send_hotkey_hint_element(theme: &crate::theme::Theme) -> gpui::Stateful<gpui::Div> {
    use gpui::{InteractiveElement, ParentElement, Styled};
    gpui::div()
        .id("composer-send-hint")
        .debug_selector(|| "composer-send-hint".to_string())
        .text_xs()
        .text_color(theme.colors.text_secondary)
        .child(send_hotkey_hint_text())
}
