//! Chat composer keybindings (C16 / CB-16: `Ctrl+Enter` submit alongside `Cmd+Enter`).

use gpui::{App, KeyBinding, Keystroke};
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
