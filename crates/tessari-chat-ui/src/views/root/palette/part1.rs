//! Palette slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

impl RootView {
    /// Pushes initial search text into the popup search input, clears the
    /// composer's slash token and moves real GPUI focus into the popup.
    pub(crate) fn sync_palette_widgets(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(seed) = self.palette_seed.take() {
            self.composer
                .update(cx, |input, cx| input.set_value("", window, cx));
            self.palette_search.update(cx, |input, cx| {
                input.set_value(seed.clone(), window, cx);
                input.set_cursor_position(
                    gpui_component::input::Position {
                        line: 0,
                        character: crate::commands::cursor_column_at_end(&seed),
                    },
                    window,
                    cx,
                );
            });
            let handle = self.palette_search.focus_handle(cx);
            handle.focus(window, cx);
        }
    }

    /// Visible palette rows `(command, description, icon)` filtered by popup search.
    pub(crate) fn palette_rows(&self, cx: &App) -> Vec<(String, String, &'static str)> {
        if !self.palette_open {
            return Vec::new();
        }
        let mut candidates: Vec<(String, String, &'static str)> = crate::commands::BUILTIN_COMMANDS
            .iter()
            .map(|(command, description)| {
                (
                    (*command).to_string(),
                    (*description).to_string(),
                    "\u{29c9}",
                )
            })
            .collect();
        candidates.extend(
            crate::skill_toggle::enabled_only(&self.state.skills)
                .into_iter()
                .map(|skill| {
                    (
                        format!("/{}", skill.name),
                        skill.description.clone(),
                        "\u{2b21}",
                    )
                }),
        );
        candidates.extend(self.plugin_commands.iter().map(|cmd| {
            let hint = cmd
                .argument_hint
                .as_deref()
                .map(|h| format!(" ({h})"))
                .unwrap_or_default();
            (
                format!("/{}", cmd.name),
                format!("[plugin: {}] {}{hint}", cmd.plugin_name, cmd.description),
                "\u{29c9}",
            )
        }));
        let mut seen_cmd = std::collections::BTreeSet::new();
        candidates.retain(|(command, _, _)| seen_cmd.insert(command.clone()));
        let pairs: Vec<(String, String)> = candidates
            .iter()
            .map(|(command, description, _)| (command.clone(), description.clone()))
            .collect();
        let query = self.palette_search.read(cx).value().to_string();
        crate::commands::filter_palette_entries(&query, &pairs)
            .into_iter()
            .filter_map(|index| candidates.get(index).cloned())
            .collect()
    }

    pub(crate) fn close_palette_popup(&mut self) {
        self.palette_open = false;
        self.palette_index = 0;
    }

    pub(crate) fn move_palette_selection(
        &mut self,
        key: crate::commands::PaletteKey,
        cx: &mut Context<Self>,
    ) {
        let rows = self.palette_rows(cx);
        let commands: Vec<String> = rows.iter().map(|row| row.0.clone()).collect();
        self.palette_index = crate::commands::clamp_palette_index(self.palette_index, rows.len());
        if let crate::commands::PaletteAction::Move(next) =
            crate::commands::palette_key_action(&commands, self.palette_index, key)
        {
            self.palette_index = next;
            if !rows.is_empty() {
                self.palette_options_scroll
                    .scroll_to_item(self.palette_index);
            }
        }
        cx.notify();
    }

    pub(crate) fn handle_palette_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rows = self.palette_rows(cx);
        let commands: Vec<String> = rows.iter().map(|row| row.0.clone()).collect();
        let index = crate::commands::clamp_palette_index(self.palette_index, rows.len());
        let action =
            crate::commands::palette_key_action(&commands, index, crate::commands::PaletteKey::Tab);
        self.close_palette_popup();
        match action {
            crate::commands::PaletteAction::InsertText(text) => {
                self.insert_palette_command(text, window, cx);
            }
            _ => {
                let handle = self.composer.focus_handle(cx);
                handle.focus(window, cx);
                cx.notify();
            }
        }
    }

    pub(crate) fn handle_palette_enter(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rows = self.palette_rows(cx);
        let commands: Vec<String> = rows.iter().map(|row| row.0.clone()).collect();
        let index = crate::commands::clamp_palette_index(self.palette_index, rows.len());
        let action = crate::commands::palette_key_action(
            &commands,
            index,
            crate::commands::PaletteKey::Enter,
        );
        if let crate::commands::PaletteAction::RunCommand(command) = action {
            self.composer
                .update(cx, |input, cx| input.set_value(command.clone(), window, cx));
            self.dispatch(Message::DraftChanged(command), cx);
            self.close_palette_popup();
            self.send_draft(window, cx);
        } else {
            self.close_palette_popup();
        }
        self.palette_search
            .update(cx, |input, cx| input.set_value("", window, cx));
        let handle = self.composer.focus_handle(cx);
        handle.focus(window, cx);
        cx.notify();
    }

    pub(crate) fn handle_palette_escape(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.close_palette_popup();
        self.palette_search
            .update(cx, |input, cx| input.set_value("", window, cx));
        let handle = self.composer.focus_handle(cx);
        handle.focus(window, cx);
        cx.notify();
    }

    /// Inserts a palette command with trailing space, cursor at end and focus on composer.
    pub(crate) fn insert_palette_command(
        &mut self,
        text: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.close_palette_popup();
        let col = crate::commands::cursor_column_at_end(&text);
        self.composer.update(cx, |input, cx| {
            input.set_value(text.clone(), window, cx);
            input.set_cursor_position(
                gpui_component::input::Position {
                    line: 0,
                    character: col,
                },
                window,
                cx,
            );
        });
        self.palette_search
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.dispatch(Message::DraftChanged(text), cx);
        let handle = self.composer.focus_handle(cx);
        handle.focus(window, cx);
        cx.notify();
    }
}
