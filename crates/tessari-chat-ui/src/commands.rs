//! Composer slash-commands: the scaffolding for typed commands in the chat
//! input. Parsing happens before a draft is sent; anything not starting
//! with `/` is a normal message. Besides the built-in commands, EVERY
//! registered skill is a command: `/{skill_name} {args}` loads the skill's
//! instructions and sends `{args}` as the request (the pi/Claude-Code
//! practice the palette UI advertises).

/// A parsed composer command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComposerCommand {
    /// `/mcp` management actions.
    Mcp(McpSlashAction),
    /// `/compact` — compact the current chat's history now (the W-X5
    /// CompactHistory policy applied on demand, ignoring the threshold).
    Compact,
    /// `/{skill} {args}` — load the skill's SKILL.md into the context and
    /// send `args` as the user request (empty args = load only).
    Skill {
        /// Canonical skill name from the registry.
        name: String,
        /// Text after the command word.
        args: String,
    },
    /// `/<plugin>:<cmd> {args}` - expand plugin command template and send as user prompt.
    PluginCommand { name: String, args: String },
}

/// Parsed `/mcp` subcommand action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpSlashAction {
    /// Open Settings -> MCP and list servers (`/mcp` or `/mcp list`).
    List,
    /// Show local MCP status summary notice (`/mcp status`).
    Status,
    /// Healthcheck all enabled servers (`/mcp test`).
    TestAll,
    /// Healthcheck one named server even if disabled (`/mcp test <name>`).
    TestOne(String),
}

/// Built-in command rows for the palette (skills are added by the caller).
pub const BUILTIN_COMMANDS: &[(&str, &str)] = &[
    ("/compact", "Compact the chat history now"),
    (
        "/mcp",
        "Manage MCP servers: /mcp [list|status|test [<server-name>]]",
    ),
    (
        "/task-list-add",
        "Add a local task: /task-list-add <text> [position] (1-based)",
    ),
    (
        "/tasklist-add",
        "Alias of /task-list-add (local, never sent to model)",
    ),
    (
        "/tasklist-show",
        "Open current chat Tasks list popover (local)",
    ),
    (
        "/tasklist-update",
        "Update local tasks: /tasklist-update <pos> [done|open|toggle|new text]",
    ),
];

/// Parses a trimmed draft against the registered `skill_names`. Returns
/// `Ok(None)` for normal message text, `Ok(Some(command))` for a known
/// command or skill, `Err` for an unknown `/…` word (naming the options).
pub fn parse(draft: &str, skill_names: &[String]) -> Result<Option<ComposerCommand>, String> {
    crate::commands_plugin::parse_with_plugin_commands(draft, skill_names, &[])
}

/// Key handled by the open command palette before the textarea sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteKey {
    Up,
    Down,
    Tab,
    Enter,
    Escape,
}

/// Pure effect of a palette key on selection, draft and command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaletteAction {
    None,
    Move(usize),
    InsertText(String),
    RunCommand(String),
    Dismiss,
}

/// Whether the palette should be visible for the current draft.
pub fn palette_open_for_draft(draft: &str, dismissed: bool) -> bool {
    let trimmed = draft.trim_start();
    !dismissed && trimmed.starts_with('/') && !trimmed.chars().any(char::is_whitespace)
}

/// Pure keyboard reducer for the open palette (`commands` = visible row commands).
pub fn palette_key_action(commands: &[String], index: usize, key: PaletteKey) -> PaletteAction {
    if commands.is_empty() {
        return PaletteAction::None;
    }
    let len = commands.len();
    let current = index.min(len - 1);
    match key {
        PaletteKey::Up => PaletteAction::Move(if current == 0 { len - 1 } else { current - 1 }),
        PaletteKey::Down => PaletteAction::Move(if current + 1 >= len { 0 } else { current + 1 }),
        PaletteKey::Escape => PaletteAction::Dismiss,
        PaletteKey::Tab => PaletteAction::InsertText(format!("{} ", commands[current])),
        PaletteKey::Enter => PaletteAction::RunCommand(commands[current].clone()),
    }
}

/// Query seeded into the popup search input when the palette opens from `draft`.
pub fn palette_query_from_draft(draft: &str) -> String {
    draft.trim_start().trim_start_matches('/').to_string()
}

/// Indices of `(command, description)` rows matching `query`: name-prefix
/// matches first, then name-substring, then description-substring (stable order
/// inside each rank). A leading `/` in `query` and surrounding spaces are ignored.
pub fn filter_palette_entries(query: &str, entries: &[(String, String)]) -> Vec<usize> {
    let needle = query.trim().trim_start_matches('/').to_lowercase();
    if needle.is_empty() {
        return (0..entries.len()).collect();
    }
    let mut ranked: Vec<(u8, usize)> = Vec::new();
    for (index, (command, description)) in entries.iter().enumerate() {
        let name = command.trim_start_matches('/').to_lowercase();
        let rank = if name.starts_with(&needle) {
            0
        } else if name.contains(&needle) {
            1
        } else if description.to_lowercase().contains(&needle) {
            2
        } else {
            continue;
        };
        ranked.push((rank, index));
    }
    ranked.sort_by_key(|(rank, _)| *rank);
    ranked.into_iter().map(|(_, index)| index).collect()
}

/// Highlight index clamped into `0..row_count` (`0` when `row_count == 0`).
pub fn clamp_palette_index(index: usize, row_count: usize) -> usize {
    if row_count == 0 {
        0
    } else {
        index.min(row_count - 1)
    }
}

/// 0-based character column at the end of single-line `text` (for `set_cursor_position`).
pub fn cursor_column_at_end(text: &str) -> u32 {
    u32::try_from(text.chars().count()).unwrap_or(u32::MAX)
}

/// Decision for composer Enter on `/...` input vs plain text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlashEnterRoute {
    HandleLocalOnly,
    EnqueueCommand,
    RunCommand,
    PlainMessage,
}

/// Registry of local-only system commands that handle input without chat send or queue.
/// Currently empty — no local-only system commands exist today.
pub fn is_local_only_system_command(_name: &str) -> bool {
    false
}

/// Classifies composer Enter routing for slash commands vs plain messages.
pub fn classify_slash_enter_route<F: Fn(&str) -> bool>(
    input: &str,
    busy: bool,
    is_local_only: &F,
) -> SlashEnterRoute {
    let trimmed = input.trim_start();
    if !trimmed.starts_with('/') {
        return SlashEnterRoute::PlainMessage;
    }
    let word = trimmed.split_whitespace().next().unwrap_or("");
    let bare = word.trim_start_matches('/');
    if is_local_only(word)
        || is_local_only(bare)
        || is_local_only(trimmed)
        || is_local_only_system_command(bare)
    {
        return SlashEnterRoute::HandleLocalOnly;
    }
    if busy {
        SlashEnterRoute::EnqueueCommand
    } else {
        SlashEnterRoute::RunCommand
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skills() -> Vec<String> {
        vec!["rust-dev".to_string(), "SQL Pro".to_string()]
    }

    #[test]
    fn plain_text_is_not_a_command() {
        assert_eq!(parse("hello world", &skills()), Ok(None));
        assert_eq!(parse("", &skills()), Ok(None));
    }

    #[test]
    fn compact_parses() {
        assert_eq!(
            parse("/compact", &skills()),
            Ok(Some(ComposerCommand::Compact))
        );
    }

    #[test]
    fn skill_command_parses_with_and_without_args() {
        assert_eq!(
            parse("/rust-dev", &skills()),
            Ok(Some(ComposerCommand::Skill {
                name: "rust-dev".to_string(),
                args: String::new()
            }))
        );
        assert_eq!(
            parse("/rust-dev check this crate", &skills()),
            Ok(Some(ComposerCommand::Skill {
                name: "rust-dev".to_string(),
                args: "check this crate".to_string()
            }))
        );
        // Case-insensitive lookup resolves to the canonical registry name.
        assert_eq!(
            parse("/SQL Pro extract", &skills()),
            Ok(Some(ComposerCommand::Skill {
                name: "SQL Pro".to_string(),
                args: "extract".to_string()
            }))
        );
    }

    #[test]
    fn palette_open_condition_matches_single_slash_word() {
        assert!(palette_open_for_draft("/", false));
        assert!(palette_open_for_draft("/ru", false));
        assert!(palette_open_for_draft("  /ru", false));
        assert!(
            !palette_open_for_draft("/", true),
            "Escape dismisses palette"
        );
        assert!(!palette_open_for_draft("hello /ru", false));
        assert!(
            !palette_open_for_draft("/rust args", false),
            "space after command closes palette for extra args"
        );
        assert!(!palette_open_for_draft("", false));
    }

    #[test]
    fn palette_arrows_move_selection_and_wrap_not_chat() {
        let cmds = vec![
            "/compact".to_string(),
            "/rust".to_string(),
            "/sql".to_string(),
        ];
        assert_eq!(
            palette_key_action(&cmds, 0, PaletteKey::Down),
            PaletteAction::Move(1)
        );
        assert_eq!(
            palette_key_action(&cmds, 1, PaletteKey::Down),
            PaletteAction::Move(2)
        );
        assert_eq!(
            palette_key_action(&cmds, 2, PaletteKey::Down),
            PaletteAction::Move(0),
            "down wraps last -> first"
        );
        assert_eq!(
            palette_key_action(&cmds, 0, PaletteKey::Up),
            PaletteAction::Move(2),
            "up wraps first -> last"
        );
        assert_eq!(
            palette_key_action(&cmds, 2, PaletteKey::Up),
            PaletteAction::Move(1)
        );
        assert_eq!(
            palette_key_action(&[], 0, PaletteKey::Down),
            PaletteAction::None
        );
        assert_eq!(
            palette_key_action(&[], 0, PaletteKey::Up),
            PaletteAction::None
        );
    }

    #[test]
    fn palette_tab_inserts_command_with_trailing_space_for_extra_args() {
        let cmds = vec!["/compact".to_string(), "/SQL Pro".to_string()];
        let action = palette_key_action(&cmds, 1, PaletteKey::Tab);
        assert_eq!(action, PaletteAction::InsertText("/SQL Pro ".to_string()));
        let PaletteAction::InsertText(text) = action else {
            panic!("expected insert text");
        };
        assert!(
            !palette_open_for_draft(&text, false),
            "inserted trailing space closes menu so user can append text"
        );
        assert_eq!(
            cursor_column_at_end(&text),
            9,
            "cursor column is character count at end of '/SQL Pro '"
        );
        assert_eq!(cursor_column_at_end("/rust "), 6);
    }

    #[test]
    fn palette_enter_runs_selected_command_immediately() {
        let cmds = vec!["/compact".to_string(), "/rust-dev".to_string()];
        let action = palette_key_action(&cmds, 1, PaletteKey::Enter);
        assert_eq!(action, PaletteAction::RunCommand("/rust-dev".to_string()));
        let PaletteAction::RunCommand(cmd) = action else {
            panic!("expected run command");
        };
        let names = vec!["rust-dev".to_string()];
        assert_eq!(
            parse(&cmd, &names),
            Ok(Some(ComposerCommand::Skill {
                name: "rust-dev".to_string(),
                args: String::new()
            })),
            "Enter command parses to immediate skill-load command"
        );
        assert_eq!(
            palette_key_action(&cmds, 0, PaletteKey::Enter),
            PaletteAction::RunCommand("/compact".to_string())
        );
        assert_eq!(
            palette_key_action(&cmds, 0, PaletteKey::Escape),
            PaletteAction::Dismiss
        );
    }

    #[test]
    fn palette_query_from_draft_strips_leading_slash() {
        assert_eq!(palette_query_from_draft("/"), "");
        assert_eq!(palette_query_from_draft("/ru"), "ru");
        assert_eq!(palette_query_from_draft("  /SQL"), "SQL");
    }

    #[test]
    fn filter_palette_entries_ranks_prefix_then_contains_then_description() {
        let entries = vec![
            (
                "/compact".to_string(),
                "Compact the chat history now".to_string(),
            ),
            ("/compact-clear".to_string(), "Clear more".to_string()),
            ("/review".to_string(), "Review code changes".to_string()),
            (
                "/rust-dev".to_string(),
                "Rust development skill".to_string(),
            ),
        ];
        assert_eq!(filter_palette_entries("", &entries), vec![0, 1, 2, 3]);
        assert_eq!(filter_palette_entries("   ", &entries), vec![0, 1, 2, 3]);
        assert_eq!(filter_palette_entries("comp", &entries), vec![0, 1]);
        assert_eq!(filter_palette_entries("/COMP", &entries), vec![0, 1]);
        assert_eq!(
            filter_palette_entries("view", &entries),
            vec![2],
            "description and name substring match"
        );
        assert_eq!(
            filter_palette_entries("skill", &entries),
            vec![3],
            "description-only match comes last"
        );
        assert_eq!(filter_palette_entries("zzz", &entries), Vec::<usize>::new());
    }

    #[test]
    fn filter_palette_entries_orders_name_contains_before_description_only() {
        let entries = vec![
            ("/alpha".to_string(), "matches target".to_string()),
            ("/target-tool".to_string(), "other".to_string()),
        ];
        assert_eq!(filter_palette_entries("target", &entries), vec![1, 0]);
    }

    #[test]
    fn clamp_palette_index_handles_empty_and_overflow() {
        assert_eq!(clamp_palette_index(0, 0), 0);
        assert_eq!(clamp_palette_index(7, 0), 0);
        assert_eq!(clamp_palette_index(2, 4), 2);
        assert_eq!(clamp_palette_index(9, 4), 3);
    }

    #[test]
    fn unknown_slash_word_errors() {
        let error = parse("/frobnicate now", &skills()).expect_err("unknown command");
        assert!(error.contains("/frobnicate"));
        assert!(error.contains("/compact"));
        assert!(error.contains("rust-dev"));
    }
    #[test]
    fn mcp_slash_forms_parse_exact_actions() {
        let sk = vec!["mcp".to_string()];
        assert_eq!(
            parse("/mcp", &sk),
            Ok(Some(ComposerCommand::Mcp(McpSlashAction::List)))
        );
        assert_eq!(
            parse("  /mcp list  ", &sk),
            Ok(Some(ComposerCommand::Mcp(McpSlashAction::List)))
        );
        assert_eq!(
            parse("/mcp status", &sk),
            Ok(Some(ComposerCommand::Mcp(McpSlashAction::Status)))
        );
        assert_eq!(
            parse("/mcp test", &sk),
            Ok(Some(ComposerCommand::Mcp(McpSlashAction::TestAll)))
        );
        assert_eq!(
            parse("/mcp test my-server", &sk),
            Ok(Some(ComposerCommand::Mcp(McpSlashAction::TestOne(
                "my-server".to_string()
            ))))
        );
        assert_eq!(
            parse("/mcp test my_server_2  ", &sk),
            Ok(Some(ComposerCommand::Mcp(McpSlashAction::TestOne(
                "my_server_2".to_string()
            ))))
        );
    }

    #[test]
    fn mcp_slash_unknown_args_never_fall_through_to_skill_lookup() {
        let sk = vec!["mcp".to_string(), "mcpx".to_string()];
        for bad in [
            "/mcp foo",
            "/mcp test a b",
            "/mcp list extra",
            "/mcp status extra",
            "/mcp test bad!name",
        ] {
            let err = parse(bad, &sk).expect_err("bad /mcp must be usage Err");
            assert!(
                err.contains("usage: /mcp [list|status|test [<server-name>]]"),
                "{bad}: expected usage string, got {err}"
            );
        }
        assert_eq!(
            parse("/mcpx", &sk),
            Ok(Some(ComposerCommand::Skill {
                name: "mcpx".to_string(),
                args: String::new()
            }))
        );
    }

    #[test]
    fn mcp_slash_listed_in_builtin_commands_for_palette() {
        assert!(
            BUILTIN_COMMANDS.contains(&(
                "/mcp",
                "Manage MCP servers: /mcp [list|status|test [<server-name>]]"
            )),
            "BUILTIN_COMMANDS missing /mcp row: {BUILTIN_COMMANDS:?}"
        );
        let entries: Vec<(String, String)> = BUILTIN_COMMANDS
            .iter()
            .map(|(c, d)| (c.to_string(), d.to_string()))
            .collect();
        let filtered = filter_palette_entries("mcp", &entries);
        assert!(!filtered.is_empty(), "palette filter 'mcp' must find /mcp");
        assert_eq!(entries[filtered[0]].0, "/mcp");
        assert_eq!(
            parse(&entries[filtered[0]].0, &[]),
            Ok(Some(ComposerCommand::Mcp(McpSlashAction::List)))
        );
    }
}
