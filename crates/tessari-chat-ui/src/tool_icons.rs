//! Single flat monochrome Outline SVG icon family for tool and block headers.

use gpui::{px, svg, Hsla, Styled};

/// Returns the icon asset stem (`assets/tools/<stem>.svg`) for a tool name.
pub fn icon_asset_for_tool(name: &str) -> &'static str {
    match name {
        "glob" | "find_files" | "list_files" => "glob",
        "grep" | "search_in_files" => "search",
        "read" | "read_file" => "read",
        "write" | "write_file" => "write",
        "edit" | "edit_file" | "str_replace_editor" => "edit",
        "bash" | "shell" | "run_command" => "terminal",
        "skill" | "list_skills" | "load_workspace_dependencies" => "skill",
        "read_skill_ref" => "book",
        "plugin_hook" => "workflow",
        "todo_write" => "todo",
        "job_output" | "job_list" | "job_kill" => "activity",
        "get_goal" | "create_goal" | "update_goal" => "goal",
        "ask_user_question" => "question",
        "web_fetch" | "web_search" => "globe",
        "present" => "package",
        "sidebar_control" => "sidebar-left",
        "open_file_in_panel" => "image",
        "browser_control" => "globe",
        "read_image" => "image",
        "working_directory" | "get_working_dir" => "folder",
        n if n.starts_with("terminal_") => "terminal",
        "subagent"
        | "subagent_fork"
        | "list_agents"
        | "send_message"
        | "interrupt_agent"
        | "list_subagent_models" => "users",
        "workflow" => "workflow",
        "draw_table" => "table",
        "NotebookEdit" => "notebook",
        "ReportFindings" => "report-findings",
        _ => "tool",
    }
}

/// Returns the embedded SVG bytes for an asset stem (unknown stems get the fallback tool icon).
pub fn icon_bytes(stem: &str) -> &'static [u8] {
    match stem {
        "search" => include_bytes!("../assets/tools/search.svg"),
        "glob" => include_bytes!("../assets/tools/glob.svg"),
        "read" => include_bytes!("../assets/tools/read.svg"),
        "write" => include_bytes!("../assets/tools/write.svg"),
        "edit" => include_bytes!("../assets/tools/edit.svg"),
        "terminal" => include_bytes!("../assets/tools/terminal.svg"),
        "skill" => include_bytes!("../assets/tools/skill.svg"),
        "book" => include_bytes!("../assets/tools/book.svg"),
        "todo" => include_bytes!("../assets/tools/todo.svg"),
        "bulb" => include_bytes!("../assets/tools/bulb.svg"),
        "chevron-right" => include_bytes!("../assets/tools/chevron-right.svg"),
        "chevron-left" => include_bytes!("../assets/tools/chevron-left.svg"),
        "reload" => include_bytes!("../assets/tools/reload.svg"),
        "sidebar-right" => include_bytes!("../assets/tools/sidebar-right.svg"),
        "sidebar-left" => include_bytes!("../assets/tools/sidebar-left.svg"),
        "external-link" => include_bytes!("../assets/tools/external-link.svg"),
        "chevron-down" => include_bytes!("../assets/tools/chevron-down.svg"),
        "activity" => include_bytes!("../assets/tools/activity.svg"),
        "goal" => include_bytes!("../assets/tools/goal.svg"),
        "question" => include_bytes!("../assets/tools/question.svg"),
        "globe" => include_bytes!("../assets/tools/globe.svg"),
        "image" => include_bytes!("../assets/tools/image.svg"),
        "package" => include_bytes!("../assets/tools/package.svg"),
        "users" => include_bytes!("../assets/tools/users.svg"),
        "workflow" => include_bytes!("../assets/tools/workflow.svg"),
        "folder" => include_bytes!("../assets/tools/folder.svg"),
        "settings" => include_bytes!("../assets/tools/settings.svg"),
        "moon" => include_bytes!("../assets/tools/moon.svg"),
        "layers" => include_bytes!("../assets/tools/layers.svg"),
        "grid" => include_bytes!("../assets/tools/grid.svg"),
        "more" => include_bytes!("../assets/tools/more.svg"),
        "plus" => include_bytes!("../assets/tools/plus.svg"),
        "table" => include_bytes!("../assets/tools/table.svg"),
        "fork" => include_bytes!("../assets/tools/fork.svg"),
        "copy" => include_bytes!("../assets/tools/copy.svg"),
        "retry" => include_bytes!("../assets/tools/retry.svg"),
        "notebook" => include_bytes!("../assets/tools/notebook.svg"),
        "report-findings" => include_bytes!("../assets/tools/report-findings.svg"),
        "archive" => include_bytes!("../assets/tools/archive.svg"),
        "clock" => include_bytes!("../assets/tools/clock.svg"),
        "download" => include_bytes!("../assets/tools/download.svg"),
        "film" => include_bytes!("../assets/tools/film.svg"),
        "link" => include_bytes!("../assets/tools/link.svg"),
        "mic" => include_bytes!("../assets/tools/mic.svg"),
        "music" => include_bytes!("../assets/tools/music.svg"),
        "pin" => include_bytes!("../assets/tools/pin.svg"),
        "play" => include_bytes!("../assets/tools/play.svg"),
        "sparkles" => include_bytes!("../assets/tools/sparkles.svg"),
        "stop" => include_bytes!("../assets/tools/stop.svg"),
        "trash" => include_bytes!("../assets/tools/trash.svg"),
        "upload" => include_bytes!("../assets/tools/upload.svg"),
        "video" => include_bytes!("../assets/tools/video.svg"),
        "waveform" => include_bytes!("../assets/tools/waveform.svg"),
        "zip" => include_bytes!("../assets/tools/zip.svg"),
        _ => include_bytes!("../assets/tools/tool.svg"),
    }
}

/// Convenience lookup for a tool name's embedded SVG bytes.
pub fn tool_icon_bytes(name: &str) -> &'static [u8] {
    icon_bytes(icon_asset_for_tool(name))
}

/// Bytes for a non-tool block icon stem (`bulb`, `chevron-right`, `chevron-down`, `tool`).
pub fn block_icon_bytes(stem: &str) -> &'static [u8] {
    icon_bytes(stem)
}

/// Small monochrome SVG icon element for chips and compact menu rows.
pub(crate) fn chip_icon_element(stem: &str, color: Hsla) -> gpui::Svg {
    svg()
        .data(icon_bytes(stem))
        .w(px(14.0))
        .h(px(14.0))
        .flex_none()
        .text_color(color)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFERED_NOW: &[&str] = &[
        "glob",
        "grep",
        "read",
        "write",
        "edit",
        "bash",
        "skill",
        "todo_write",
        "read_skill_ref",
    ];
    const FUTURE_DSH: &[&str] = &[
        "job_output",
        "job_list",
        "job_kill",
        "get_goal",
        "create_goal",
        "update_goal",
        "ask_user_question",
        "web_fetch",
        "web_search",
        "present",
        "read_image",
        "working_directory",
        "str_replace_editor",
        "terminal_open",
        "terminal_send",
        "terminal_read",
        "terminal_signal",
        "terminal_close",
        "terminal_list",
        "load_workspace_dependencies",
        "subagent",
        "subagent_fork",
        "list_agents",
        "send_message",
        "interrupt_agent",
        "list_subagent_models",
        "workflow",
    ];
    const LEGACY: &[(&str, &str)] = &[
        ("list_files", "glob"),
        ("read_file", "read"),
        ("write_file", "write"),
        ("edit_file", "edit"),
        ("run_command", "terminal"),
        ("shell", "terminal"),
        ("get_working_dir", "folder"),
        ("search_in_files", "search"),
        ("find_files", "glob"),
        ("list_skills", "skill"),
    ];

    fn assert_valid_outline(svg: &[u8]) {
        let text = std::str::from_utf8(svg).expect("utf8 svg");
        assert!(text.contains(r#"viewBox="0 0 24 24""#), "{text}");
        assert!(text.contains(r#"stroke="currentColor""#), "{text}");
        assert!(text.contains(r#"fill="none""#), "{text}");
        assert!(text.contains(r#"stroke-width="1.5""#), "{text}");
        assert!(text.contains(r#"stroke-linecap="round""#), "{text}");
        assert!(text.contains(r#"stroke-linejoin="round""#), "{text}");
        assert!(!text.contains('#'), "no hex colors: {text}");
        let open_tag = text.split('>').next().unwrap_or("");
        assert!(
            !open_tag.contains(" width="),
            "no hardcoded width attr: {text}"
        );
        assert!(
            !open_tag.contains(" height="),
            "no hardcoded height attr: {text}"
        );
    }

    #[test]
    fn all_offered_and_planned_dsh_tools_have_specific_valid_icons() {
        for name in OFFERED_NOW.iter().chain(FUTURE_DSH.iter()) {
            let stem = icon_asset_for_tool(name);
            assert_ne!(
                stem, "tool",
                "{name} should have a specific icon, not generic tool"
            );
            assert_valid_outline(tool_icon_bytes(name));
            assert_valid_outline(icon_bytes(stem));
        }
    }

    #[test]
    fn notebook_edit_and_report_findings_have_distinct_outline_icons() {
        let nb = icon_asset_for_tool("NotebookEdit");
        let rf = icon_asset_for_tool("ReportFindings");
        assert_ne!(nb, "tool", "NotebookEdit needs specific icon");
        assert_ne!(rf, "tool", "ReportFindings needs specific icon");
        assert_ne!(nb, rf, "distinct stems for distinct tools");
        assert_valid_outline(icon_bytes(nb));
        assert_valid_outline(icon_bytes(rf));
    }

    #[test]
    fn legacy_tools_map_to_expected_icons_and_unknown_gets_fallback() {
        for (name, expected_stem) in LEGACY {
            assert_eq!(icon_asset_for_tool(name), *expected_stem, "for {name}");
        }
        assert_eq!(icon_asset_for_tool("unknown_custom_xyz"), "tool");
        assert_valid_outline(tool_icon_bytes("unknown_custom_xyz"));
        for stem in ["bulb", "chevron-right", "chevron-down", "tool"] {
            assert_valid_outline(block_icon_bytes(stem));
        }
    }
}
