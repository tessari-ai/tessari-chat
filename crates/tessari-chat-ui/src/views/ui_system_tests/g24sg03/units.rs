//! Pure unit tests for SG-03 explorer safety, player fake port, highlighter and metadata.

use super::{make_test_png, seed_workspace_files, TempFixture};
use crate::views::workspace_panel::code::{highlight_line, SyntaxKind};
use crate::views::workspace_panel::explorer::{
    kind_for_path, list_dir_safe, resolve_inside_root, FileViewKind,
};
use crate::views::workspace_panel::media::{
    apply_player_action, export_copy, file_info, png_dimensions, FakePlayerPort, PlayerAction,
};
use crate::views::workspace_panel::model::{
    resolved_console_sources, toggle_source_in_list, PlayerState,
};
use std::path::{Path, PathBuf};

#[test]
fn workspace_explorer_path_safety_refuses_escape_and_symlinks() {
    let fx_root = TempFixture::new("safe-root");
    let fx_out = TempFixture::new("safe-outside");
    seed_workspace_files(&fx_root.path);
    let outside_file = fx_out.path.join("secret.txt");
    std::fs::write(&outside_file, b"outside secret").expect("write outside");
    let link = fx_root.path.join("escape_link.txt");
    std::os::unix::fs::symlink(&outside_file, &link).expect("symlink to outside");

    let canon_root = fx_root.path.canonicalize().expect("canonical root");
    let expected_main = canon_root.join("main.rs");
    let got = resolve_inside_root(&fx_root.path, Path::new("main.rs"));
    assert_eq!(
        got.as_ref().ok(),
        Some(&expected_main),
        "inside relative file must resolve Ok to canonical path, got {got:?}"
    );

    let traversal = resolve_inside_root(&fx_root.path, Path::new("../"));
    assert!(
        traversal.is_err(),
        "directory traversal must be refused, got {traversal:?}"
    );
    let rel_escape = fx_root.path.join("../secret-outside-probe.txt");
    let _ = rel_escape;
    let outside_rel = format!(
        "../{}/secret.txt",
        fx_out
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("nonexistent")
    );
    let up_escape = resolve_inside_root(&fx_root.path, Path::new(&outside_rel));
    assert!(
        up_escape.is_err(),
        "`..` escape outside root must be refused, got {up_escape:?}"
    );

    let link_res = resolve_inside_root(&fx_root.path, Path::new("escape_link.txt"));
    assert!(
        link_res.is_err(),
        "symlink escaping root must be refused, got {link_res:?}"
    );
    let abs_res = resolve_inside_root(&fx_root.path, &outside_file);
    assert!(
        abs_res.is_err(),
        "absolute outside path must be refused, got {abs_res:?}"
    );
    let dir_res = resolve_inside_root(&fx_root.path, &fx_root.path);
    assert!(
        dir_res.is_err(),
        "directory (non-regular-file) must be refused for file open, got {dir_res:?}"
    );

    let entries = list_dir_safe(&fx_root.path, "").expect("list fixture root ok");
    assert!(
        entries.len() >= 6,
        "fixture has >=6 entries, listed {}",
        entries.len()
    );
    assert!(
        entries
            .iter()
            .all(|e| !e.name.contains("escape_link") || !e.is_dir),
        "listing must return clean entries"
    );
}

#[test]
fn workspace_player_trait_fake_records_commands_without_spawning_process() {
    let mut st = PlayerState {
        duration_ms: 10_000,
        ..PlayerState::default()
    };
    let path = PathBuf::from("/tmp/fake-only-player.mp4");
    let mut fake = FakePlayerPort::default();

    apply_player_action(&mut st, &path, PlayerAction::Toggle, &mut fake);
    assert!(st.playing, "Toggle on paused player must set playing=true");
    assert_eq!(
        fake.calls,
        vec!["play".to_string()],
        "Toggle to play must call port.play once"
    );

    apply_player_action(&mut st, &path, PlayerAction::SeekFwd, &mut fake);
    assert_eq!(st.position_ms, 2_500, "SeekFwd advances position by 2500ms");
    assert_eq!(
        fake.calls.last().map(String::as_str),
        Some("seek:2500"),
        "SeekFwd must call port.seek with new position"
    );

    apply_player_action(&mut st, &path, PlayerAction::Toggle, &mut fake);
    assert!(!st.playing, "second Toggle must pause player");
    assert_eq!(
        fake.calls.last().map(String::as_str),
        Some("pause"),
        "pause must call port.pause"
    );

    apply_player_action(&mut st, &path, PlayerAction::Stop, &mut fake);
    assert!(
        !st.playing && st.position_ms == 0,
        "Stop resets playing and position"
    );
    assert_eq!(
        fake.calls,
        vec!["play", "seek:2500", "pause", "stop"],
        "full ordered port call log must match exact expected commands (fake port only, zero afplay)"
    );
}

#[test]
fn code_highlighter_tokens_cover_rust_python_markdown_losslessly() {
    let rs_line = r#"pub fn main() { let s = "hi"; let n = 42; }"#;
    let rs_spans = highlight_line(rs_line, "rust");
    assert!(
        rs_spans
            .iter()
            .any(|s| s.kind == SyntaxKind::Keyword && s.text.contains("fn")),
        "rust line must contain Keyword span `fn`, got {rs_spans:?}"
    );
    assert!(
        rs_spans.iter().any(|s| s.kind == SyntaxKind::String),
        "rust line must contain String span"
    );
    assert!(
        rs_spans.iter().any(|s| s.kind == SyntaxKind::Number),
        "rust line must contain Number span"
    );

    let py_line = "def run(): # note";
    let py_spans = highlight_line(py_line, "python");
    assert!(
        py_spans
            .iter()
            .any(|s| s.kind == SyntaxKind::Keyword && s.text == "def"),
        "python line must contain Keyword `def`"
    );
    assert!(
        py_spans.iter().any(|s| s.kind == SyntaxKind::Comment),
        "python line must contain Comment span"
    );

    let md_line = "# Title";
    let md_spans = highlight_line(md_line, "markdown");
    assert!(
        md_spans.iter().any(|s| s.kind == SyntaxKind::Keyword),
        "markdown heading marker must be highlighted Keyword"
    );

    for (line, spans) in [
        (rs_line, &rs_spans),
        (py_line, &py_spans),
        (md_line, &md_spans),
    ] {
        let joined: String = spans.iter().map(|s| s.text.as_str()).collect();
        assert!(
            !spans.is_empty() && !joined.is_empty(),
            "control arm: input and spans non-empty"
        );
        assert_eq!(
            joined, line,
            "span concatenation must equal source line losslessly"
        );
    }
}

#[test]
fn workspace_file_kinds_png_metadata_and_export_unit() {
    assert_eq!(
        kind_for_path(Path::new("a.rs")),
        FileViewKind::Code,
        "kind_for_path maps rs to Code"
    );
    assert_eq!(kind_for_path(Path::new("a.py")), FileViewKind::Code);
    assert_eq!(kind_for_path(Path::new("a.md")), FileViewKind::Code);
    assert_eq!(kind_for_path(Path::new("a.png")), FileViewKind::Image);
    assert_eq!(kind_for_path(Path::new("a.mp4")), FileViewKind::Video);
    assert_eq!(kind_for_path(Path::new("a.wav")), FileViewKind::Audio);
    assert_eq!(kind_for_path(Path::new("a.bin")), FileViewKind::Other);

    let png = make_test_png(8, 6);
    assert_eq!(
        png_dimensions(&png),
        Some((8, 6)),
        "PNG IHDR dimensions must parse to (8, 6)"
    );
    assert_eq!(
        png_dimensions(b"not a png at all"),
        None,
        "non-PNG bytes return None dimensions"
    );

    let fx_src = TempFixture::new("exp-src");
    let fx_dst = TempFixture::new("exp-dst");
    let src_p = fx_src.path.join("img.png");
    std::fs::write(&src_p, &png).expect("write src png");
    let meta = file_info(&src_p).expect("file_info ok");
    assert_eq!(
        meta.dimensions,
        Some((8, 6)),
        "file_info dimensions present for PNG"
    );
    assert_eq!(
        meta.size_bytes,
        u64::try_from(png.len()).unwrap_or(0),
        "file_info size matches byte count"
    );

    let out = export_copy(&src_p, &fx_dst.path).expect("export_copy copies file to dest dir");
    assert_eq!(
        std::fs::read(&out).expect("read exported"),
        png,
        "exported file bytes equal original"
    );
}

#[test]
fn console_sources_option_none_default_vs_explicit_empty_and_serde() {
    let def_srcs = resolved_console_sources(&None);
    assert_eq!(
        def_srcs,
        vec!["app".to_string(), "model_server".to_string()],
        "None resolves to 2 default sources"
    );
    assert_eq!(
        resolved_console_sources(&Some(Vec::new())),
        Vec::<String>::new(),
        "explicit Some(empty) stays empty, not defaulted"
    );

    let toggled = toggle_source_in_list(&def_srcs, "agent_tools");
    assert_eq!(
        toggled,
        vec!["app", "model_server", "agent_tools"],
        "canonical ordered toggle adds agent_tools at canonical slot"
    );
    let back = toggle_source_in_list(&toggled, "app");
    assert_eq!(
        back,
        vec!["model_server", "agent_tools"],
        "toggling existing app removes only app"
    );

    let settings = crate::AppSettings {
        workspace_console_sources: Some(vec![]),
        ..Default::default()
    };
    let encoded = serde_json::to_string(&settings).expect("serialize settings");
    let decoded: crate::AppSettings = serde_json::from_str(&encoded).expect("deserialize settings");
    assert_eq!(
        decoded.workspace_console_sources,
        Some(Vec::new()),
        "explicit Some(empty) roundtrips as Some(empty)"
    );

    let mut legacy_val: serde_json::Value = serde_json::from_str(&encoded).expect("json value");
    if let Some(obj) = legacy_val.as_object_mut() {
        obj.remove("workspace_console_sources");
    }
    let legacy: crate::AppSettings =
        serde_json::from_value(legacy_val).expect("legacy settings json deserialize");
    assert_eq!(
        legacy.workspace_console_sources, None,
        "legacy JSON without field deserializes to None"
    );
    assert_eq!(
        resolved_console_sources(&legacy.workspace_console_sources),
        def_srcs,
        "legacy None resolves to default sources"
    );
}
