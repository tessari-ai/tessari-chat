//! C23 right-panel tab order, Browser-only URL bar and explorer root/folder tests.

use std::path::Path;

use super::{mount_with_wd, try_click, TempFixture};
use crate::theme::ThemePalette;
use crate::views::workspace_panel::explorer::{entry_selector, list_dir_safe};
use crate::views::workspace_panel::model::WorkspaceTab;
use crate::views::workspace_panel::rootnav::{
    enter_folder_rel, resolve_explorer_base_root, up_folder_rel,
};
use gpui::TestAppContext;

#[test]
fn workspace_explorer_root_never_defaults_to_fs_root_and_navigates_folders_safely() {
    let base_fx = TempFixture::new("root-base");
    let out_fx = TempFixture::new("root-out");
    let base = base_fx.canon();
    let outside = out_fx.canon();
    std::fs::create_dir_all(base.join("src_dir")).expect("create src_dir");
    std::fs::write(base.join("src_dir/inner.rs"), "fn inner() {}\n").expect("write inner.rs");
    std::fs::write(base.join("top.rs"), "fn top() {}\n").expect("write top.rs");
    std::os::unix::fs::symlink(&outside, base.join("evil_link")).expect("create symlink escape");

    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let root_when_cwd_root =
        resolve_explorer_base_root(None, None, None, Some(Path::new("/")), home.as_deref());
    assert_ne!(
        root_when_cwd_root,
        std::path::PathBuf::from("/"),
        "default explorer root must NEVER be filesystem root / when process cwd is /"
    );

    let base_s = base.to_string_lossy().to_string();
    let chat_pref = resolve_explorer_base_root(
        None,
        Some(&base_s),
        None,
        Some(Path::new("/")),
        home.as_deref(),
    );
    assert_eq!(
        chat_pref.canonicalize().unwrap_or_default(),
        base.clone(),
        "chat working_dir must be preferred as explorer base root over cwd"
    );
    let chat_slash_ignored =
        resolve_explorer_base_root(None, Some("/"), None, Some(Path::new("/")), home.as_deref());
    assert_ne!(
        chat_slash_ignored,
        std::path::PathBuf::from("/"),
        "chat working_dir `/` must never be used as project root"
    );

    let entered = enter_folder_rel(&base, "src_dir");
    assert_eq!(
        entered.unwrap_or_default(),
        "src_dir",
        "entering folder src_dir must return relative dir `src_dir`"
    );
    let entries = list_dir_safe(&base, "src_dir").unwrap_or_default();
    assert!(
        entries.iter().any(|e| e.name == "inner.rs" && !e.is_dir),
        "navigated folder src_dir must list inner.rs, got {entries:?}"
    );
    assert_eq!(
        up_folder_rel(&base, "src_dir"),
        "",
        "Up from src_dir must return to workspace root relative dir"
    );
    assert_eq!(
        up_folder_rel(&base, ""),
        "",
        "Up at base root must stay clamped at base root"
    );

    let esc = enter_folder_rel(&base, "evil_link");
    assert!(
        matches!(&esc, Err(msg) if msg.contains("escapes")),
        "symlink folder escaping workspace root must be refused with `escapes` refusal message, got {esc:?}"
    );
}

#[gpui::test]
fn right_panel_tabs_above_url_bar_url_only_on_browser_and_files_project_root(
    cx: &mut TestAppContext,
) {
    let fx = TempFixture::new("panel-root");
    let root = fx.canon();
    std::fs::create_dir_all(root.join("alpha_dir")).expect("create alpha_dir");
    std::fs::write(root.join("alpha_dir/inner.rs"), "pub fn inner() {}\n").expect("write inner.rs");
    let root_s = root.to_string_lossy().to_string();

    let (_store, view, vtc) = mount_with_wd(cx, Some(&root_s), ThemePalette::ClassicDark);
    view.update(vtc, |v, cx| {
        v.preview_open = true;
        v.workspace_panel.tab = WorkspaceTab::Files;
        v.workspace_panel.root_override = None;
        v.workspace_panel.explorer_rel_dir = String::new();
        cx.notify();
    });
    vtc.run_until_parked();
    super::draw_now(vtc);

    assert!(
        vtc.debug_bounds("preview-address-input").is_none(),
        "browser address URL input must NOT render on Files tab"
    );
    assert!(
        vtc.debug_bounds("workspace-root-label").is_some(),
        "workspace root label selector must render on Files pane"
    );

    let folder_sel = entry_selector("alpha_dir");
    assert!(
        try_click(vtc, &folder_sel),
        "folder row selector {folder_sel} must be clickable"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.workspace_panel.explorer_rel_dir.clone()),
        "alpha_dir",
        "clicking directory row must navigate into alpha_dir"
    );
    assert!(
        try_click(vtc, "workspace-explorer-up"),
        "Up button workspace-explorer-up must render and be clickable"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.workspace_panel.explorer_rel_dir.clone()),
        "",
        "Up button must return explorer to base root"
    );

    assert!(
        try_click(vtc, "workspace-tab-browser"),
        "Browser tab must be clickable"
    );
    let b_tabs = vtc
        .debug_bounds("workspace-tabs-bar")
        .expect("tabs bar bounds on Browser");
    let b_addr = vtc
        .debug_bounds("preview-address-input")
        .expect("URL input must render on Browser");
    assert!(
        b_tabs.origin.y < b_addr.origin.y,
        "workspace tab strip must sit ABOVE browser URL toolbar (tabs y {:?} < url y {:?})",
        b_tabs.origin.y,
        b_addr.origin.y
    );

    assert!(
        try_click(vtc, "workspace-tab-terminal"),
        "Terminal tab must be clickable from Browser"
    );
    assert!(
        vtc.debug_bounds("preview-address-input").is_none(),
        "browser URL input must NOT render on Terminal tab"
    );
}
