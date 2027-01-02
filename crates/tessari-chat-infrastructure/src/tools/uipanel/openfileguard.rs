//! Root containment and typed file kind dispatch tests for `open_file_in_panel` (`C19`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;

use super::openfile::{execute_open_file, resolve_open_file_in_roots};
use super::port::{PanelFileKind, SharedUiPanelPort, UiPanelAction, UiPanelEffectPort};

#[derive(Default)]
struct FakeFilePort {
    calls: Mutex<Vec<(String, UiPanelAction)>>,
}

impl FakeFilePort {
    fn recorded(&self) -> Vec<(String, UiPanelAction)> {
        self.guard().clone()
    }

    fn guard(&self) -> MutexGuard<'_, Vec<(String, UiPanelAction)>> {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl UiPanelEffectPort for FakeFilePort {
    fn apply(&self, owner_chat_id: &str, action: UiPanelAction) -> Result<String, String> {
        self.guard().push((owner_chat_id.to_string(), action));
        Ok("fake-file-applied".to_string())
    }
}

struct TempPair {
    base: PathBuf,
    root: PathBuf,
    outside: PathBuf,
}

impl TempPair {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base =
            std::env::temp_dir().join(format!("sg11-openfile-{}-{nanos}", std::process::id()));
        let root = base.join("root");
        let outside = base.join("outside");
        std::fs::create_dir_all(root.join("adir")).expect("create adir");
        std::fs::create_dir_all(root.join("sub")).expect("create sub");
        std::fs::create_dir_all(&outside).expect("create outside dir");
        for name in [
            "pic.png",
            "clip.mp4",
            "song.mp3",
            "page.html",
            "doc.pdf",
            "note.md",
            "code.rs",
            "plain.txt",
            "data.xyz",
        ] {
            std::fs::write(root.join(name), format!("content for {name}"))
                .expect("write sample file");
        }
        std::fs::write(outside.join("secret.txt"), "outside secret").expect("write outside file");
        let canon_root = std::fs::canonicalize(&root).expect("canonicalize root");
        let canon_out = std::fs::canonicalize(&outside).expect("canonicalize outside");
        Self {
            base,
            root: canon_root,
            outside: canon_out,
        }
    }
}

impl Drop for TempPair {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

#[test]
fn open_file_in_panel_kind_and_root_guard() {
    let tree = TempPair::new();
    let roots = vec![tree.root.clone()];
    let fake = Arc::new(FakeFilePort::default());
    let port: SharedUiPanelPort = fake.clone();

    // In-root-normalizing ".." input ("sub/../pic.png" -> existing root/pic.png): inner resolve_inside
    // would ALLOW it, so only the explicit ParentDir refusal stands before property (no absorber).
    let dotdot = resolve_open_file_in_roots(&roots, "sub/../pic.png");
    assert!(
        matches!(&dotdot, Err(e) if e.contains("parent traversal")),
        "open_file_in_panel must refuse .. parent traversal before port: {dotdot:?}"
    );
    assert!(
        fake.recorded().is_empty(),
        "dotdot refusal must happen before any port call"
    );

    let cases = [
        ("pic.png", PanelFileKind::Image),
        ("clip.mp4", PanelFileKind::Video),
        ("song.mp3", PanelFileKind::Audio),
        ("page.html", PanelFileKind::Html),
        ("doc.pdf", PanelFileKind::Pdf),
        ("note.md", PanelFileKind::Markdown),
        ("code.rs", PanelFileKind::Code),
        ("plain.txt", PanelFileKind::Text),
        ("data.xyz", PanelFileKind::Other),
    ];
    for (rel, expected_kind) in cases {
        let res = resolve_open_file_in_roots(&roots, rel);
        let resolved = match res {
            Ok(r) => r,
            Err(e) => panic!("inside regular file {rel} must resolve Ok, got Err: {e}"),
        };
        assert_eq!(
            resolved.kind, expected_kind,
            "resolved kind mismatch for {rel}"
        );
        assert_eq!(
            resolved.path,
            std::fs::canonicalize(tree.root.join(rel)).expect("canon expected"),
            "resolved canonical path mismatch for {rel}"
        );

        let exec = execute_open_file(&json!({"path": rel}), &roots, Some(&port), "chat-fg");
        assert!(
            exec.is_ok(),
            "execute_open_file must succeed for {rel}: {exec:?}"
        );
        let last = fake.recorded().last().cloned();
        assert_eq!(
            last,
            Some((
                "chat-fg".to_string(),
                UiPanelAction::OpenFile {
                    path: std::fs::canonicalize(tree.root.join(rel)).expect("canon expected"),
                    kind: expected_kind,
                    focus: true,
                }
            )),
            "fake port must receive typed OpenFile action with default focus=true for {rel}"
        );
    }

    let focus_false = execute_open_file(
        &json!({"path": "pic.png", "focus": false}),
        &roots,
        Some(&port),
        "chat-fg",
    );
    assert!(focus_false.is_ok(), "focus=false execution must return Ok");
    assert_eq!(
        fake.recorded().last().cloned().map(|(_, a)| a),
        Some(UiPanelAction::OpenFile {
            path: std::fs::canonicalize(tree.root.join("pic.png")).expect("canon"),
            kind: PanelFileKind::Image,
            focus: false,
        }),
        "focus=false must be passed through to typed OpenFile action"
    );

    #[cfg(unix)]
    std::os::unix::fs::symlink(
        tree.outside.join("secret.txt"),
        tree.root.join("escape_link.txt"),
    )
    .expect("create outside symlink");
    #[cfg(unix)]
    std::os::unix::fs::symlink(tree.root.join("pic.png"), tree.root.join("ok_link.txt"))
        .expect("create inside symlink");
    #[cfg(unix)]
    {
        let in_link = resolve_open_file_in_roots(&roots, "ok_link.txt");
        assert!(
            in_link.is_ok(),
            "symlink resolving inside root to regular file must be allowed: {in_link:?}"
        );
    }

    let abs_outside = tree.outside.join("secret.txt").display().to_string();
    let mut negative_ran = 0usize;
    let neg_cases = [
        ("sub/../pic.png", "parent-traversal"),
        ("adir", "directory"),
        (".", "root-dir"),
        ("missing-not-there.png", "missing-file"),
        ("", "empty-path"),
    ];
    for (raw, label) in neg_cases {
        let before = fake.recorded().len();
        let res = execute_open_file(&json!({"path": raw}), &roots, Some(&port), "chat-fg");
        let err = match res {
            Ok(v) => panic!("negative case {label} ({raw}) must refuse, got Ok({v})"),
            Err(e) => e,
        };
        match label {
            "parent-traversal" => assert!(
                err.contains("parent traversal"),
                "parent traversal refusal must name parent traversal, got: {err}"
            ),
            "directory" | "root-dir" => assert!(
                err.contains("regular file"),
                "{label} refusal must name regular file, got: {err}"
            ),
            "missing-file" => assert!(
                err.contains("not found"),
                "missing file refusal must name not found, got: {err}"
            ),
            "empty-path" => assert!(
                err.contains("non-empty") || err.contains("path"),
                "empty path refusal must name path, got: {err}"
            ),
            _ => panic!("unhandled negative label {label}"),
        }
        assert_eq!(
            fake.recorded().len(),
            before,
            "refused case {label} must not dispatch any effect to UI port"
        );
        negative_ran += 1;
    }

    let out_abs = execute_open_file(
        &json!({"path": abs_outside}),
        &roots,
        Some(&port),
        "chat-fg",
    );
    match out_abs {
        Ok(v) => panic!("absolute outside-root path must refuse, got Ok({v})"),
        Err(e) => assert!(
            e.to_ascii_lowercase().contains("escapes"),
            "outside-root refusal must name escapes, got: {e}"
        ),
    }
    #[cfg(unix)]
    {
        let sym = execute_open_file(
            &json!({"path": "escape_link.txt"}),
            &roots,
            Some(&port),
            "chat-fg",
        );
        match sym {
            Ok(v) => panic!("symlink escaping root must refuse, got Ok({v})"),
            Err(e) => assert!(
                e.to_ascii_lowercase().contains("escapes"),
                "symlink escape refusal must name escapes, got: {e}"
            ),
        }
    }
    assert!(
        resolve_open_file_in_roots(&[], "pic.png").is_err(),
        "empty roots must refuse"
    );
    assert_eq!(
        negative_ran, 5,
        "all 5 base negative path classes must execute"
    );
}
