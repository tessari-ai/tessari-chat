//! Filesystem (`read`/`write`/`edit`) dsh behavior tests.

use super::*;
use std::path::{Path, PathBuf};

fn root(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dsh-tools-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp root");
    dir.canonicalize().expect("canonical temp root")
}

fn write(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().expect("parent dir")).expect("mkdir parent");
    std::fs::write(p, content).expect("write fixture");
}

#[test]
fn read_returns_dsh_envelope_numbered_lines_and_window_refusals() {
    let r = root("read");
    write(&r, "notes.txt", "a\nb\nc\nd\ne\n");
    let wd = r.to_str().expect("test expectation");

    let out = execute_tool(
        "read",
        r#"{"file_path":"notes.txt","offset":2,"limit":2}"#,
        Some(wd),
    )
    .expect("read ok");
    assert!(out.starts_with("<path>"), "envelope start: {out}");
    assert!(out.contains("<type>file</type>"), "type line: {out}");
    assert!(out.contains("\n2: b\n3: c\n\n"), "numbered window: {out}");
    assert!(
        out.contains("(Showing lines 2-3 of 5. Use offset=4 to continue.)"),
        "continuation footer: {out}"
    );
    assert!(out.ends_with("</content>"));

    let tail =
        execute_tool("read", r#"{"file_path":"notes.txt"}"#, Some(wd)).expect("test expectation");
    assert!(
        tail.contains("(End of file - total 5 lines)"),
        "eof footer: {tail}"
    );

    let cap_err = execute_tool(
        "read",
        r#"{"file_path":"notes.txt","limit":2001}"#,
        Some(wd),
    )
    .expect_err("limit over cap refused");
    assert!(
        cap_err.contains("limit must be less than or equal to 2000"),
        "{cap_err}"
    );

    let eof_err = execute_tool("read", r#"{"file_path":"notes.txt","offset":9}"#, Some(wd))
        .expect_err("past eof refused");
    assert!(eof_err.contains("offset 9 is out of range"), "{eof_err}");

    let blank_err =
        execute_tool("read", r#"{"file_path":"  "}"#, Some(wd)).expect_err("blank path refused");
    assert!(
        blank_err.contains("file_path must be a non-empty string"),
        "{blank_err}"
    );

    assert!(execute_tool("read", r#"{"file_path":"../../etc/passwd"}"#, Some(wd)).is_err());
    let _ = std::fs::remove_dir_all(&r);
}

#[test]
fn write_creates_parents_and_reports_created_then_updated() {
    let r = root("write");
    let wd = r.to_str().expect("test expectation");
    let first = execute_tool(
        "write",
        r#"{"file_path":"sub/dir/привет.txt","content":"Привет\nмир"}"#,
        Some(wd),
    )
    .expect("write create");
    assert!(first.contains("<type>file</type>"), "{first}");
    assert!(first.contains("\nCreated file\n</content>"), "{first}");
    assert_eq!(
        std::fs::read_to_string(r.join("sub/dir/привет.txt")).expect("test expectation"),
        "Привет\nмир"
    );
    let second = execute_tool(
        "write",
        r#"{"file_path":"sub/dir/привет.txt","content":"новое"}"#,
        Some(wd),
    )
    .expect("write update");
    assert!(second.contains("\nUpdated file\n</content>"), "{second}");
    assert!(execute_tool(
        "write",
        r#"{"file_path":"../evil.txt","content":"x"}"#,
        Some(wd)
    )
    .is_err());
    assert!(!r
        .parent()
        .expect("test expectation")
        .join("evil.txt")
        .exists());
    let _ = std::fs::remove_dir_all(&r);
}

#[test]
fn edit_dsh_literal_replacement_and_exact_refusals() {
    let r = root("edit");
    write(&r, "code.txt", "foo\nbar\nfoo\r\nbaz\n");
    let wd = r.to_str().expect("test expectation");

    let amb = execute_tool(
        "edit",
        r#"{"file_path":"code.txt","old_string":"foo","new_string":"FOO"}"#,
        Some(wd),
    )
    .expect_err("ambiguous edit refused");
    assert!(amb.contains("old_string matched 2 times in"), "{amb}");
    assert!(amb.contains("set replace_all to true"), "{amb}");

    let missing = execute_tool(
        "edit",
        r#"{"file_path":"code.txt","old_string":"absent","new_string":"x"}"#,
        Some(wd),
    )
    .expect_err("missing old_string refused");
    assert!(missing.contains("old_string was not found in"), "{missing}");

    let same = execute_tool(
        "edit",
        r#"{"file_path":"code.txt","old_string":"foo","new_string":"foo"}"#,
        Some(wd),
    )
    .expect_err("identical strings refused");
    assert!(
        same.contains("old_string and new_string must differ"),
        "{same}"
    );

    let one = execute_tool(
        "edit",
        r#"{"file_path":"code.txt","old_string":"bar","new_string":"BAR"}"#,
        Some(wd),
    )
    .expect("single edit ok");
    assert!(one.contains("has been updated successfully."), "{one}");
    assert!(!one.contains("All occurrences"), "{one}");

    let all = execute_tool(
        "edit",
        r#"{"file_path":"code.txt","old_string":"foo","new_string":"FOO","replace_all":true}"#,
        Some(wd),
    )
    .expect("replace_all ok");
    assert!(
        all.contains("All occurrences were successfully replaced."),
        "{all}"
    );
    let saved = std::fs::read_to_string(r.join("code.txt")).expect("test expectation");
    assert_eq!(
        saved.matches("FOO").count(),
        2,
        "CRLF-normalized literal replace: {saved:?}"
    );
    let _ = std::fs::remove_dir_all(&r);
}

#[test]
fn write_and_edit_cannot_write_into_read_only_extra_roots() {
    let work = root("extra-work");
    let skill_dir = root("extra-skill");
    write(&skill_dir, "SKILL.md", "original skill body\n");
    let wd = work.to_str().expect("test expectation");
    let abs_skill = skill_dir.join("SKILL.md");
    let args = serde_json::json!({"file_path": abs_skill.display().to_string()}).to_string();

    // Reading inside extra root is allowed.
    let read_ok =
        execute_tool_with_roots("read", &args, Some(wd), std::slice::from_ref(&skill_dir));
    assert!(
        read_ok.is_ok(),
        "read inside extra root allowed: {read_ok:?}"
    );

    // Writing inside extra root is REFUSED (extra roots are read-only!).
    let write_args =
        serde_json::json!({"file_path": abs_skill.display().to_string(), "content": "OVERWRITTEN"})
            .to_string();
    let write_res = execute_tool_with_roots(
        "write",
        &write_args,
        Some(wd),
        std::slice::from_ref(&skill_dir),
    );
    assert!(
        write_res.is_err(),
        "write into extra root must be refused: {write_res:?}"
    );
    let edit_args = serde_json::json!({
        "file_path": abs_skill.display().to_string(),
        "old_string": "original",
        "new_string": "OVERWRITTEN"
    })
    .to_string();
    let edit_res = execute_tool_with_roots(
        "edit",
        &edit_args,
        Some(wd),
        std::slice::from_ref(&skill_dir),
    );
    assert!(
        edit_res.is_err(),
        "edit into extra root must be refused: {edit_res:?}"
    );
    assert_eq!(
        std::fs::read_to_string(&abs_skill).expect("test expectation"),
        "original skill body\n"
    );
    let _ = std::fs::remove_dir_all(&work);
    let _ = std::fs::remove_dir_all(&skill_dir);
}

#[test]
fn cd_relative_read_and_skill_root_read_only_confinement() {
    let base = std::env::temp_dir().join(format!("dsh-cd-skill-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("ws");
    let sub = ws.join("sub");
    let skill = base.join("skilldir");
    std::fs::create_dir_all(&sub).expect("mkdir sub");
    std::fs::create_dir_all(&skill).expect("mkdir skill");
    std::fs::write(sub.join("inner.txt"), "inside sub\n").expect("write inner");
    std::fs::write(skill.join("ref.md"), "skill ref secret\n").expect("write ref");

    let ws_s = ws
        .canonicalize()
        .expect("canon ws")
        .to_string_lossy()
        .to_string();
    let extra = vec![skill.canonicalize().expect("canon skill")];
    let outcome = super::execute_tool_session(
        "working_directory",
        "{\"cd\":\"sub\"}",
        Some(&ws_s),
        &extra,
        &super::ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some("cd-test"),
            image_route: None,
            goal_authority: super::GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: None,
        },
    );
    let new_wd = outcome
        .new_working_dir
        .expect("cd produced new_working_dir");
    assert!(new_wd.ends_with("sub"), "cd target ends with sub: {new_wd}");

    // Relative read resolves against session cwd, not app process cwd (crate root has no inner.txt).
    assert!(
        !std::path::Path::new("inner.txt").exists(),
        "cwd isolation premise"
    );
    let rd = super::execute_tool_session(
        "read",
        r#"{"file_path":"inner.txt"}"#,
        Some(&new_wd),
        &extra,
        &super::ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some("cd-test"),
            image_route: None,
            goal_authority: super::GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: None,
        },
    )
    .result
    .expect("relative read in new cwd");
    assert!(
        rd.contains("inside sub"),
        "read content from session cwd: {rd}"
    );

    // Skill extra root is readable via read...
    let skill_ref = extra[0].join("ref.md").to_string_lossy().to_string();
    let rs = super::execute_tool_session(
        "read",
        &format!(r#"{{"file_path":"{skill_ref}"}}"#),
        Some(&new_wd),
        &extra,
        &super::ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some("cd-test"),
            image_route: None,
            goal_authority: super::GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: None,
        },
    )
    .result
    .expect("skill root read allowed");
    assert!(rs.contains("skill ref secret"));

    // ...but neither write nor cd is allowed into skill extra root.
    let evil_target = extra[0].join("evil.txt").to_string_lossy().to_string();
    let wr = super::execute_tool_session(
        "write",
        &format!(r#"{{"file_path":"{evil_target}","content":"bad"}}"#),
        Some(&new_wd),
        &extra,
        &super::ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some("cd-test"),
            image_route: None,
            goal_authority: super::GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: None,
        },
    );
    assert!(wr.result.is_err(), "write into skill extra root refused");
    assert!(
        !extra[0].join("evil.txt").exists(),
        "no file written into skill root"
    );

    let cd_out = super::execute_tool_session(
        "working_directory",
        &format!(r#"{{"cd":"{}"}}"#, extra[0].to_string_lossy()),
        Some(&new_wd),
        &extra,
        &super::ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some("cd-test"),
            image_route: None,
            goal_authority: super::GoalAuthority::DirectHuman,
            goal_store: super::shared_goal_store(),
            cancel: None,
        },
    );
    assert!(
        cd_out.new_working_dir.is_none(),
        "cd into skill extra root must not move session cwd"
    );

    let _ = std::fs::remove_dir_all(&base);
}
