//! Mechanical crate-structure, dependency-isolation and purity guards (run in CI and every wave).

use std::fs;
use std::path::{Path, PathBuf};

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn collect_dirs(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.push(path.clone());
                collect_dirs(&path, out);
            }
        }
    }
}

/// Strip `#[cfg(test)] mod tests { ... }` / `mod ..._tests { ... }` blocks roughly by skipping
/// indented lines inside test-only source files handled separately (tests excluded by filename).
fn production_source_lines(path: &Path, content: &str) -> Vec<(usize, String)> {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with("_tests.rs") || name == "tests.rs" {
        return Vec::new();
    }
    // Lines inside `#[cfg(test)]` inline modules are skipped by brace-depth tracking.
    let mut skip_depth: Option<i32> = None;
    let mut depth: i32 = 0;
    let mut out = Vec::new();
    for (idx, raw) in content.lines().enumerate() {
        let trimmed = raw.trim_start();
        if skip_depth.is_some() {
            for ch in raw.chars() {
                if ch == '{' {
                    depth += 1;
                } else if ch == '}' {
                    depth -= 1;
                    if skip_depth == Some(depth) {
                        skip_depth = None;
                    }
                }
            }
            continue;
        }
        if trimmed.starts_with("#[cfg(test)]") {
            continue;
        }
        out.push((idx + 1, raw.to_string()));
        for ch in raw.chars() {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
            }
        }
    }
    out
}

#[test]
fn cargo_manifest_has_zero_sibling_tessari_chat_deps_and_declared_features() {
    let manifest = include_str!("../Cargo.toml");
    for line in manifest.lines() {
        let t = line.trim();
        assert!(
            !t.starts_with("tessari-chat-"),
            "engine crate must not depend on sibling tessari-chat crates: {t}"
        );
    }
    assert!(
        manifest.contains("[features]"),
        "modality cargo features declared"
    );
    assert!(manifest.contains("default = [\"image\", \"video\", \"audio\"]"));
}

#[test]
fn lib_rs_is_thin_facade_without_type_or_fn_items() {
    let lib = include_str!("lib.rs");
    for (idx, raw) in lib.lines().enumerate() {
        let t = raw.trim_start();
        for banned in [
            "fn ",
            "pub fn ",
            "struct ",
            "pub struct ",
            "enum ",
            "pub enum ",
            "impl ",
            "trait ",
            "pub trait ",
        ] {
            assert!(
                !t.starts_with(banned),
                "lib.rs line {} has item `{banned}`: {t}",
                idx + 1
            );
        }
        assert!(!t.contains("::*"), "lib.rs must not use glob re-exports");
    }
}

#[test]
fn no_layer_directories_or_markdown_files_under_src() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let banned = [
        "model",
        "models",
        "service",
        "services",
        "entity",
        "entities",
        "repository",
        "repositories",
    ];
    let mut dirs = Vec::new();
    collect_dirs(&src_dir, &mut dirs);
    for d in dirs {
        if let Some(name) = d.file_name().and_then(|s| s.to_str()) {
            assert!(
                !banned.contains(&name),
                "layer directory `{name}` forbidden by structure canon"
            );
        }
        let md = d.join("README.md");
        assert!(!md.exists(), "no .md files inside crates/");
    }
}

fn is_container_prod_rel(rel: &Path) -> bool {
    rel.starts_with("media_io/container")
}

fn fixed_cmd_re() -> regex::Regex {
    regex::Regex::new(r"Command::new\((?:FFMPEG_BIN|FFPROBE_BIN)\)").expect("valid fixed cmd regex")
}

fn container_policy_violations(
    rel: &Path,
    prod_lines: &[(usize, String)],
    is_container: bool,
    re: &regex::Regex,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut total_cmd = 0usize;
    let mut fixed_cmd = 0usize;
    for (lineno, line) in prod_lines {
        if line.trim_start().starts_with("//") {
            continue;
        }
        if !is_container {
            for tok in ["std::process", "tokio::process"] {
                if line.contains(tok) {
                    out.push(format!("{lineno}: process `{tok}` outside container"));
                }
            }
            continue;
        }
        total_cmd += line.matches("Command::new(").count();
        fixed_cmd += re.find_iter(line).count();
        for tok in [r#""sh""#, r#""bash""#, r#""-c""#, r#""cmd""#] {
            if line.contains(tok) {
                out.push(format!("{lineno}: shell token {tok}"));
            }
        }
    }
    if is_container && total_cmd != fixed_cmd {
        out.push(format!(
            "{rel:?}: Command::new {total_cmd} != fixed {fixed_cmd}"
        ));
    }
    out
}

#[test]
fn no_comfyui_python_or_ml_subprocess_references_in_engine_sources() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_dir, &mut files);
    assert!(files.len() >= 10, "scanner actually found source files");
    let banned_tokens = [
        "127.0.0.1:8188",
        "sd-server",
        "audiocpp_server",
        "\"/prompt\"",
        "python3",
        "tts_cli.py",
    ];
    let process_tokens = ["std::process", "tokio::process"];
    for f in files {
        let content = fs::read_to_string(&f).expect("read rs source");
        let rel = f.strip_prefix(&src_dir).unwrap_or(&f);
        let in_container = is_container_prod_rel(rel);
        for (lineno, line) in production_source_lines(&f, &content) {
            if line.trim_start().starts_with("//") {
                continue;
            }
            for tok in banned_tokens {
                assert!(!line.contains(tok), "{}:{lineno} has `{tok}`", f.display());
            }
            if !in_container {
                for tok in process_tokens {
                    assert!(
                        !line.contains(tok),
                        "{}:{lineno} process `{tok}` outside container",
                        f.display()
                    );
                }
            }
        }
    }
}

#[test]
fn crate_invariants_container_argv_policy_companion() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_dir, &mut files);
    let re = fixed_cmd_re();
    let mut container_prod_files = 0usize;
    let mut fixed_binary_calls = 0usize;
    let mut violations = Vec::new();
    for f in files {
        let content = fs::read_to_string(&f).expect("read rs source");
        let prod_lines = production_source_lines(&f, &content);
        if prod_lines.is_empty() {
            continue;
        }
        let rel = f.strip_prefix(&src_dir).expect("strip src prefix");
        let in_container = is_container_prod_rel(rel);
        if in_container {
            container_prod_files += 1;
            fixed_binary_calls += prod_lines
                .iter()
                .map(|(_, l)| re.find_iter(l).count())
                .sum::<usize>();
        }
        violations.extend(container_policy_violations(
            rel,
            &prod_lines,
            in_container,
            &re,
        ));
    }
    assert!(
        container_prod_files >= 7,
        "found {container_prod_files} container prod files"
    );
    assert!(
        fixed_binary_calls >= 2,
        "fixed binary calls = {fixed_binary_calls}"
    );
    assert!(violations.is_empty(), "violations: {violations:#?}");

    let p_out = Path::new("families/video/evil.rs");
    let p_in = Path::new("media_io/container/argv.rs");
    let bad_cases = [
        (false, "let _ = std::process::id();"),
        (false, "use tokio::process::Command;"),
        (true, "let _ = Command::new(\"sh\");"),
        (true, "let _ = Command::new(FFMPEG_BIN); let _ = \"-c\";"),
        (true, "let _ = \"bash\";"),
        (true, "let _ = \"cmd\";"),
        (true, "let _ = \"sh\";"),
        (true, "let _ = Command::new(\"/usr/bin/env\");"),
    ];
    for (in_c, snippet) in bad_cases {
        let path = if in_c { p_in } else { p_out };
        let lines = vec![(1usize, snippet.to_string())];
        assert!(
            !container_policy_violations(path, &lines, in_c, &re).is_empty(),
            "must catch: {snippet}"
        );
    }
    let good_in = vec![(
        1usize,
        "let mut c = Command::new(FFMPEG_BIN); c.args([\"-c:v\"]);".to_string(),
    )];
    assert!(container_policy_violations(p_in, &good_in, true, &re).is_empty());
    let good_out = vec![(1usize, "let t = candle_core::Tensor;".to_string())];
    assert!(container_policy_violations(p_out, &good_out, false, &re).is_empty());
}
