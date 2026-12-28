//! Subpath URL encoding and destination containment tests for HF downloads.

use std::path::{Path, PathBuf};

use super::{hf_resolve_url, safe_relative_target};

#[test]
fn hf_resolve_url_keeps_subdir_slashes_and_encodes_special_chars() {
    assert_eq!(
        hf_resolve_url("org/repo", "iq3_xxs/qwen4_iq.q4iq").as_deref(),
        Ok("https://huggingface.co/org/repo/resolve/main/iq3_xxs/qwen4_iq.q4iq")
    );
    assert_eq!(
        hf_resolve_url("org/repo", "tokenizer-compat/chat_template.jinja").as_deref(),
        Ok("https://huggingface.co/org/repo/resolve/main/tokenizer-compat/chat_template.jinja")
    );
    assert_eq!(
        hf_resolve_url("org/repo", "sub dir/file name.gguf").as_deref(),
        Ok("https://huggingface.co/org/repo/resolve/main/sub%20dir/file%20name.gguf")
    );
    let bad = hf_resolve_url("org/repo", "../secret.gguf").expect_err("parent dir refused");
    assert!(
        bad.contains("relative") || bad.contains("unsafe"),
        "refusal reason: {bad}"
    );
}

#[test]
fn safe_relative_target_places_nested_file_under_dest_and_refuses_escape() {
    let dest = PathBuf::from("/models/qwen4-fast/Pack");
    assert_eq!(
        safe_relative_target(&dest, "iq3_xxs/qwen4_iq.q4iq"),
        Ok(dest.join("iq3_xxs/qwen4_iq.q4iq"))
    );
    assert_eq!(
        safe_relative_target(&dest, "model.gguf"),
        Ok(dest.join("model.gguf"))
    );
    for bad_rel in [
        "../outside.gguf",
        "iq3_xxs/../../outside.gguf",
        "/etc/passwd",
    ] {
        let res = safe_relative_target(&dest, bad_rel);
        assert!(res.is_err(), "must refuse {bad_rel}");
        let err = res.expect_err("checked err");
        assert!(
            err.contains("relative") || err.contains("unsafe"),
            "reason for {bad_rel}: {err}"
        );
        assert!(Path::new(dest.as_os_str()).is_absolute());
    }
}
