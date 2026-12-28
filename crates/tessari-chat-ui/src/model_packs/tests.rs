//! Tests for the qwen4_fast and Basalt specialized pack catalog.

use super::*;
use crate::model_tabs::format_byte_size;

#[test]
fn qwen4_fast_pack_has_exact_nine_files_and_sizes_in_pack_root() {
    let packs = qwen4_fast_packs();
    assert_eq!(packs.len(), 1, "one verified Metal iq3_xxs pack listed");
    let p = &packs[0];
    assert_eq!(p.repo_id, "chenwainuo/Qwen4-35B-A3B-qwen4_fast");
    assert_eq!(p.dest_subdir, "qwen4-fast/Qwen4-35B-A3B-iq3_xxs");
    assert_eq!(
        p.files.len(),
        9,
        "4 iq3_xxs files + 5 tokenizer-compat files"
    );
    let expected: [(&str, u64); 9] = [
        ("iq3_xxs/qwen4_iq.q4iq", 15_040_642_368),
        ("iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", 11_520_258_240),
        ("iq3_xxs/dflash2_q4.q4iq", 421_546_496),
        ("iq3_xxs/expert_profile_q4ep.bin", 40_964),
        ("tokenizer-compat/chat_template.jinja", 11_897),
        ("tokenizer-compat/merges.txt", 3_600_846),
        ("tokenizer-compat/tokenizer.json", 13_305_274),
        ("tokenizer-compat/tokenizer_config.json", 8_645),
        ("tokenizer-compat/vocab.json", 6_970_804),
    ];
    for (rel, size) in expected {
        assert!(
            p.files
                .iter()
                .any(|f| f.relative_path == rel && f.size_bytes == size),
            "missing or wrong size for {rel} ({size})"
        );
    }
    assert!(!p
        .files
        .iter()
        .any(|f| f.relative_path.contains("cvec.q4iq")));
    assert_eq!(p.total_bytes(), 27_006_385_534);
    let label = format_byte_size(p.total_bytes());
    assert!(label.ends_with("GB"), "GB size label shown: {label}");
}

#[test]
fn basalt_packs_offer_separate_nvfp4_and_mxfp8_single_file_packs() {
    let packs = basalt_packs();
    assert_eq!(
        packs.len(),
        2,
        "NVFP4 and MXFP8 offered separately, not forced together"
    );
    assert_eq!(packs[0].repo_id, "jesdga/Qwen4-35B-A3B-Basalt");
    assert_eq!(packs[0].files.len(), 1);
    assert_eq!(
        packs[0].files[0].relative_path,
        "Qwen4-35B-A3B-NVFP4.basalt"
    );
    assert_eq!(packs[0].files[0].size_bytes, 34_384_266_513);
    assert!(packs[0].dest_subdir.starts_with("basalt/"));

    assert_eq!(packs[1].repo_id, "jesdga/Qwen4-35B-A3B-Basalt");
    assert_eq!(packs[1].files.len(), 1);
    assert_eq!(
        packs[1].files[0].relative_path,
        "Qwen4-35B-A3B-MXFP8.basalt"
    );
    assert_eq!(packs[1].files[0].size_bytes, 61_871_688_510);
    assert!(packs[1].dest_subdir.starts_with("basalt/"));
    assert_ne!(
        packs[0].dest_subdir, packs[1].dest_subdir,
        "variants do not overwrite each other"
    );
    assert_eq!(packs[0].total_bytes(), 34_384_266_513);
}

#[test]
fn pack_download_allowed_blocks_basalt_on_macos_but_allows_q4fast() {
    assert!(pack_download_allowed(false, "macos"));
    assert!(pack_download_allowed(false, "windows"));
    assert!(
        !pack_download_allowed(true, "macos"),
        "never pull 34-62 GB unrunnable Basalt files on macOS"
    );
    assert!(pack_download_allowed(true, "windows"));
    assert!(pack_download_allowed(true, "linux"));
}

#[test]
fn relative_subpath_guard_refuses_traversal_and_absolute_paths() {
    assert!(is_safe_relative_subpath("qwen4-fast/Qwen4-35B-A3B-iq3_xxs"));
    assert!(is_safe_relative_subpath("model.gguf"));
    assert!(!is_safe_relative_subpath(""));
    assert!(!is_safe_relative_subpath("../escape"));
    assert!(!is_safe_relative_subpath("a/../../b"));
    assert!(!is_safe_relative_subpath("/absolute/path"));
    assert!(!is_safe_relative_subpath("./../escape"));
}

#[test]
fn filter_pack_specs_matches_title_and_about_case_insensitively() {
    let all = basalt_packs();
    let hits = filter_pack_specs(&all, "nvfp4");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].pack_id, all[0].pack_id);
    assert_eq!(filter_pack_specs(&all, "zzz-not-present").len(), 0);
    assert_eq!(filter_pack_specs(&all, "  ").len(), all.len());
}

#[test]
fn library_tabs_match_qwen4_fast_and_basalt_models_and_keep_existing_tabs() {
    use crate::model_tabs::{library_tab_matches, ModelTab};
    assert!(library_tab_matches(
        ModelTab::Qwen4Fast,
        "tessari",
        "qwen4_fast",
        None,
        "/models/qwen4-fast/Pack"
    ));
    assert!(!library_tab_matches(
        ModelTab::Qwen4Fast,
        "tessari",
        "Strata",
        None,
        "/models/strata/x"
    ));
    assert!(library_tab_matches(
        ModelTab::Basalt,
        "tessari",
        "Basalt",
        None,
        "/models/basalt/nvfp4/Q.basalt"
    ));
    assert!(library_tab_matches(
        ModelTab::Basalt,
        "tessari",
        "Basalt",
        None,
        "/models/basalt/nvfp4/Q.basalt"
    ));
    assert!(!library_tab_matches(
        ModelTab::Basalt,
        "tessari",
        "MLX",
        None,
        "/models/mlx/folder"
    ));
    assert!(library_tab_matches(
        ModelTab::All,
        "tessari",
        "Basalt",
        None,
        "/m/a.basalt"
    ));
}

#[test]
fn pack_download_steps_preserve_pack_folder_and_every_repo_relative_path() {
    let q = &qwen4_fast_packs()[0];
    let steps = pack_download_steps(q);
    assert_eq!(steps.len(), 9, "9 ordered steps for qwen4_fast pack");
    for ((repo, rel_file, dest), expected_f) in steps.iter().zip(q.files.iter()) {
        assert_eq!(repo, &q.repo_id);
        assert_eq!(rel_file, &expected_f.relative_path);
        assert_eq!(
            dest, &q.dest_subdir,
            "all files go under pack root so iq3_xxs/ and tokenizer-compat/ subdirs are preserved"
        );
    }
    assert_eq!(steps[0].1, "iq3_xxs/qwen4_iq.q4iq");
    assert_eq!(steps[8].1, "tokenizer-compat/vocab.json");

    let b = &basalt_packs()[0];
    let bsteps = pack_download_steps(b);
    assert_eq!(
        bsteps,
        vec![(
            "jesdga/Qwen4-35B-A3B-Basalt".to_string(),
            "Qwen4-35B-A3B-NVFP4.basalt".to_string(),
            b.dest_subdir.clone(),
        )]
    );
}
