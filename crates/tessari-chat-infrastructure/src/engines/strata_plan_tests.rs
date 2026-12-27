use super::{
    parse_strata_launch_plan, parse_strata_scan_json, precheck_already_downloaded,
    scan_summary_already_complete, strata_launch_plan_args, strata_scan_args,
};
use std::path::{Path, PathBuf};

const PLAN_COMPLETE: &str = r#"{"schema_version":1,"ok":true,"plan":{"profile":"launch-compact-128k","settings":{"family":"qwen4-35b-a3b","model":"Compact"},"warnings":[],"model":{"title":"Qwen Qwen4-35B-A3B Compact","family":"qwen4-35b-a3b","model":"Compact","model_gb":0.0,"own_files":false,"folder":"/opt/work/llms/strata/models/qwen4-35b-a3b"},"download":{"gb":0,"parts":[],"engine_missing":false,"engine_usable":true,"own_files":false,"text":"Nothing to download: the model is already on this computer."}}}"#;

const PLAN_BALANCED_NEEDS: &str = r#"{"schema_version":1,"ok":true,"plan":{"settings":{"family":"qwen4-35b-a3b","model":"Balanced"},"model":{"family":"qwen4-35b-a3b","model":"Balanced","folder":"/tmp/strata/models"},"download":{"gb":24.9,"parts":[{"kind":"weights","label":"the model","gb":24.9}],"engine_missing":false,"text":"About 24.9 GB to download: the model (24.9 GB)."}}}"#;

const SCAN_COMPLETE: &str = r#"{"schema_version":1,"ok":true,"writes_nothing":true,"files":[{"name":"a.strata","role":"model"},{"name":"mtp.strata","role":"mtp"},{"name":"ple.gguf","role":"ple"},{"name":"vis.strata","role":"vision"}],"builds":[{"family":"qwen4-35b-a3b","model":"Compact","state":"complete","can_start":true,"missing":[],"optional_missing":[{"name":"Loop.safetensors","bytes":147,"role":"loop"}]}]}"#;

const SCAN_PARTIAL: &str = r#"{"schema_version":1,"ok":true,"writes_nothing":true,"files":[{"name":"a.strata","role":"model"}],"builds":[{"family":"qwen4-35b-a3b","model":"Compact","state":"partial","can_start":false,"missing":[{"name":"PLE.gguf","bytes":1000,"role":"ple","optional":false},{"name":"MTP.strata","bytes":250,"role":"mtp","optional":false},{"name":"Loop.safetensors","bytes":99999,"role":"loop","optional":true}],"optional_missing":[{"name":"Loop.safetensors","bytes":99999,"role":"loop"}]}]}"#;

#[test]
fn plan_and_scan_args_are_exact_read_only_vectors() {
    assert_eq!(
        strata_launch_plan_args("qwen4-35b-a3b", "Compact"),
        vec![
            "launch",
            "--plan",
            "--family",
            "qwen4-35b-a3b",
            "--model",
            "Compact",
            "--output",
            "json",
        ]
    );
    assert_eq!(
        strata_scan_args(Path::new("/tmp/my models")),
        vec!["scan", "/tmp/my models", "--output", "json"]
    );
    let la = strata_launch_plan_args("f", "m");
    assert!(!la
        .iter()
        .any(|a| a == "--yes" || a == "--setup" || a == "--no-start"));
}

#[test]
fn launch_plan_parser_handles_complete_partial_and_refusals() {
    let c = parse_strata_launch_plan(PLAN_COMPLETE).expect("complete plan parses");
    assert!(!c.needs_download);
    assert_eq!(c.download_gb, 0.0);
    assert!(c.parts.is_empty());
    assert!(c.text.contains("Nothing to download"));
    assert_eq!(c.family, "qwen4-35b-a3b");
    assert_eq!(c.model, "Compact");
    assert_eq!(
        c.model_folder.as_deref(),
        Some("/opt/work/llms/strata/models/qwen4-35b-a3b")
    );

    let p = parse_strata_launch_plan(PLAN_BALANCED_NEEDS).expect("needs plan parses");
    assert!(p.needs_download);
    assert_eq!(p.download_gb, 24.9);
    assert_eq!(p.parts.len(), 1);
    assert_eq!(p.parts[0].kind, "weights");
    assert_eq!(p.parts[0].label, "the model");

    // Boundary: non-empty parts must force needs_download even if gb is reported 0 (absorber guard).
    let zero_gb_with_parts =
        PLAN_BALANCED_NEEDS.replace("\"gb\":24.9,\"parts\"", "\"gb\":0,\"parts\"");
    let zp = parse_strata_launch_plan(&zero_gb_with_parts).expect("zero gb with parts parses");
    assert!(zp.needs_download);

    assert!(parse_strata_launch_plan(r#"{"ok":false,"error":"bad"}"#).is_err());
    assert!(parse_strata_launch_plan("not json").is_err());
}

#[test]
fn scan_parser_and_complete_predicate_sum_only_non_optional() {
    let c = parse_strata_scan_json(SCAN_COMPLETE).expect("complete scan parses");
    assert!(c.ok && c.writes_nothing);
    assert_eq!(c.builds_total, 1);
    assert_eq!(c.builds_complete, 1);
    assert!(c.missing_required_files.is_empty());
    assert_eq!(c.optional_missing_count, 1);
    for r in ["model", "mtp", "ple", "vision"] {
        assert!(c.found_roles.iter().any(|x| x == r), "missing role {r}");
    }
    assert!(scan_summary_already_complete(&c));

    let p = parse_strata_scan_json(SCAN_PARTIAL).expect("partial scan parses");
    assert!(!scan_summary_already_complete(&p));
    assert_eq!(
        p.missing_required_files,
        vec!["PLE.gguf".to_string(), "MTP.strata".to_string()]
    );
    assert_eq!(p.missing_required_bytes, 1250);
    assert_eq!(p.optional_missing_count, 1);

    let mut not_ok = c.clone();
    not_ok.ok = false;
    assert!(!scan_summary_already_complete(&not_ok));
    let empty_builds =
        parse_strata_scan_json(r#"{"ok":true,"writes_nothing":true,"builds":[],"files":[]}"#)
            .expect("empty builds");
    assert!(!scan_summary_already_complete(&empty_builds));
}

#[cfg(unix)]
fn write_fake_cli(dir: &Path, name: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).expect("mkdir fake cli");
    let p = dir.join(name);
    std::fs::write(&p, script).expect("write script");
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    p
}

#[cfg(unix)]
#[tokio::test]
async fn precheck_skips_only_when_plan_or_offline_scan_says_complete() {
    let root = std::env::temp_dir().join(format!("w006-precheck-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("root dir");

    let c1 = root.join("c1");
    let cli1 = write_fake_cli(
        &root,
        "cli1.sh",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"launch\" ]; then printf '%s\\n' '{}'; exit 0; fi\nexit 9\n",
            PLAN_COMPLETE.replace('\'', "")
        ),
    );
    let missing_target = root.join("nonexistent-target");
    assert!(
        !precheck_already_downloaded(&cli1, "qwen4-35b-a3b", "Compact", &missing_target).await,
        "plan reporting model complete ONLY in a foreign folder must NOT skip our target download"
    );
    assert!(
        !missing_target.exists(),
        "precheck must not create target folder"
    );

    let local_plan = PLAN_COMPLETE.replace(
        "/opt/work/llms/strata/models/qwen4-35b-a3b",
        &missing_target.to_string_lossy(),
    );
    let cli1_local = write_fake_cli(
        &root,
        "cli1-local.sh",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"launch\" ]; then printf '%s\\n' '{}'; exit 0; fi\nexit 9\n",
            local_plan.replace('\'', "")
        ),
    );
    assert!(
        precheck_already_downloaded(&cli1_local, "qwen4-35b-a3b", "Compact", &missing_target).await,
        "model already in our target folder per plan is idempotent without creating folders"
    );

    let cli2 = write_fake_cli(
        &root,
        "cli2.sh",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"launch\" ]; then printf '%s\\n' '{}'; exit 0; fi\nexit 9\n",
            PLAN_BALANCED_NEEDS
        ),
    );
    assert!(!precheck_already_downloaded(&cli2, "qwen4-35b-a3b", "Balanced", &c1).await);

    // Offline fallback: launch fails, scan on existing folder returns complete scan -> true.
    let existing_folder = root.join("existing-model");
    std::fs::create_dir_all(&existing_folder).expect("existing folder");
    let cli3 = write_fake_cli(&root, "cli3.sh", &format!(
        "#!/bin/sh\nif [ \"$1\" = \"launch\" ]; then exit 3; fi\nif [ \"$1\" = \"scan\" ]; then printf '%s\\n' '{}'; exit 0; fi\nexit 9\n",
        SCAN_COMPLETE
    ));
    assert!(precheck_already_downloaded(&cli3, "f", "m", &existing_folder).await);
    // Fallback must not fire on a nonexistent folder even if a script would claim complete.
    assert!(!precheck_already_downloaded(&cli3, "f", "m", &root.join("absent-folder")).await);

    let cli4 = write_fake_cli(&root, "cli4.sh", &format!(
        "#!/bin/sh\nif [ \"$1\" = \"launch\" ]; then exit 3; fi\nif [ \"$1\" = \"scan\" ]; then printf '%s\\n' '{}'; exit 0; fi\nexit 9\n",
        SCAN_PARTIAL
    ));
    assert!(!precheck_already_downloaded(&cli4, "f", "m", &existing_folder).await);

    std::fs::remove_dir_all(&root).ok();
}
