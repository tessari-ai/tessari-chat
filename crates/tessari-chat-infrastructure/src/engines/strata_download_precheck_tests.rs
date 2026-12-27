//! Stream-level tests proving idempotent precheck skips spawning `strata install` only when complete.

use super::*;
use futures::StreamExt;

const INSTALL_OK_SCRIPT: &str = concat!(
    "echo '{\"event\":\"progress\",\"label\":\"w\",\"done_bytes\":5,\"total_bytes\":5}'; ",
    "echo '{\"event\":\"done\",\"exit_code\":0}'"
);

#[cfg(unix)]
fn fake_strata_cli(dir: &Path, plan_json: &str) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).expect("mkdir");
    let marker = dir.join("install-was-spawned.marker");
    let cli = dir.join("fake-strata");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"launch\" ]; then printf '%s\\n' '{}'; exit 0; fi\nif [ \"$1\" = \"install\" ]; then touch '{}'; {}; exit 0; fi\nexit 9\n",
        plan_json.replace('\'', ""),
        marker.to_string_lossy(),
        INSTALL_OK_SCRIPT
    );
    std::fs::write(&cli, script).expect("write fake cli");
    std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    (cli, marker)
}

async fn collect_stream(mut s: StrataDownloadStream) -> Vec<Result<DownloadProgress, String>> {
    let mut out = Vec::new();
    while let Ok(Some(ev)) = tokio::time::timeout(std::time::Duration::from_secs(8), s.next()).await
    {
        out.push(ev);
    }
    out
}

#[cfg(unix)]
#[tokio::test]
async fn idempotent_stream_never_spawns_installer_when_plan_says_complete() {
    let root = std::env::temp_dir().join(format!("w006-skip-stream-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let target = root.join("target-models");
    let plan = format!(
        r#"{{"ok":true,"plan":{{"settings":{{"family":"qwen4-35b-a3b","model":"Compact"}},"model":{{"folder":"{}"}},"download":{{"gb":0,"parts":[],"text":"Nothing to download"}}}}}}"#,
        target.to_string_lossy()
    );
    let (cli, marker) = fake_strata_cli(&root, &plan);
    let args =
        super::super::strata_download::strata_install_args("qwen4-35b-a3b", "Compact", &target);
    let stream = spawn_stream_inner(
        cli,
        args,
        target.clone(),
        100,
        Some(("qwen4-35b-a3b".to_string(), "Compact".to_string())),
    );
    let events = collect_stream(stream).await;
    assert!(
        events.contains(&Ok(DownloadProgress::Finished(target.clone()))),
        "{events:?}"
    );
    assert!(
        !marker.exists(),
        "installer must NOT have been spawned on idempotent hit"
    );
    assert!(
        !target.exists(),
        "target dir must not be created on idempotent hit"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[tokio::test]
async fn positive_control_stream_runs_installer_when_plan_needs_download() {
    let root = std::env::temp_dir().join(format!("w006-run-stream-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let plan = r#"{"ok":true,"plan":{"settings":{"family":"qwen4-35b-a3b","model":"Compact"},"download":{"gb":24.9,"parts":[{"kind":"weights","label":"the model","gb":24.9}],"text":"to download"}}}"#;
    let (cli, marker) = fake_strata_cli(&root, plan);
    let target = root.join("target-models");
    let args =
        super::super::strata_download::strata_install_args("qwen4-35b-a3b", "Compact", &target);
    let stream = spawn_stream_inner(
        cli,
        args,
        target.clone(),
        5,
        Some(("qwen4-35b-a3b".to_string(), "Compact".to_string())),
    );
    let events = collect_stream(stream).await;
    assert!(
        events.contains(&Ok(DownloadProgress::Finished(target.clone()))),
        "{events:?}"
    );
    assert!(
        marker.exists(),
        "installer MUST run when plan says download needed"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[tokio::test]
async fn foreign_folder_complete_plan_does_not_skip_our_download_and_passes_isolated_env() {
    let root = std::env::temp_dir().join(format!("c08-foreign-skip-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("mkdir root");
    let target = root.join("our-target-models");
    let env_log = root.join("env-log.txt");
    let foreign_plan = r#"{"ok":true,"plan":{"settings":{"family":"qwen4-35b-a3b","model":"Compact"},"model":{"folder":"/opt/work/llms/strata/models/foreign"},"download":{"gb":0,"parts":[],"text":"Nothing to download"}}}"#;
    let cli = root.join("fake-strata-env");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"launch\" ]; then printf '%s\\n' '{}'; exit 0; fi\nif [ \"$1\" = \"install\" ]; then printf '%s|%s' \"$STRATA_SETTINGS_FILE\" \"$STRATA_DATA_DIR\" > '{}'; {}; exit 0; fi\nexit 9\n",
        foreign_plan,
        env_log.to_string_lossy(),
        INSTALL_OK_SCRIPT
    );
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(&cli, script).expect("write cli script");
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).expect("chmod cli");
    }
    let args =
        super::super::strata_download::strata_install_args("qwen4-35b-a3b", "Compact", &target);
    let stream = spawn_stream_inner(
        cli,
        args,
        target.clone(),
        5,
        Some(("qwen4-35b-a3b".to_string(), "Compact".to_string())),
    );
    let events = collect_stream(stream).await;
    assert!(
        events.contains(&Ok(DownloadProgress::Finished(target.clone()))),
        "{events:?}"
    );
    let env_text = std::fs::read_to_string(&env_log).expect("installer ran and recorded env");
    let expected_settings = target.join(".strata-data-settings.json");
    assert_eq!(
        env_text,
        format!(
            "{}|{}",
            expected_settings.to_string_lossy(),
            target.to_string_lossy()
        ),
        "install child must get isolated STRATA_SETTINGS_FILE and STRATA_DATA_DIR under our target"
    );
    let _ = std::fs::remove_dir_all(&root);
}
