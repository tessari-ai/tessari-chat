//! IO adapter tests for `RealMlxProbe` and `ProcessMlxRunner` using local fake executables (offline).

use super::*;
use std::time::Duration;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_real_mlx_probe_parses_local_script_and_missing_file() {
    let dir = std::env::temp_dir().join(format!("mlx-probe-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let script = dir.join("fake-python");
    std::fs::write(&script, "#!/bin/sh\nprintf '3.11|0.32.2|1\\n'\n").expect("write");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    }
    let p = RealMlxProbe.probe(&script).await.expect("probe script");
    assert_eq!(p.mlx_version.as_deref(), Some("0.32.2"));
    assert_eq!(RealMlxProbe.probe(&dir.join("missing")).await, None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_process_mlx_runner_captures_stderr_tail_on_nonzero_exit() {
    let out = ProcessMlxRunner
        .run(
            std::path::Path::new("/bin/sh"),
            &[
                "-c".to_string(),
                "printf 'pip real error detail\n' >&2; exit 3".to_string(),
            ],
            Duration::from_secs(5),
        )
        .await
        .expect("runner returns Ok on non-zero exit");
    assert!(!out.success);
    assert_eq!(out.code, Some(3));
    assert!(out.stderr_tail.contains("pip real error detail"));
}
