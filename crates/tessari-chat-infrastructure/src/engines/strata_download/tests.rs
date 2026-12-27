use super::*;
use std::path::Path;

#[test]
fn install_args_use_no_start_yes_jsonl_and_target_models_dir() {
    let args = strata_install_args(
        "qwen4-35b-a3b",
        "Compact",
        Path::new("/tmp/models/strata/qwen4-35b-a3b-compact"),
    );
    assert_eq!(
        args,
        vec![
            "install",
            "--",
            "--family",
            "qwen4-35b-a3b",
            "--model",
            "Compact",
            "--models-dir",
            "/tmp/models/strata/qwen4-35b-a3b-compact",
            "--data-dir",
            "/tmp/models/strata/qwen4-35b-a3b-compact",
            "--yes",
            "--no-start",
            "--output",
            "jsonl",
        ]
    );
    assert!(!args.iter().any(|a| a == "--plan"));
    assert!(args.iter().any(|a| a == "--data-dir"));
}

#[test]
fn download_target_dir_stays_under_effective_root_for_every_entry_case() {
    let root = Path::new("/custom/override-models");
    for (family, model, cid) in [
        ("qwen4-35b-a3b", "Compact", "qwen4-35b-a3b-compact"),
        ("qwen4-35b-a3b", "Compact", ""),
        ("family", "size", "custom/folder"),
    ] {
        let target = super::strata_download_target_dir(root, family, model, cid);
        assert!(
            target.starts_with(root.join("strata")),
            "target must be under <effective>/strata: {target:?}"
        );
        assert!(target.components().count() >= root.components().count() + 2);
        assert!(!target.starts_with("/opt/work"));
        assert!(!target.starts_with("/Applications"));
        let args = super::strata_install_args(family, model, &target);
        let data_idx = args
            .iter()
            .position(|a| a == "--data-dir")
            .expect("--data-dir present");
        assert_eq!(
            args.get(data_idx + 1),
            Some(&target.to_string_lossy().into_owned())
        );
    }
}

#[test]
fn progress_aggregator_sums_distinct_labels_without_double_counting_updates() {
    let mut agg = StrataProgressAggregator::new(500);
    // Before any label, total falls back to expected_total.
    assert_eq!(
        agg.handle_line(r#"{"event":"step","n":5,"title":"download"}"#),
        None
    );
    let u1 = agg.handle_line(
        r#"{"event":"progress","label":"weights","done_bytes":100,"total_bytes":200}"#,
    );
    assert_eq!(
        u1,
        Some(StrataProgressUpdate::Bytes {
            done: 100,
            total: 500
        })
    );
    let u2 =
        agg.handle_line(r#"{"event":"progress","label":"pack","done_bytes":50,"total_bytes":300}"#);
    assert_eq!(
        u2,
        Some(StrataProgressUpdate::Bytes {
            done: 150,
            total: 500
        })
    );
    // Updating label "weights" must REPLACE its 100 with 180, not add 180 more.
    let u3 = agg.handle_line(
        r#"{"event":"progress","label":"weights","done_bytes":180,"total_bytes":200}"#,
    );
    assert_eq!(
        u3,
        Some(StrataProgressUpdate::Bytes {
            done: 230,
            total: 500
        })
    );
    assert_eq!(agg.handle_line("human line without json"), None);
}

#[test]
fn error_and_done_events_map_to_terminal_updates() {
    let mut agg = StrataProgressAggregator::new(0);
    assert_eq!(
        agg.handle_line(r#"{"event":"done","exit_code":0,"run_config":"/tmp/x.json"}"#),
        Some(StrataProgressUpdate::Finished)
    );

    let mut agg_err = StrataProgressAggregator::new(0);
    let ev = agg_err
        .handle_line(r#"{"event":"error","message":"no_space: 10 GB needed","kind":"no_space"}"#);
    assert_eq!(
        ev,
        Some(StrataProgressUpdate::Failed(
            "no_space: 10 GB needed".to_string()
        ))
    );

    let mut agg_bad_done = StrataProgressAggregator::new(0);
    let ev2 = agg_bad_done.handle_line(r#"{"event":"done","exit_code":2}"#);
    assert!(matches!(ev2, Some(StrataProgressUpdate::Failed(_))));
}
