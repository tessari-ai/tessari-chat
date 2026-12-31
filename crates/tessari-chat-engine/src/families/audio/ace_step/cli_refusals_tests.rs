//! Rust CLI negative-refusal checks via `std::process::Command` (R-016: allowed in tests).

use std::path::Path;

use sha2::{Digest, Sha256};

use super::verify_cli_tests::{
    assert_metrics_ok, evidence_dir, parse_metrics, run_verify_one, write_oracle_script,
};

fn make_case(dir: &Path, mode: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let sr: u32 = if mode == "wrong_sr" { 24_000 } else { 48_000 };
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let wav_p = dir.join("clip.wav");
    let mut w = hound::WavWriter::create(&wav_p, spec).unwrap();
    for i in 0..(sr as usize * 15) {
        let amp = 0.04 + 0.25 * (i as f64 / (sr as f64 * 15.0));
        let wave = (2.0 * std::f64::consts::PI * 220.0 * (i as f64 / sr as f64)).sin();
        let l: f32 = match mode {
            "silence" => 0.0,
            "buzz" => {
                if i % 100 < 50 {
                    0.2
                } else {
                    -0.2
                }
            }
            "nan" if i == 500 => f32::NAN,
            _ => (amp * wave) as f32,
        };
        w.write_sample(l).unwrap();
        w.write_sample(l * 0.9).unwrap();
    }
    w.finalize().unwrap();
    let mut hex: String = Sha256::digest(std::fs::read(&wav_p).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if mode == "tampered_sha" {
        hex = "0".repeat(64);
    }
    let side = serde_json::json!({
        "sample_rate": sr, "channels": 2, "licence": "apache-2.0",
        "model_attribution": "ACE-Step 1.5 Turbo", "synthetic_media": true, "sha256_wav": hex,
    });
    let side_p = dir.join("clip.json");
    std::fs::write(&side_p, serde_json::to_vec_pretty(&side).unwrap()).unwrap();
    let man = serde_json::json!({"wav_path": wav_p, "sidecar_path": side_p});
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&man).unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "R-016 CLI named refusals via std::process Command on crafted fixtures (no model generation)"]
fn ace_step_verify_cli_named_refusals_via_command() {
    let (py_dir, script) = write_oracle_script();
    let root = crate::weights::test_support::unique_temp_dir("ace_verify_neg");
    let pos_dir = root.join("positive");
    make_case(&pos_dir, "positive");
    let pos = run_verify_one(&script, &pos_dir);
    assert!(
        pos.status.success(),
        "positive control failed: {}",
        String::from_utf8_lossy(&pos.stderr)
    );
    assert_metrics_ok(&parse_metrics(&pos));
    let cases = [
        ("silence", "rms"),
        ("wrong_sr", "sample rate"),
        ("buzz", "envelope"),
        ("tampered_sha", "sha256"),
        ("nan", "non-finite"),
    ];
    let mut records = Vec::new();
    for (mode, keyword) in cases {
        let dir = root.join(mode);
        make_case(&dir, mode);
        let out = run_verify_one(&script, &dir);
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let ok = !out.status.success() && stderr.contains(keyword);
        assert!(
            ok,
            "case {mode} expected '{keyword}' refusal, rc={:?}, stderr={stderr}",
            out.status.code()
        );
        records.push(serde_json::json!({"case": mode, "keyword": keyword, "rc": out.status.code(), "refused": true}));
    }
    let doc = serde_json::json!({"decision": "pass", "via": "Rust std::process::Command", "positive_control_rc": 0, "negatives": records});
    let dst = evidence_dir().join("w006_rust_cli_verify_refusals.json");
    std::fs::write(dst, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    std::fs::remove_dir_all(&py_dir).unwrap();
}
