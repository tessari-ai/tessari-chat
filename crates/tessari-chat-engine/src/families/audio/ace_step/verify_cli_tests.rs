//! Rust-native CLI smoke verification via `std::process::Command` (R-016: allowed in tests).

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Metrics {
    pub(super) channels: u32,
    pub(super) sr: u32,
    pub(super) duration_s: f64,
    pub(super) rms: f64,
    pub(super) peak: f64,
    pub(super) non_clip_ratio: f64,
    pub(super) envelope: f64,
}

fn python_bin() -> PathBuf {
    let fixed = PathBuf::from("/opt/homebrew/bin/python3.12");
    if fixed.is_file() {
        fixed
    } else {
        PathBuf::from("python3.12")
    }
}

pub(super) fn write_oracle_script() -> (PathBuf, PathBuf) {
    let dir = crate::weights::test_support::unique_temp_dir("ace_verify_cli_py");
    let script = dir.join("oracle.py");
    std::fs::write(&script, ORACLE_PY).unwrap();
    (dir, script)
}

pub(super) fn run_verify_one(script: &Path, case_dir: &Path) -> Output {
    Command::new(python_bin())
        .arg(script)
        .arg(OsStr::new("--verify-one"))
        .arg(case_dir)
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

pub(super) fn parse_metrics(out: &Output) -> Metrics {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("ORACLE_RESULT "));
    assert!(line.is_some(), "missing ORACLE_RESULT in {stdout}");
    serde_json::from_str(line.unwrap()).unwrap()
}

pub(super) fn evidence_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence")
}

pub(super) fn assert_metrics_ok(m: &Metrics) {
    assert_eq!((m.channels, m.sr), (2, 48_000));
    assert!((m.duration_s - 15.0).abs() / 15.0 <= 0.15);
    assert!(m.rms > 0.005 && m.peak > 0.01 && m.peak <= 1.5, "{m:?}");
    assert!(m.non_clip_ratio >= 0.98 && m.envelope > 1.3, "{m:?}");
}

#[test]
#[ignore = "R-016 CLI external verifier on existing ACE-Step smoke WAVs (no model generation)"]
fn ace_step_verify_cli_live_smokes_via_command() {
    let (py_dir, script) = write_oracle_script();
    let smokes = evidence_dir().join("smokes/ace_step");
    let mut out_map = serde_json::Map::new();
    for label in ["en_synthpop", "ru_ballad"] {
        let out = run_verify_one(&script, &smokes.join(label));
        assert!(
            out.status.success(),
            "{label} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let m = parse_metrics(&out);
        assert_metrics_ok(&m);
        out_map.insert(label.to_string(), serde_json::to_value(&m).unwrap());
    }
    std::fs::remove_dir_all(&py_dir).unwrap();
    let doc = serde_json::json!({"decision": "pass", "via": "Rust std::process::Command", "clips": out_map});
    let dst = evidence_dir().join("w006_rust_cli_verify_smokes.json");
    std::fs::write(dst, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
}

#[test]
#[ignore = "R-016 child test binary discovery via std::process Command (no model generation)"]
fn ace_step_verify_cli_child_test_binary_via_command() {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--list", "--ignored", "--color", "never"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("ace_step_smoke_en_synthpop: test"));
    assert!(s.contains("ace_step_verify_cli_live_smokes_via_command: test"));
}

fn run_smoke_child_then_verify(full_test_name: &str, label: &str) {
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            full_test_name,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
            "--color",
            "never",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "child stdout: {}",
        String::from_utf8_lossy(&child.stdout)
    );
    assert!(String::from_utf8_lossy(&child.stdout).contains("test result: ok. 1 passed; 0 failed;"));
    let (py_dir, script) = write_oracle_script();
    let out = run_verify_one(&script, &evidence_dir().join("smokes/ace_step").join(label));
    std::fs::remove_dir_all(&py_dir).unwrap();
    assert!(
        out.status.success(),
        "verifier stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_metrics_ok(&parse_metrics(&out));
}

#[test]
#[ignore = "R-016 explicit EN generation in child process + Command verifier (~100s)"]
fn ace_step_cli_run_en_smoke_generate_and_verify() {
    run_smoke_child_then_verify(
        "families::audio::ace_step::smoke_tests::ace_step_smoke_en_synthpop",
        "en_synthpop",
    );
}

#[test]
#[ignore = "R-016 explicit RU generation in child process + Command verifier (~100s)"]
fn ace_step_cli_run_ru_smoke_generate_and_verify() {
    run_smoke_child_then_verify(
        "families::audio::ace_step::smoke_tests::ace_step_smoke_ru_ballad",
        "ru_ballad",
    );
}

const ORACLE_PY: &str = r#"import hashlib, json, math, struct, sys
from pathlib import Path

class Refused(Exception):
    pass

def read_wav(p):
    b = p.read_bytes()
    if len(b) < 12 or b[:4] != b"RIFF" or b[8:12] != b"WAVE": raise Refused("not a RIFF/WAVE file")
    pos, tag, ch, sr, bits, raw = 12, None, None, None, None, None
    while pos + 8 <= len(b):
        cid, sz = b[pos:pos+4], struct.unpack("<I", b[pos+4:pos+8])[0]
        end = pos + 8 + sz
        if end > len(b): raise Refused("truncated RIFF chunk")
        body = b[pos+8:end]
        if cid == b"fmt ":
            if sz < 16: raise Refused("fmt too short")
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 65534:
                if sz < 40 or struct.unpack("<H", body[16:18])[0] < 22 or struct.unpack("<H", body[24:26])[0] != 3:
                    raise Refused("extensible SubFormat is not IEEE float")
                tag = 3
        elif cid == b"data": raw = body
        pos = end + (sz % 2)
    if tag is None or ch is None or sr is None or raw is None or ch <= 0 or sr <= 0: raise Refused("bad header")
    if tag == 3 and bits == 32 and len(raw) % 4 == 0:
        vals = list(struct.unpack("<" + "f" * (len(raw)//4), raw))
    elif tag == 1 and bits == 16 and len(raw) % 2 == 0:
        vals = [v / 32768.0 for v in struct.unpack("<" + "h" * (len(raw)//2), raw)]
    else: raise Refused(f"unsupported wav encoding tag={tag} bits={bits}")
    return vals, ch, sr

def envelope(vals, ch, sr):
    left, right = vals[0::2], vals[1::2]
    frames = min(len(left), len(right))
    wins = []
    for f0 in range(0, frames - sr + 1, sr):
        s = sum(0.5 * (left[i]*left[i] + right[i]*right[i]) for i in range(f0, f0 + sr))
        wins.append(math.sqrt(s / sr))
    if not wins: return 0.0
    wins.sort()
    m = len(wins)
    med = wins[m//2] if m % 2 else 0.5 * (wins[m//2 - 1] + wins[m//2])
    return wins[-1] / med if med > 1e-12 else 0.0

def verify_one(d):
    mp = d / "manifest.json"
    if not mp.is_file(): raise Refused("missing manifest.json")
    man = json.loads(mp.read_text(encoding="utf-8"))
    wp, sp = Path(man["wav_path"]), Path(man["sidecar_path"])
    wp, sp = (wp if wp.is_absolute() else d / wp), (sp if sp.is_absolute() else d / sp)
    if not wp.is_file() or not sp.is_file(): raise Refused("WAV or sidecar missing")
    side = json.loads(sp.read_text(encoding="utf-8"))
    if not side.get("licence") or not side.get("model_attribution") or side.get("synthetic_media") is not True:
        raise Refused("sidecar attribution/licence/synthetic_media invalid")
    sha = hashlib.sha256(wp.read_bytes()).hexdigest()
    if side.get("sha256_wav") != sha: raise Refused("sidecar sha256_wav does not match actual WAV sha256")
    vals, ch, sr = read_wav(wp)
    if any(not math.isfinite(v) for v in vals): raise Refused("non-finite (NaN/Inf) sample in WAV")
    if side.get("channels") != ch or ch != 2: raise Refused(f"unexpected channel count {ch}")
    if side.get("sample_rate") != sr or sr != 48000: raise Refused(f"unexpected sample rate {sr} (expected 48000)")
    dur = (len(vals) // ch) / sr
    rms = math.sqrt(sum(v*v for v in vals) / len(vals)) if vals else 0.0
    peak = max((abs(v) for v in vals), default=0.0)
    nc = sum(1 for v in vals if abs(v) < 0.99) / len(vals) if vals else 0.0
    env = envelope(vals, ch, sr)
    if rms <= 0.005: raise Refused(f"rms {rms} <= 0.005")
    if not (0.01 < peak <= 1.5): raise Refused(f"peak {peak} out of range")
    if nc < 0.98: raise Refused(f"non_clip_ratio {nc} < 0.98")
    if env <= 1.3: raise Refused(f"envelope {env} <= 1.3")
    if abs(dur - 15.0) / 15.0 > 0.15: raise Refused(f"duration {dur} outside 15%")
    return {"channels": ch, "sr": sr, "duration_s": dur, "rms": rms, "peak": peak, "non_clip_ratio": nc, "envelope": env}

if __name__ == "__main__":
    try:
        a = sys.argv[1:]
        if len(a) != 2 or a[0] != "--verify-one": raise Refused("usage: oracle.py --verify-one <dir>")
        print("ORACLE_RESULT " + json.dumps(verify_one(Path(a[1]))))
    except Refused as e:
        print(f"VERIF_ERROR: {e}", file=sys.stderr)
        sys.exit(1)
"#;
