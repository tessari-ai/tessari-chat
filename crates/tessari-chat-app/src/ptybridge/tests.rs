//! Bridge tests proving StorageStore/Infra factory spawns real infra PTY sessions without DB.

use std::time::{Duration, Instant};

use tessari_chat_ui::terminal::port::{TerminalEvent, TerminalFactory};

use super::InfraTerminalFactory;

#[test]
fn pty_bridge_factory_wires_infra_sessions_without_db() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir =
        std::env::temp_dir().join(format!("tessari-bridge-pty-{nanos}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create bridge temp cwd");
    let canon = dir.canonicalize().expect("canonicalize bridge cwd");

    let factory = InfraTerminalFactory;
    let mut sess = factory
        .spawn(&canon, 80, 24)
        .expect("InfraTerminalFactory spawn must create real PTY session");
    sess.write_input(b"echo BRIDGE_PTY_OK_7d2\n")
        .expect("write input through bridge port");

    let deadline = Instant::now() + Duration::from_secs(6);
    let mut acc = String::new();
    while Instant::now() < deadline {
        for ev in sess.drain_events() {
            if let TerminalEvent::Output(b) = ev {
                acc.push_str(&String::from_utf8_lossy(&b));
            }
        }
        let found = acc
            .split('\n')
            .map(|l| l.trim_end_matches('\r').trim())
            .any(|l| l == "BRIDGE_PTY_OK_7d2");
        if found {
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        acc.split('\n')
            .map(|l| l.trim_end_matches('\r').trim())
            .any(|l| l == "BRIDGE_PTY_OK_7d2"),
        "bridge session must deliver standalone command output BRIDGE_PTY_OK_7d2, got:\n{acc}"
    );
    sess.terminate();
    drop(sess);
    let _ = std::fs::remove_dir_all(&dir);
}
