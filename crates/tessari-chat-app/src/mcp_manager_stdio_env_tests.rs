//! End-to-end test that McpManager resolves bare stdio command and augments child PATH.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use tessari_chat_infrastructure::mcp::stdio::StdioTimeouts;
use tessari_chat_storage::Storage;
use tessari_chat_types::{McpAuthMode, McpServerDraft, McpTransport};

use crate::mcp_manager::{McpHealthState, McpManager};

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_exec(path: &Path, body: &str) {
    fs::write(path, body).expect("write executable script");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod 755");
    }
}

const MINI_MCP_PY: &str = r#"import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    if mid is None:
        continue
    method = msg.get("method")
    if method == "server/discover":
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "no discover"}})
    elif method == "initialize":
        pv = msg.get("params", {}).get("protocolVersion", "2025-11-25")
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": pv, "capabilities": {"tools": {}}, "serverInfo": {"name": "fake-pw-npx", "version": "1.0"}}})
    elif method == "ping":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "browser_navigate", "inputSchema": {"type": "object"}}]}})
"#;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_mcp_manager_connects_bare_npx_style_command_via_extra_bin_dirs_and_path() {
    let root = std::env::temp_dir().join(format!("mcp-mgr-stdio-env-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("bin")).expect("create temp bin");
    let root = TempDir(root);
    let py_script = root.0.join("fixture.py");
    fs::write(&py_script, MINI_MCP_PY).expect("write fixture py");
    let node_script = root.0.join("bin/npx-pw-unique-node");
    write_exec(
        &node_script,
        &format!(
            "#!/bin/sh\nexec /usr/bin/python3 {} \"$@\"\n",
            py_script.display()
        ),
    );
    let launcher_name = "npx-pw-unique-launcher";
    write_exec(
        &root.0.join("bin").join(launcher_name),
        "#!/bin/sh\nexec npx-pw-unique-node\n",
    );

    let storage = Storage::in_memory().await.expect("in memory storage");
    let rec = storage
        .mcp_servers()
        .create(McpServerDraft {
            name: "pw-npx-hermetic".to_string(),
            transport: McpTransport::Stdio,
            command: Some(launcher_name.to_string()),
            args: Vec::new(),
            enabled: true,
            protocol: "auto".to_string(),
            auth_mode: McpAuthMode::None,
            ..Default::default()
        })
        .await
        .expect("create mcp record");

    let timeouts = StdioTimeouts {
        probe: Duration::from_millis(1_000),
        init: Duration::from_millis(3_000),
        list: Duration::from_millis(2_000),
        call: Duration::from_secs(3),
        close_grace: Duration::from_millis(200),
    };
    let mgr = McpManager::new(storage.mcp_servers())
        .with_timeouts(timeouts)
        .with_extra_bin_dirs(vec![root.0.join("bin")]);
    let h = mgr.healthcheck(&rec.id).await.expect("healthcheck call");
    assert_eq!(
        h.state,
        McpHealthState::Connected,
        "expected Connected via resolved extra bin dir launcher and augmented child PATH; detail={}",
        h.detail
    );
    assert_eq!(h.tool_count, 1);
    mgr.shutdown()
        .await
        .expect("manager shutdown closes child session");
}
