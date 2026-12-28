//! Offline fake StrataInstallIo + tiny synthetic archive builders for engine install tests.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;
use std::sync::Mutex;

use async_trait::async_trait;

use crate::engines::strata_engine::{StrataCmdOut, StrataInstallIo};

#[derive(Default)]
pub(crate) struct FakeInstallIo {
    // bgv-allow(shared-map-lock): test-only fixture map; lock is taken and dropped synchronously before returning, never across .await
    pub(crate) blobs: Mutex<BTreeMap<String, Vec<u8>>>,
    pub(crate) calls: Mutex<Vec<String>>,
    pub(crate) probe_ok: bool,
    pub(crate) probe_after_pip_ok: Option<bool>,
    pub(crate) pip_ran: Mutex<bool>,
    pub(crate) fail_substr: Option<String>,
}

impl FakeInstallIo {
    pub(crate) fn new() -> Self {
        Self {
            blobs: Mutex::new(BTreeMap::new()),
            calls: Mutex::new(Vec::new()),
            probe_ok: false,
            probe_after_pip_ok: None,
            pip_ran: Mutex::new(false),
            fail_substr: None,
        }
    }

    pub(crate) fn with_probe_ok(mut self, ok: bool) -> Self {
        self.probe_ok = ok;
        self
    }

    pub(crate) fn put(&self, url: &str, bytes: Vec<u8>) {
        self.blobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(url.to_string(), bytes);
    }

    pub(crate) fn recorded_calls(&self) -> Vec<String> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[async_trait]
impl StrataInstallIo for FakeInstallIo {
    async fn fetch_to_file(
        &self,
        url: &str,
        dest: &Path,
        max_bytes: u64,
        _timeout_secs: u64,
    ) -> Result<(), String> {
        let bytes = self
            .blobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(url)
            .cloned()
            .ok_or_else(|| format!("fake 404 for {url}"))?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
            return Err(format!("fake download exceeded cap {max_bytes}"));
        }
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("fake mkdir: {e}"))?;
        }
        tokio::fs::write(dest, &bytes)
            .await
            .map_err(|e| format!("fake write {}: {e}", dest.display()))?;
        Ok(())
    }

    async fn run_program(
        &self,
        program: &Path,
        args: &[String],
        _extra_env: &BTreeMap<String, String>,
        _timeout_secs: u64,
    ) -> Result<StrataCmdOut, String> {
        let joined = format!("{} {}", program.display(), args.join(" "));
        self.calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(joined.clone());
        if let Some(bad) = &self.fail_substr {
            if joined.contains(bad.as_str()) {
                return Ok(StrataCmdOut {
                    success: false,
                    stderr_tail: format!("injected failure matching {bad}"),
                });
            }
        }
        let is_probe = args.first().map(|s| s.as_str()) == Some("-c");
        let is_pip = args.get(1).map(|s| s.as_str()) == Some("pip")
            || args.get(1).map(|s| s.as_str()) == Some("install");
        let success = if is_probe {
            let pip_done = self.pip_ran.lock().map(|g| *g).unwrap_or(false);
            if pip_done {
                self.probe_after_pip_ok.unwrap_or(true)
            } else {
                self.probe_ok
            }
        } else {
            if is_pip {
                if let Ok(mut g) = self.pip_ran.lock() {
                    *g = true;
                }
            }
            true
        };
        Ok(StrataCmdOut {
            success,
            stderr_tail: String::new(),
        })
    }
}

pub(crate) fn build_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut builder = tar::Builder::new(Vec::new());
    for (name, body) in entries {
        let mut header = tar::Header::new_gnu();
        header.set_size(u64::try_from(body.len()).unwrap_or(0));
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, name, &body[..])
            .unwrap_or_else(|e| panic!("tar append {name}: {e}"));
    }
    let raw = builder
        .into_inner()
        .unwrap_or_else(|e| panic!("tar finish: {e}"));
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut gz, &raw).unwrap_or_else(|e| panic!("gz write: {e}"));
    gz.finish().unwrap_or_else(|e| panic!("gz finish: {e}"))
}

pub(crate) fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let cursor = Cursor::new(Vec::new());
    let mut writer = zip::ZipWriter::new(cursor);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .unix_permissions(0o755);
    for (name, body) in entries {
        writer
            .start_file(*name, opts)
            .unwrap_or_else(|e| panic!("zip start {name}: {e}"));
        std::io::Write::write_all(&mut writer, body)
            .unwrap_or_else(|e| panic!("zip write {name}: {e}"));
    }
    let done = writer
        .finish()
        .unwrap_or_else(|e| panic!("zip finish: {e}"));
    done.into_inner()
}
