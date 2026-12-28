//! Unit and fake-backend tests for the abstract downloader.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::test_server::{collect_stream, start_loop_server, temp_root};
use super::{is_complete_regular_file, DownloadBackend, DownloadItem, DownloadSource, Downloader};
use crate::hf::{
    download_stream_from_items, error_download_stream, DownloadProgress, DownloadStream,
};

#[test]
fn test_is_complete_regular_file_exact_size_only_and_never_symlink() {
    let root = temp_root("pure");
    std::fs::create_dir_all(&root).expect("mkdir root");
    let p = root.join("a.bin");
    std::fs::write(&p, vec![1_u8; 128]).expect("write");
    assert!(is_complete_regular_file(&p, 128));
    assert!(!is_complete_regular_file(&p, 127));
    assert!(!is_complete_regular_file(&p, 129));
    assert!(!is_complete_regular_file(&p, 0));
    assert!(!is_complete_regular_file(&root.join("missing.bin"), 128));
    assert!(!is_complete_regular_file(&root, 128));

    #[cfg(unix)]
    {
        let link = root.join("link.bin");
        std::os::unix::fs::symlink(&p, &link).expect("symlink");
        assert!(
            !is_complete_regular_file(&link, 128),
            "symlink never accepted"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn test_pack_rejects_traversal_before_any_network() {
    let server = start_loop_server(BTreeMap::new(), None).await;
    let dest = temp_root("traversal");
    std::fs::create_dir_all(&dest).expect("mkdir");
    let items = vec![DownloadItem {
        source: DownloadSource::Http {
            url: format!("{}/a", server.base_url),
        },
        relative_path: "../escape.bin".to_string(),
        size_bytes: 100,
    }];
    let dl = Downloader::native();
    let events = collect_stream(dl.download_pack(items, dest.clone())).await;
    assert!(
        events.iter().any(Result::is_err),
        "traversal yields Err: {events:?}"
    );
    assert!(!events
        .iter()
        .any(|e| matches!(e, Ok(DownloadProgress::Finished(_)))));
    assert_eq!(server.reqs.lock().map(|g| g.len()).unwrap_or(usize::MAX), 0);

    let s2 = dl.download_file(
        &DownloadSource::Http {
            url: format!("{}/b", server.base_url),
        },
        "../../escape2.bin",
        &dest,
    );
    let ev2 = collect_stream(s2).await;
    assert!(ev2.iter().any(Result::is_err));
    assert_eq!(server.reqs.lock().map(|g| g.len()).unwrap_or(usize::MAX), 0);
    let _ = std::fs::remove_dir_all(&dest);
}

struct ScriptedBackend {
    opened: Mutex<Vec<String>>,
    fail_on: Option<String>,
}

impl DownloadBackend for ScriptedBackend {
    fn open(&self, source: &DownloadSource, dest: PathBuf) -> DownloadStream {
        let label = match source {
            DownloadSource::Http { url } => url.clone(),
            DownloadSource::HuggingFace { repo, path } => format!("{repo}:{path}"),
        };
        if let Ok(mut g) = self.opened.lock() {
            g.push(label.clone());
        }
        let _ = dest;
        if self.fail_on.as_deref() == Some(label.as_str()) {
            return error_download_stream("scripted backend failure".to_string());
        }
        download_stream_from_items(vec![
            Ok(DownloadProgress::Total(100)),
            Ok(DownloadProgress::Bytes(50)),
            Ok(DownloadProgress::Bytes(100)),
            Ok(DownloadProgress::Finished(label.into())),
        ])
    }
}

#[tokio::test]
async fn test_fake_backend_drives_hf_and_http_sources_and_surfaces_item_failure() {
    let backend = Arc::new(ScriptedBackend {
        opened: Mutex::new(Vec::new()),
        fail_on: None,
    });
    let dl = Downloader::new(backend.clone());
    let dest = temp_root("fake");
    let items = vec![
        DownloadItem {
            source: DownloadSource::HuggingFace {
                repo: "org/m".to_string(),
                path: "a.bin".to_string(),
            },
            relative_path: "sub/a.bin".to_string(),
            size_bytes: 100,
        },
        DownloadItem {
            source: DownloadSource::Http {
                url: "http://example.invalid/b.bin".to_string(),
            },
            relative_path: "b.bin".to_string(),
            size_bytes: 100,
        },
    ];
    let ev = collect_stream(dl.download_pack(items, dest.clone())).await;
    assert!(ev
        .iter()
        .any(|e| matches!(e, Ok(DownloadProgress::Finished(_)))));
    assert_eq!(backend.opened.lock().map(|g| g.len()).unwrap_or(0), 2);
    assert!(backend
        .opened
        .lock()
        .map(|g| g.contains(&"org/m:a.bin".to_string()))
        .unwrap_or(false));

    let backend2 = Arc::new(ScriptedBackend {
        opened: Mutex::new(Vec::new()),
        fail_on: Some("http://example.invalid/b.bin".to_string()),
    });
    let dl2 = Downloader::new(backend2);
    let items2 = vec![
        DownloadItem {
            source: DownloadSource::Http {
                url: "http://example.invalid/a.bin".to_string(),
            },
            relative_path: "a2.bin".to_string(),
            size_bytes: 100,
        },
        DownloadItem {
            source: DownloadSource::Http {
                url: "http://example.invalid/b.bin".to_string(),
            },
            relative_path: "b2.bin".to_string(),
            size_bytes: 100,
        },
    ];
    let ev2 = collect_stream(dl2.download_pack(items2, dest.clone())).await;
    assert!(ev2
        .iter()
        .any(|e| matches!(e, Err(msg) if msg.contains("scripted backend failure"))));
    assert!(!ev2
        .iter()
        .any(|e| matches!(e, Ok(DownloadProgress::Finished(_)))));
    let _ = std::fs::remove_dir_all(&dest);
}
