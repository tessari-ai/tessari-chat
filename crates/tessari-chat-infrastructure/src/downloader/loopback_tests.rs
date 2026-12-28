//! Loopback HTTP integration tests for the native downloader pack behavior.

use std::time::Duration;

use futures::StreamExt;

use super::test_server::{
    collect_stream, count_requests, fixture_bodies, http_items, start_loop_server, temp_root,
};
use crate::hf::DownloadProgress;

use super::Downloader;

#[tokio::test]
async fn test_pack_download_skips_complete_files_and_downloads_missing_with_aggregate_progress() {
    let bodies = fixture_bodies();
    let total: u64 = 10_000 + 6_000 + 2_048;
    let server = start_loop_server(bodies.clone(), None).await;
    let items = http_items(&server.base_url);
    let dest = temp_root("skip");

    let f1 = dest.join("iq3_xxs/trunk.q4iq");
    std::fs::create_dir_all(f1.parent().expect("parent")).expect("mkdir");
    std::fs::write(&f1, bodies["/files/trunk"].clone()).expect("seed f1");

    let dl = Downloader::native();
    let events = collect_stream(dl.download_pack(items.clone(), dest.clone())).await;

    assert_eq!(events.first(), Some(&Ok(DownloadProgress::Total(total))));
    assert!(!events.iter().any(Result::is_err), "no errors: {events:?}");
    assert!(
        matches!(events.last(), Some(Ok(DownloadProgress::Finished(_)))),
        "last event Finished: {events:?}"
    );
    let byte_vals: Vec<u64> = events
        .iter()
        .filter_map(|e| match e {
            Ok(DownloadProgress::Bytes(b)) => Some(*b),
            _ => None,
        })
        .collect();
    assert!(
        byte_vals.iter().all(|b| *b >= 10_000),
        "aggregate progress includes completed file base: {byte_vals:?}"
    );
    assert!(
        byte_vals.windows(2).all(|w| w[0] <= w[1]),
        "monotonic: {byte_vals:?}"
    );
    assert_eq!(byte_vals.last().copied(), Some(total));

    assert_eq!(
        count_requests(&server.reqs, "trunk"),
        0,
        "complete file 1 made 0 HTTP requests"
    );
    assert!(
        count_requests(&server.reqs, "draft") > 0,
        "positive control: missing file 2 fetched"
    );
    assert!(
        count_requests(&server.reqs, "tokenizer") > 0,
        "positive control: missing file 3 fetched"
    );
    assert_eq!(
        std::fs::read(dest.join("iq3_xxs/draft.q4iq")).expect("read f2"),
        bodies["/files/draft"].to_vec()
    );

    let before = server.reqs.lock().map(|g| g.len()).unwrap_or(0);
    let events2 = collect_stream(dl.download_pack(items, dest.clone())).await;
    assert!(events2
        .iter()
        .any(|e| matches!(e, Ok(DownloadProgress::Finished(_)))));
    let after = server.reqs.lock().map(|g| g.len()).unwrap_or(0);
    assert_eq!(
        before, after,
        "fully complete pack rerun makes zero HTTP requests"
    );

    let _ = std::fs::remove_dir_all(&dest);
}

#[tokio::test]
async fn test_pack_drop_cancels_inflight_request_and_resume_skips_finished_file() {
    let mut bodies = fixture_bodies();
    bodies.insert("/files/draft".to_string(), vec![22_u8; 700_000]);
    let server = start_loop_server(bodies, Some("/files/draft".to_string())).await;
    let mut items = http_items(&server.base_url);
    if let Some(draft) = items.get_mut(1) {
        draft.size_bytes = 700_000;
    }
    let dest = temp_root("cancel");
    let f1 = dest.join("iq3_xxs/trunk.q4iq");
    std::fs::create_dir_all(f1.parent().expect("parent")).expect("mkdir");
    std::fs::write(&f1, vec![11_u8; 10_000]).expect("seed f1");

    let dl = Downloader::native();
    let mut stream = dl.download_pack(items.clone(), dest.clone());
    let saw_progress = tokio::time::timeout(Duration::from_secs(8), async {
        while let Some(ev) = stream.next().await {
            if let Ok(DownloadProgress::Bytes(b)) = ev {
                if b > 10_000 {
                    return true;
                }
            }
        }
        false
    })
    .await
    .unwrap_or(false);
    assert!(saw_progress, "saw in-flight bytes on file 2 before drop");

    drop(stream);
    assert!(
        tokio::time::timeout(Duration::from_secs(5), server.stalled_eof.notified())
            .await
            .is_ok(),
        "dropping pack stream closed the in-flight HTTP socket promptly"
    );

    let events2 = collect_stream(dl.download_pack(items, dest.clone())).await;
    assert!(
        matches!(events2.last(), Some(Ok(DownloadProgress::Finished(_)))),
        "resume run finishes pack: {events2:?}"
    );
    assert_eq!(
        count_requests(&server.reqs, "trunk"),
        0,
        "complete file 1 still skipped"
    );
    assert_eq!(
        std::fs::read(dest.join("tokenizer-compat/tokenizer.json")).expect("read f3"),
        vec![33_u8; 2_048]
    );
    let _ = std::fs::remove_dir_all(&dest);
}
