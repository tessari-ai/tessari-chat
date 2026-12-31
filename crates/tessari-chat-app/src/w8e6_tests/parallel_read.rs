//! `C38` parallel read-only batch planner and concurrent adapter tests.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use super::super::tool_batch::{
    is_parallel_read_tool, merge_batch_in_input_order, plan_parallel_read_batches,
    run_parallel_read_tasks, BatchOutcome, ReadBatchItem, PARALLEL_READ_MAX_IN_FLIGHT,
};

fn item(name: &str, ok: bool) -> ReadBatchItem {
    ReadBatchItem {
        name: name.to_string(),
        runnable_without_approval: ok,
    }
}

type BoxTask = Pin<Box<dyn Future<Output = String> + Send>>;

#[test]
fn opencode_parallel_read_tools_allowlist_and_batch_planner_boundaries() {
    for good in ["read", "grep", "glob", "read_image", "web_fetch"] {
        assert!(
            is_parallel_read_tool(good),
            "{good} must be allowlisted read-only"
        );
    }
    for bad in [
        "write",
        "edit",
        "bash",
        "todo_write",
        "task",
        "delegate",
        "mcp__srv__read",
        "subagent",
        "skill",
        "READ",
        "",
    ] {
        assert!(
            !is_parallel_read_tool(bad),
            "{bad} must NOT be parallel allowlisted"
        );
    }
    let cap = PARALLEL_READ_MAX_IN_FLIGHT;
    assert!(cap >= 2, "bounded concurrency cap at least 2");

    let items = vec![
        item("read", true),
        item("grep", true),
        item("read_image", true),
        item("edit", true),
        item("read", true),
        item("read", false),
        item("glob", true),
        item("web_fetch", true),
        item("bash", true),
        item("mcp__x__grep", true),
        item("grep", true),
    ];
    let batches = plan_parallel_read_batches(&items);
    assert_eq!(
        batches,
        vec![0..3, 6..8],
        "only allowlisted non-approval runs of >=2 grouped"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn opencode_parallel_read_tools_concurrency_overlaps_in_flight_barrier() {
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let mut tasks: Vec<BoxTask> = Vec::new();
    for i in 0..3_u32 {
        let b = Arc::clone(&barrier);
        let infl = Arc::clone(&in_flight);
        let pk = Arc::clone(&peak);
        tasks.push(Box::pin(async move {
            let cur = infl.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            pk.fetch_max(cur, Ordering::Relaxed);
            b.wait().await;
            infl.fetch_sub(1, Ordering::Relaxed);
            format!("res-{i}")
        }));
    }
    let out = tokio::time::timeout(
        Duration::from_secs(5),
        run_parallel_read_tasks(tasks, 8, Arc::new(AtomicBool::new(false))),
    )
    .await
    .expect("parallel tasks must overlap in flight to pass barrier of 3 without serial deadlock");
    assert!(
        peak.load(Ordering::Relaxed) >= 2,
        "at least 2 reads overlapped in flight, peak={}",
        peak.load(Ordering::Relaxed)
    );
    assert_eq!(
        in_flight.load(Ordering::Relaxed),
        0,
        "all tasks drained after completion"
    );
    assert_eq!(out.completed.len(), 3);
    assert!(out.aborted.is_empty());
    assert!(!out.cancelled);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn opencode_parallel_read_tools_results_keep_input_order_when_first_finishes_last() {
    let (tx2, rx2) = tokio::sync::oneshot::channel::<()>();
    let (tx1, rx1) = tokio::sync::oneshot::channel::<()>();
    // Completion causal order is task 2 -> task 1 -> task 0 (task 0 finishes last)
    let t2: BoxTask = Box::pin(async move {
        let _ = tx2.send(());
        "r2".to_string()
    });
    let t1: BoxTask = Box::pin(async move {
        let _ = rx2.await;
        let _ = tx1.send(());
        "r1".to_string()
    });
    let t0: BoxTask = Box::pin(async move {
        let _ = rx1.await;
        "r0".to_string()
    });
    let out = run_parallel_read_tasks(vec![t0, t1, t2], 8, Arc::new(AtomicBool::new(false))).await;
    assert_eq!(
        out.completed,
        vec![
            (0, "r0".to_string()),
            (1, "r1".to_string()),
            (2, "r2".to_string())
        ]
    );
    assert!(out.aborted.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn opencode_parallel_read_tools_cancellation_aborts_unfinished_and_conserves() {
    let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let cancel = Arc::new(AtomicBool::new(false));
    let mut tasks: Vec<BoxTask> = vec![Box::pin(async { "ok0".to_string() })];
    for _ in 0..3 {
        let stx = started_tx.clone();
        tasks.push(Box::pin(async move {
            let _ = stx.send(());
            std::future::pending::<()>().await;
            "never".to_string()
        }));
    }
    drop(started_tx);
    let cancel_driver = Arc::clone(&cancel);
    let driver = tokio::spawn(async move {
        let mut received = 0_usize;
        while received < 3 {
            if started_rx.recv().await.is_some() {
                received = received.saturating_add(1);
            } else {
                break;
            }
        }
        cancel_driver.store(true, Ordering::SeqCst);
    });
    let out = tokio::time::timeout(Duration::from_secs(5), async move {
        let batch_out = run_parallel_read_tasks(tasks, 8, cancel).await;
        let _ = driver.await;
        batch_out
    })
    .await
    .expect("cancel-aware parallel batch must finish within guard budget");
    assert!(out.cancelled, "cancel flag observed in outcome");
    for unfinished in [1_usize, 2, 3] {
        assert!(
            out.aborted.contains(&unfinished),
            "unfinished hanging task {unfinished} in aborted"
        );
    }
    let mut all_positions: Vec<usize> = out
        .completed
        .iter()
        .map(|(i, _)| *i)
        .chain(out.aborted.iter().copied())
        .collect();
    all_positions.sort_unstable();
    assert_eq!(
        all_positions,
        vec![0, 1, 2, 3],
        "every call conserved exactly once, no duplicates or losses"
    );
    let rows = merge_batch_in_input_order(&out, "error: tool call aborted before dispatch", 4);
    assert_eq!(rows.len(), 4);
    for pos in &out.aborted {
        assert_eq!(rows[*pos], "error: tool call aborted before dispatch");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opencode_parallel_read_tools_merge_order_and_cap_loss_accounting() {
    let unsorted = BatchOutcome {
        completed: vec![(2, "c2".to_string()), (0, "c0".to_string())],
        aborted: vec![1, 3],
        cancelled: true,
    };
    let rows = merge_batch_in_input_order(&unsorted, "ABORTED", 4);
    assert_eq!(
        rows,
        vec![
            "c0".to_string(),
            "ABORTED".to_string(),
            "c2".to_string(),
            "ABORTED".to_string()
        ]
    );

    // Cap smaller than task count must still conserve all items in input order
    let tasks: Vec<BoxTask> = (0..5_u32)
        .map(|i| Box::pin(async move { format!("v{i}") }) as BoxTask)
        .collect();
    let capped = run_parallel_read_tasks(tasks, 1, Arc::new(AtomicBool::new(false))).await;
    assert_eq!(
        capped.completed.len(),
        5,
        "limit 1 runs serially but never loses items"
    );
    assert!(capped.aborted.is_empty());
    let merged = merge_batch_in_input_order(&capped, "ABORTED", 5);
    assert_eq!(merged, vec!["v0", "v1", "v2", "v3", "v4"]);
}
