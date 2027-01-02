//! Parallel allowlisted read-only tool batch planner and bounded concurrent adapter.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::ops::Range;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(crate) const PARALLEL_READ_MAX_IN_FLIGHT: usize = 8;

pub(crate) type ReadTaskFuture = Pin<Box<dyn Future<Output = String> + Send>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReadBatchItem {
    pub name: String,
    pub runnable_without_approval: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BatchOutcome<T> {
    pub completed: Vec<(usize, T)>,
    pub aborted: Vec<usize>,
    pub cancelled: bool,
}

/// Strict allowlist of independent read-only tools safe for concurrent execution.
pub(crate) fn is_parallel_read_tool(name: &str) -> bool {
    matches!(name, "read" | "grep" | "glob" | "read_image" | "web_fetch")
}

/// Groups maximal runs of allowlisted calls that run without approval, length >= 2.
/// Any mutation, unknown tool, approval requirement or singleton breaks/excludes a batch.
pub(crate) fn plan_parallel_read_batches(items: &[ReadBatchItem]) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut run_start: Option<usize> = None;
    for (idx, it) in items.iter().enumerate() {
        let ok = it.runnable_without_approval && is_parallel_read_tool(&it.name);
        if ok {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(s) = run_start.take() {
            if idx.saturating_sub(s) >= 2 {
                ranges.push(s..idx);
            }
        }
    }
    if let Some(s) = run_start {
        if items.len().saturating_sub(s) >= 2 {
            ranges.push(s..items.len());
        }
    }
    ranges
}

/// Maps batch outcome back to original call order: one output per expected slot,
/// filling aborted/uncompleted slots with `aborted_text` (loss/conservation pinned).
pub(crate) fn merge_batch_in_input_order(
    outcome: &BatchOutcome<String>,
    aborted_text: &str,
    expected_len: usize,
) -> Vec<String> {
    let mut by_pos: BTreeMap<usize, String> = BTreeMap::new();
    for (pos, val) in &outcome.completed {
        if *pos < expected_len {
            by_pos.insert(*pos, val.clone());
        }
    }
    (0..expected_len)
        .map(|pos| {
            by_pos
                .get(&pos)
                .cloned()
                .unwrap_or_else(|| aborted_text.to_string())
        })
        .collect()
}

async fn wait_cancelled(cancel: &AtomicBool) {
    while !cancel.load(Ordering::Relaxed) {
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
}

/// Executes futures concurrently with bounded in-flight window `max_in_flight.max(1)`.
///
/// On cancellation stops spawning, aborts all in-flight `JoinSet` tasks and returns
/// every completed result (sorted by original position) plus exact complementary
/// list of aborted positions so each input call lands in exactly one bucket.
pub(crate) async fn run_parallel_read_tasks<F, T>(
    tasks: Vec<F>,
    max_in_flight: usize,
    cancel: Arc<AtomicBool>,
) -> BatchOutcome<T>
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let limit = max_in_flight.max(1);
    let total = tasks.len();
    let mut slots: Vec<Option<F>> = tasks.into_iter().map(Some).collect();
    let mut next_spawn = 0_usize;
    let mut set = tokio::task::JoinSet::new();
    let mut results: BTreeMap<usize, T> = BTreeMap::new();

    loop {
        while set.len() < limit && next_spawn < total {
            let idx = next_spawn;
            next_spawn = next_spawn.saturating_add(1);
            if let Some(fut) = slots.get_mut(idx).and_then(Option::take) {
                set.spawn(async move { (idx, fut.await) });
            }
        }
        if set.is_empty() || cancel.load(Ordering::Relaxed) {
            break;
        }
        tokio::select! {
            biased;
            _ = wait_cancelled(&cancel) => { break; }
            joined = set.join_next() => {
                if let Some(Ok((idx, val))) = joined {
                    results.insert(idx, val);
                }
            }
        }
    }

    set.abort_all();
    let done_keys: BTreeSet<usize> = results.keys().copied().collect();
    let aborted: Vec<usize> = (0..total).filter(|i| !done_keys.contains(i)).collect();
    let completed: Vec<(usize, T)> = results.into_iter().collect();
    let cancelled = cancel.load(Ordering::Relaxed);
    BatchOutcome {
        completed,
        aborted,
        cancelled,
    }
}

/// Owned arguments for executing one allowlisted native local read tool via
/// the existing `execute_tool_session` entry point (shared with sequential path).
pub(crate) struct ReadToolExecArgs {
    pub name: String,
    pub arguments: String,
    pub working_dir: Option<String>,
    pub extra_roots: Vec<PathBuf>,
    pub owner: String,
    pub model_label: String,
    pub supports_images: bool,
    pub goal_authority: tessari_chat_infrastructure::tools::GoalAuthority,
    pub goal_store: &'static tessari_chat_infrastructure::tools::GoalStore,
    pub cancel: Arc<AtomicBool>,
}

/// Runs one allowlisted read tool on blocking pool with cancel select, returning
/// the plain text result (mirrors the native session branch in `part1.rs`).
pub(crate) async fn execute_allowlisted_read_tool(args: ReadToolExecArgs) -> String {
    let image_route = Some(tessari_chat_infrastructure::tools::ImageRouteInfo {
        model_label: args.model_label,
        supports_images: args.supports_images,
    });
    let cancel_flag = Arc::clone(&args.cancel);
    let cancel_watch = Arc::clone(&args.cancel);
    let join = tokio::task::spawn_blocking(move || {
        let ctx = tessari_chat_infrastructure::tools::ToolSessionContext {
            ui_panel_port: None,
            ui_owner_chat_id: None,
            owner: Some(args.owner.as_str()),
            image_route,
            goal_authority: args.goal_authority,
            goal_store: args.goal_store,
            cancel: Some(cancel_flag),
        };
        tessari_chat_infrastructure::tools::execute_tool_session(
            &args.name,
            &args.arguments,
            args.working_dir.as_deref(),
            &args.extra_roots,
            &ctx,
        )
    });
    let joined_res = tokio::select! {
        biased;
        r = join => r.map_err(|e| format!("{e}")),
        _ = async {
            while !cancel_watch.load(Ordering::Relaxed) {
                let _ = tokio::time::timeout(
                    std::time::Duration::from_millis(25),
                    std::future::pending::<()>(),
                )
                .await;
            }
        } => Err("tool call aborted before dispatch".to_string()),
    };
    match joined_res {
        Ok(outcome) => match outcome.result {
            Ok(value) => value,
            Err(error) => format!("error: {error}"),
        },
        Err(error) => format!("error: {error}"),
    }
}
