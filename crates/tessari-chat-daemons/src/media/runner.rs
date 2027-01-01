//! Synchronous multi-run job loop executed inside `spawn_blocking`.

use tessari_chat_engine::backend::MediaBackend;
use tessari_chat_engine::contract::{JobRequest, RunOutcome};
use tessari_chat_engine::error::Error as EngineError;
use tessari_chat_engine::job::{
    should_continue_after_run, should_report_generate_error, RunItemState,
};
use tessari_chat_engine::progress::ProgressSnapshot;
use tessari_chat_engine::session::JobStatus;
use tessari_chat_engine::CancelToken;

pub(crate) type BlockingJoinOutput =
    std::result::Result<(Box<dyn MediaBackend + Send>, BlockingRunResult), tokio::task::JoinError>;

pub(crate) struct BlockingRunResult {
    pub status: JobStatus,
    pub completed_items: u32,
    pub partial_errors: Vec<String>,
    pub report_banner: bool,
    pub drop_session: bool,
    pub error_summary: Option<String>,
}

pub(crate) fn run_job_blocking(
    mut backend: Box<dyn MediaBackend + Send>,
    jr: JobRequest,
    runs_total: usize,
    cancel: CancelToken,
) -> (Box<dyn MediaBackend + Send>, BlockingRunResult) {
    let mut completed_items: u32 = 0;
    let mut partial_errors: Vec<String> = Vec::new();
    let mut cancelled = false;
    let mut drop_session = false;
    let mut last_code = "Cancelled".to_string();

    for run_index in 0..runs_total {
        if cancel.is_cancelled() {
            cancelled = true;
            break;
        }
        let mut sink = |_s: ProgressSnapshot| {};
        let step_state = match backend.run(&jr, &cancel, &mut sink) {
            Ok(RunOutcome::Completed { artifacts }) => {
                let n = u32::try_from(artifacts.len()).unwrap_or(0).max(1);
                completed_items = completed_items.saturating_add(n);
                RunItemState::Completed
            }
            Ok(RunOutcome::Partial {
                artifacts,
                failures,
            }) => {
                let n = u32::try_from(artifacts.len()).unwrap_or(0);
                completed_items = completed_items.saturating_add(n);
                for f in failures {
                    partial_errors.push(format!("{}: {}", f.code, f.message));
                }
                if completed_items == 0 {
                    RunItemState::Failed
                } else {
                    RunItemState::Completed
                }
            }
            Ok(RunOutcome::Cancelled { completed }) => {
                let n = u32::try_from(completed.len()).unwrap_or(0);
                completed_items = completed_items.saturating_add(n);
                cancelled = true;
                break;
            }
            Err(EngineError::Cancelled) => {
                cancelled = true;
                last_code = "Cancelled".to_string();
                break;
            }
            Err(e) => {
                last_code = e.code().to_string();
                let is_fatal = matches!(e, EngineError::OutOfMemory { .. });
                partial_errors.push(e.to_string());
                if is_fatal {
                    drop_session = true;
                }
                RunItemState::Failed
            }
        };
        if cancelled || drop_session {
            break;
        }
        if !should_continue_after_run(cancel.is_cancelled(), step_state, run_index, runs_total) {
            break;
        }
    }

    let (status, report_banner, error_summary) = if cancelled {
        let banner = should_report_generate_error(Some(&last_code), cancel.is_cancelled());
        (JobStatus::Cancelled, banner, None)
    } else if completed_items == 0 && !partial_errors.is_empty() {
        let banner = should_report_generate_error(Some(&last_code), false);
        let summary = Some(partial_errors.join("; "));
        (JobStatus::Failed, banner, summary)
    } else {
        (JobStatus::Succeeded, false, None)
    };

    (
        backend,
        BlockingRunResult {
            status,
            completed_items,
            partial_errors,
            report_banner,
            drop_session,
            error_summary,
        },
    )
}
