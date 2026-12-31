//! In-memory background job registry modeled on `dsh-jobs-local` (`job_output`/`list`/`kill`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::job_render::{render_model_delta, MAX_OUTPUT_BYTES};
use super::job_ring::Ring;

pub const MAX_CONCURRENT_JOBS: usize = 10;
pub const DEFAULT_WAIT_MS: f64 = 30_000.0;
pub const MAX_WAIT_MS: f64 = 600_000.0;
const MAX_SPILL_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Running,
    Stopping,
    Completed,
    Killed,
    Failed,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Stopping => "stopping",
            Self::Completed => "completed",
            Self::Killed => "killed",
            Self::Failed => "failed",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Killed | Self::Failed)
    }
}

pub struct JobRecord {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub owner: Option<String>,
    pub status: JobStatus,
    pub detail: Option<String>,
    pub kill_reason: Option<String>,
    pub stopped_reason: Option<String>,
    pub out_all: Vec<u8>,
    pub err_all: Vec<u8>,
    pub spill_paths: Vec<String>,
    pub final_result_text: Option<String>,
    pub cancel_flag: Arc<AtomicBool>,
    pub pgid: Option<u32>,
    ring: Ring,
    model_cursor: u64,
}

impl JobRecord {
    pub fn new(id: &str, label: &str, owner: Option<String>) -> Self {
        Self {
            id: id.to_string(),
            kind: "bash".to_string(),
            label: label.to_string(),
            owner,
            status: JobStatus::Running,
            detail: None,
            kill_reason: None,
            stopped_reason: None,
            out_all: Vec::new(),
            err_all: Vec::new(),
            spill_paths: Vec::new(),
            final_result_text: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            pgid: None,
            ring: Ring::default(),
            model_cursor: 0,
        }
    }

    fn refresh_spills(&mut self) {
        let mut paths = Vec::new();
        if self.out_all.len() > MAX_OUTPUT_BYTES {
            let path = std::env::temp_dir().join(format!("dsh-bash-spill-{}-stdout.log", self.id));
            if std::fs::write(&path, &self.out_all).is_ok() {
                if let Some(s) = path.to_str() {
                    paths.push(s.to_string());
                }
            }
        }
        if self.err_all.len() > MAX_OUTPUT_BYTES {
            let path = std::env::temp_dir().join(format!("dsh-bash-spill-{}-stderr.log", self.id));
            if std::fs::write(&path, &self.err_all).is_ok() {
                if let Some(s) = path.to_str() {
                    paths.push(s.to_string());
                }
            }
        }
        self.spill_paths = paths;
    }

    fn render_finished(
        &self,
        status: &std::process::ExitStatus,
        timeout_label: &str,
        timed_out: bool,
    ) -> String {
        #[cfg(unix)]
        let sig = {
            use std::os::unix::process::ExitStatusExt;
            status.signal()
        };
        #[cfg(not(unix))]
        let sig = None;
        let out_spill = self
            .spill_paths
            .iter()
            .find(|p| p.ends_with("-stdout.log"))
            .map(String::as_str);
        let err_spill = self
            .spill_paths
            .iter()
            .find(|p| p.ends_with("-stderr.log"))
            .map(String::as_str);
        let out_txt = super::job_render::stream_text(
            &self.out_all,
            self.out_all.len() > MAX_OUTPUT_BYTES,
            out_spill,
        );
        let err_txt = super::job_render::stream_text(
            &self.err_all,
            self.err_all.len() > MAX_OUTPUT_BYTES,
            err_spill,
        );
        super::job_render::render_bash_result(
            &out_txt,
            &err_txt,
            sig,
            status.code(),
            timed_out,
            timeout_label,
            self.stopped_reason.as_deref(),
        )
    }
}

pub mod argv;
mod ext;
pub struct JobRegistry {
    inner: Mutex<Vec<JobRecord>>,
    cv: Condvar,
}

static SHARED_JOBS: OnceLock<Arc<JobRegistry>> = OnceLock::new();

pub fn shared_jobs() -> Arc<JobRegistry> {
    Arc::clone(SHARED_JOBS.get_or_init(|| Arc::new(JobRegistry::new())))
}

impl JobRegistry {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Vec::new()),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<JobRecord>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn access_check(job: &JobRecord, caller: Option<&str>) -> Result<(), String> {
        if job.owner.is_some() && job.owner.as_deref() != caller {
            return Err(format!("job {} belongs to another session", job.id));
        }
        Ok(())
    }

    pub fn active_count(&self, owner: Option<&str>) -> usize {
        self.lock()
            .iter()
            .filter(|j| j.owner.as_deref() == owner && !j.status.is_terminal())
            .count()
    }

    /// Snapshot of terminal jobs `(id, status, detail)` owned by `owner` (chat session id).
    pub fn terminal_jobs_snapshot_for_owner(&self, owner: &str) -> Vec<(String, String, String)> {
        self.lock()
            .iter()
            .filter(|j| j.status.is_terminal() && j.owner.as_deref() == Some(owner))
            .map(|j| {
                (
                    j.id.clone(),
                    j.status.as_str().to_string(),
                    j.detail.clone().unwrap_or_default(),
                )
            })
            .collect()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.lock().iter().any(|j| j.id == id)
    }

    pub fn insert_job(&self, record: JobRecord) {
        self.lock().push(record);
    }

    pub fn push_output(&self, id: &str, is_stderr: bool, bytes: &[u8]) {
        let mut jobs = self.lock();
        if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
            job.ring.push(is_stderr, bytes);
            let target = if is_stderr {
                &mut job.err_all
            } else {
                &mut job.out_all
            };
            if target.len() < MAX_SPILL_BYTES {
                let room = MAX_SPILL_BYTES - target.len();
                target.extend_from_slice(&bytes[..bytes.len().min(room)]);
            }
        }
    }

    pub fn set_pgid(&self, id: &str, pgid: u32) {
        let mut jobs = self.lock();
        if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
            job.pgid = Some(pgid);
        }
    }

    #[cfg(test)]
    pub fn pgid_of(&self, id: &str) -> Option<u32> {
        self.lock().iter().find(|j| j.id == id).and_then(|j| j.pgid)
    }

    pub fn cancel_flag(&self, id: &str) -> Option<Arc<AtomicBool>> {
        self.lock()
            .iter()
            .find(|j| j.id == id)
            .map(|j| Arc::clone(&j.cancel_flag))
    }

    /// Settles a finished child process once (`processOutcome` + foreground `final_result`).
    pub fn settle_process(&self, id: &str, status: &std::process::ExitStatus, timeout_label: &str) {
        {
            let mut jobs = self.lock();
            if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
                if job.status.is_terminal() {
                    return;
                }
                #[cfg(unix)]
                let sig = {
                    use std::os::unix::process::ExitStatusExt;
                    status.signal()
                };
                #[cfg(not(unix))]
                let sig = None;
                job.refresh_spills();
                let cancelled = job.cancel_flag.load(Ordering::SeqCst);
                let final_text = job.render_finished(status, timeout_label, false);
                let (job_status, detail) = if cancelled || sig.is_some() {
                    let base = match sig {
                        Some(s) => format!("signal: {}", super::job_render::signal_name(s)),
                        None => "killed before exit".to_string(),
                    };
                    (JobStatus::Killed, Some(base))
                } else {
                    (
                        JobStatus::Completed,
                        Some(format!("exit code: {}", status.code().unwrap_or(0))),
                    )
                };
                let detail = if job_status == JobStatus::Killed {
                    if let Some(reason) = &job.kill_reason {
                        detail.map(|d| format!("{d}; {reason}"))
                    } else {
                        detail
                    }
                } else {
                    detail
                };
                job.status = job_status;
                job.detail = detail;
                job.final_result_text = Some(final_text);
                let unread = job.ring.total.saturating_sub(job.model_cursor);
                job.ring
                    .trim(super::job_ring::SETTLED_RETAIN_BYTES.max(unread));
            }
        }
        self.cv.notify_all();
    }

    /// Settles a non-ExitStatus owned task (e.g. background terminal send) once.
    pub fn settle_external(&self, id: &str, status: JobStatus, detail: Option<String>) {
        {
            let mut jobs = self.lock();
            if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
                if job.status.is_terminal() {
                    return;
                }
                job.status = status;
                job.detail = detail;
            }
        }
        self.cv.notify_all();
    }

    pub fn fail_spawn(&self, id: &str, error: &str) {
        {
            let mut jobs = self.lock();
            if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
                if job.status.is_terminal() {
                    return;
                }
                job.status = JobStatus::Failed;
                job.detail = Some(error.to_string());
            }
        }
        self.cv.notify_all();
    }

    pub fn take_final_text(
        &self,
        id: &str,
        caller: Option<&str>,
    ) -> Result<Option<String>, String> {
        let mut jobs = self.lock();
        let Some(pos) = jobs.iter().position(|j| j.id == id) else {
            return Ok(None);
        };
        Self::access_check(&jobs[pos], caller)?;
        if !jobs[pos].status.is_terminal() {
            return Ok(None);
        }
        let removed = jobs.remove(pos);
        Ok(removed.final_result_text)
    }

    pub fn is_terminal_now(&self, id: &str) -> bool {
        self.lock()
            .iter()
            .find(|j| j.id == id)
            .map(|j| j.status.is_terminal())
            .unwrap_or(true)
    }

    pub fn wait(
        &self,
        id: &str,
        caller: Option<&str>,
        timeout_ms: f64,
        timeout_json: &str,
    ) -> Result<(), String> {
        self.wait_interruptible(id, caller, timeout_ms, timeout_json, None)
            .map(|_| ())
    }

    pub fn wait_interruptible(
        &self,
        id: &str,
        caller: Option<&str>,
        timeout_ms: f64,
        timeout_json: &str,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<bool, String> {
        let mut jobs = self.lock();
        let job = jobs
            .iter()
            .find(|j| j.id == id)
            .ok_or_else(|| format!("unknown job {id}"))?;
        Self::access_check(job, caller)?;
        if !timeout_ms.is_finite() || timeout_ms <= 0.0 {
            return Err(format!(
                "invalid wait timeout: expected a positive number of milliseconds, got {timeout_json}"
            ));
        }
        let dur = Duration::from_secs_f64(timeout_ms.min(MAX_WAIT_MS) / 1000.0);
        let deadline = Instant::now() + dur;
        loop {
            let terminal = jobs
                .iter()
                .find(|j| j.id == id)
                .map(|j| j.status.is_terminal())
                .unwrap_or(true);
            if cancel.is_some_and(|f| f.load(Ordering::SeqCst)) {
                return Ok(false);
            }
            if terminal || Instant::now() >= deadline {
                return Ok(true);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            let slice = match cancel {
                Some(_) => rem.min(Duration::from_millis(50)),
                None => rem,
            };
            let (next_jobs, _) = self
                .cv
                .wait_timeout(jobs, slice)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            jobs = next_jobs;
        }
    }

    pub fn read(
        &self,
        id: &str,
        caller: Option<&str>,
    ) -> Result<(String, JobStatus, Option<String>), String> {
        let mut jobs = self.lock();
        {
            let job = jobs
                .iter()
                .find(|j| j.id == id)
                .ok_or_else(|| format!("unknown job {id}"))?;
            Self::access_check(job, caller)?;
        }
        if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
            let (out, err, new_cursor, lossy) = job.ring.read_from(job.model_cursor);
            job.model_cursor = new_cursor;
            if job.status.is_terminal() {
                job.ring.trim(super::job_ring::SETTLED_RETAIN_BYTES);
            }
            if lossy {
                job.refresh_spills();
            }
            let delta = render_model_delta(&out, &err, lossy, &job.spill_paths);
            return Ok((delta, job.status, job.detail.clone()));
        }
        Err(format!("unknown job {id}"))
    }

    pub fn list(&self, caller: Option<&str>) -> Vec<(String, String, String, String)> {
        self.lock()
            .iter()
            .filter(|j| j.owner.is_none() || j.owner.as_deref() == caller)
            .map(|j| {
                (
                    j.id.clone(),
                    j.kind.clone(),
                    j.status.as_str().to_string(),
                    j.label.clone(),
                )
            })
            .collect()
    }

    pub fn kill(
        &self,
        id: &str,
        caller: Option<&str>,
        reason: Option<String>,
    ) -> Result<(bool, String, Option<String>), String> {
        let (result, pgid) = {
            let mut jobs = self.lock();
            let job = jobs
                .iter_mut()
                .find(|j| j.id == id)
                .ok_or_else(|| format!("unknown job {id}"))?;
            Self::access_check(job, caller)?;
            if job.status.is_terminal() {
                return Ok((true, job.status.as_str().to_string(), job.detail.clone()));
            }
            job.status = JobStatus::Stopping;
            if reason.is_some() {
                job.kill_reason = reason;
            }
            job.cancel_flag.store(true, Ordering::SeqCst);
            (
                (false, job.status.as_str().to_string(), job.detail.clone()),
                job.pgid,
            )
        };
        // Deliver TERM to the process group synchronously before returning; the
        // supervisor thread still escalates to KILL after the grace window and reaps.
        if let Some(pgid) = pgid {
            super::bash_op::signal_group(pgid, "TERM");
        }
        Ok(result)
    }

    pub fn validate_job_id(id: &str) -> Result<(), String> {
        if id.is_empty() {
            return Err("invalid job_id: expected a non-empty string, got \"\"".to_string());
        }
        Ok(())
    }
}

impl Default for JobRegistry {
    fn default() -> Self {
        Self::new()
    }
}
