//! Verbatim model-facing render strings for `bash` and `job_*` (dsh `render.ts`/`index.ts`).

pub const MAX_OUTPUT_BYTES: usize = 64_000;
pub const NO_BACKGROUND_JOBS: &str = "(no background jobs)";

pub fn signal_name(sig: i32) -> String {
    match sig {
        1 => "SIGHUP".to_string(),
        2 => "SIGINT".to_string(),
        3 => "SIGQUIT".to_string(),
        4 => "SIGILL".to_string(),
        6 => "SIGABRT".to_string(),
        8 => "SIGFPE".to_string(),
        9 => "SIGKILL".to_string(),
        10 => "SIGUSR1".to_string(),
        11 => "SIGSEGV".to_string(),
        12 => "SIGUSR2".to_string(),
        13 => "SIGPIPE".to_string(),
        14 => "SIGALRM".to_string(),
        15 => "SIGTERM".to_string(),
        17 => "SIGCHLD".to_string(),
        19 => "SIGSTOP".to_string(),
        20 => "SIGTSTP".to_string(),
        other => format!("SIG{other}"),
    }
}

/// Boundary-safe UTF-8 tail of at most `max_bytes` bytes (never splits a codepoint start).
pub fn tail_bytes(buf: &[u8], max_bytes: usize) -> &str {
    let start = buf.len().saturating_sub(max_bytes);
    let mut safe = start;
    while safe < buf.len() && (buf[safe] & 0b1100_0000) == 0b1000_0000 {
        safe += 1;
    }
    std::str::from_utf8(&buf[safe..]).unwrap_or("")
}

/// Per-stream tail text; `spill_path` must already exist when `truncated` is true.
pub fn stream_text(buf: &[u8], truncated: bool, spill_path: Option<&str>) -> String {
    let tail = tail_bytes(buf, MAX_OUTPUT_BYTES);
    if !truncated {
        return tail.to_string();
    }
    let path = spill_path.unwrap_or("(unavailable)");
    format!("{tail}\n[output truncated; full output: {path}]")
}

#[allow(clippy::too_many_arguments)]
pub fn render_bash_result(
    out_text: &str,
    err_text: &str,
    signal: Option<i32>,
    exit_code: Option<i32>,
    timed_out: bool,
    timeout_label: &str,
    stopped: Option<&str>,
) -> String {
    let mut body = out_text.to_string();
    if !err_text.is_empty() {
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        body.push_str("[stderr]\n");
        body.push_str(err_text);
    }
    if body.is_empty() {
        body = "(no output)".to_string();
    }
    let mut markers: Vec<String> = Vec::new();
    if timed_out {
        markers.push(format!("[timed out after {timeout_label}ms]"));
    }
    if let Some(reason) = stopped {
        markers.push(format!("[stopped: {reason}]"));
    }
    if let Some(sig) = signal {
        markers.push(format!("[killed by signal: {}]", signal_name(sig)));
    } else if exit_code.unwrap_or(0) != 0 {
        markers.push(format!("[exit code: {}]", exit_code.unwrap_or(0)));
    }
    if markers.is_empty() {
        return body;
    }
    if !body.ends_with('\n') {
        body.push('\n');
    }
    format!("{}{}", body, markers.join("\n"))
}

pub fn render_promoted(delta: &str, timeout_label: &str, job_id: &str) -> String {
    let prefix = if delta.is_empty() {
        String::new()
    } else if delta.ends_with('\n') {
        delta.to_string()
    } else {
        format!("{delta}\n")
    };
    format!(
        "{prefix}[still running after {timeout_label}ms; moved to background job {job_id}]\nThe command keeps running in the background. You will be notified when it finishes; read newer output with job_output, stop it with job_kill. Do not start another copy of the command while it is still running."
    )
}

pub fn render_model_delta(out: &str, err: &str, lossy: bool, spill_paths: &[String]) -> String {
    let separator = if !out.is_empty() && !out.ends_with('\n') {
        "\n"
    } else {
        ""
    };
    let mut body = out.to_string();
    if !err.is_empty() {
        body.push_str(separator);
        body.push_str("[stderr]\n");
        body.push_str(err);
    }
    if !lossy {
        return body;
    }
    let paths = if spill_paths.is_empty() {
        "(unavailable)".to_string()
    } else {
        spill_paths.join(", ")
    };
    if !body.is_empty() && !body.ends_with('\n') {
        body.push('\n');
    }
    body.push_str(&format!(
        "[some output was dropped from memory; full output: {paths}]"
    ));
    body
}

pub fn status_line(status: &str, detail: Option<&str>) -> String {
    match detail {
        Some(d) => format!("[status: {status}, {d}]"),
        None => format!("[status: {status}]"),
    }
}

pub fn render_job_output(delta: &str, status: &str, detail: Option<&str>) -> String {
    let body = if delta.is_empty() {
        "(no new output)"
    } else {
        delta
    };
    let sep = if body.ends_with('\n') { "" } else { "\n" };
    format!("{body}{sep}{}", status_line(status, detail))
}

pub fn format_ms_label(ms: f64) -> String {
    if ms.fract() == 0.0 {
        format!("{ms:.0}")
    } else {
        ms.to_string()
    }
}
