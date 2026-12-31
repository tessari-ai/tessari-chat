//! Timeout policy helpers for bash foreground runs (`C33` / `TL-2`).

/// Foreground timeout policy: move running command to background (default) or hard stop it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimeoutAction {
    Background,
    Kill,
}

/// Grace window between SIGTERM and SIGKILL escalation (3 seconds, single source from bash_proc).
#[cfg(test)]
pub(crate) const STOP_GRACE_MS: u64 = super::bash_proc::GRACE_MS;

/// Parses optional `timeoutAction` argument (`"background"` default or `"kill"`).
pub(crate) fn timeout_action_from_args(args: &serde_json::Value) -> Result<TimeoutAction, String> {
    match args.get("timeoutAction") {
        None => Ok(TimeoutAction::Background),
        Some(v) => match v.as_str() {
            Some("background") => Ok(TimeoutAction::Background),
            Some("kill") => Ok(TimeoutAction::Kill),
            _ => Err(format!(
                "invalid timeoutAction: expected \"background\" or \"kill\", got {v}"
            )),
        },
    }
}

#[cfg(test)]
pub(crate) fn stop_grace_ms() -> u64 {
    STOP_GRACE_MS
}

#[cfg(test)]
pub(crate) fn should_escalate_to_sigkill(term_elapsed_ms: u64) -> bool {
    term_elapsed_ms >= STOP_GRACE_MS
}

#[cfg(test)]
mod tests;
