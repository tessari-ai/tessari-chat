//! Typed generation progress snapshots (never fake percentages for non-step phases).

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Pipeline stage reported to observers and the studio UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Queued,
    LoadingModel,
    LoadingTextEncoder,
    EncodingPrompt,
    PlanningCodes,
    Sampling,
    DecodingVae,
    Saving,
    Done,
}

/// Coalescable progress state; `fraction` is `None` for indeterminate stages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProgressSnapshot {
    pub stage: Stage,
    pub step: Option<u32>,
    pub total_steps: Option<u32>,
    pub fraction: Option<f64>,
    pub message: String,
}

impl ProgressSnapshot {
    /// Build step-based progress; rejects zero total or `step > total_steps`.
    pub fn steps(
        stage: Stage,
        step: u32,
        total_steps: u32,
        message: impl Into<String>,
    ) -> Result<Self> {
        if total_steps == 0 {
            return Err(Error::validation("total_steps must be positive"));
        }
        if step > total_steps {
            return Err(Error::validation("step must not exceed total_steps"));
        }
        Ok(Self {
            stage,
            step: Some(step),
            total_steps: Some(total_steps),
            fraction: Some(f64::from(step) / f64::from(total_steps)),
            message: message.into(),
        })
    }

    /// Build an indeterminate stage snapshot (no fake percentage).
    pub fn indeterminate(stage: Stage, message: impl Into<String>) -> Self {
        Self {
            stage,
            step: None,
            total_steps: None,
            fraction: None,
            message: message.into(),
        }
    }
}

/// Object-safe sink for streaming progress events out of model pipelines.
///
/// Implemented for any `FnMut(ProgressSnapshot)` closure so callers can pass a
/// closure directly without wrapper boilerplate.
pub trait ProgressSink {
    fn report(&mut self, snapshot: ProgressSnapshot);
}

impl<F> ProgressSink for F
where
    F: FnMut(ProgressSnapshot),
{
    fn report(&mut self, snapshot: ProgressSnapshot) {
        self(snapshot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_progress_fraction_and_bounds() {
        let s = ProgressSnapshot::steps(Stage::Sampling, 3, 8, "step 3/8").unwrap();
        assert_eq!(s.fraction, Some(0.375));
        assert_eq!(s.step, Some(3));
        assert_eq!(s.total_steps, Some(8));
        let done = ProgressSnapshot::steps(Stage::Sampling, 8, 8, "done step").unwrap();
        assert_eq!(done.fraction, Some(1.0));
        assert!(ProgressSnapshot::steps(Stage::Sampling, 0, 0, "bad").is_err());
        assert!(ProgressSnapshot::steps(Stage::Sampling, 9, 8, "over").is_err());
    }

    #[test]
    fn indeterminate_progress_has_no_fraction_and_sink_accepts_closure() {
        let s = ProgressSnapshot::indeterminate(Stage::LoadingModel, "loading weights");
        assert_eq!(s.fraction, None);
        assert_eq!(s.step, None);
        let mut seen = Vec::new();
        let mut sink = |snap: ProgressSnapshot| seen.push(snap.stage);
        sink.report(ProgressSnapshot::indeterminate(Stage::Sampling, "s"));
        assert_eq!(seen, vec![Stage::Sampling]);
    }
}
