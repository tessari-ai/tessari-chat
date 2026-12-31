//! Sigma schedule golden parity against reference flow/flux shift formulas.

use serde::Deserialize;

use super::{flux_shift, sd3_shift, time_snr_shift, FlowFamily, FlowSchedule, ScheduleKind};
use crate::error::Error;

#[derive(Debug, Deserialize)]
struct SchedFile {
    schedules: Vec<SchedCase>,
}
#[derive(Debug, Deserialize)]
struct SchedCase {
    params: SchedParams,
    expected_sigmas: Vec<f64>,
}
#[derive(Debug, Deserialize)]
struct SchedParams {
    family: String,
    shift: f64,
    steps: usize,
    schedule: String,
}

#[test]
fn flow_and_flux_schedules_match_reference_vectors() {
    let f: SchedFile = serde_json::from_str(include_str!("fixtures/schedule_and_euler_ref.json"))
        .expect("sched json");
    assert_eq!(f.schedules.len(), 6);
    for c in &f.schedules {
        let family = match c.params.family.as_str() {
            "flux" => FlowFamily::Flux {
                shift: c.params.shift,
            },
            "discrete_flow" => FlowFamily::DiscreteFlow {
                shift: c.params.shift,
            },
            other => panic!("unknown family {other}"),
        };
        let kind = match c.params.schedule.as_str() {
            "simple" => ScheduleKind::Simple,
            "normal" => ScheduleKind::Normal,
            other => panic!("unknown kind {other}"),
        };
        let sched = FlowSchedule {
            family,
            kind,
            steps: c.params.steps,
        };
        let res = sched.sigmas();
        assert!(res.is_ok(), "sigmas() failed for {c:?}: {res:?}");
        let got = res.expect("sigmas");
        assert_eq!(
            got.len(),
            c.params.steps + 1,
            "sigma length must be steps+1"
        );
        assert_eq!(got.last().copied(), Some(0.0), "final sigma must be 0.0");
        let max_d = got
            .iter()
            .zip(c.expected_sigmas.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_d < 1e-7,
            "schedule max diff {max_d} for {} {} shift {} steps {}",
            c.params.family,
            c.params.schedule,
            c.params.shift,
            c.params.steps
        );
    }
}

#[test]
fn shift_formulas_hand_values_and_schedule_refusals() {
    // time_snr_shift(3, 0.5) = 1.5 / (1 + 2*0.5) = 1.5/2 = 0.75
    assert!((time_snr_shift(3.0, 0.5) - 0.75).abs() < 1e-12);
    assert!((sd3_shift(0.5, 3.0) - 0.75).abs() < 1e-12);
    assert_eq!(time_snr_shift(1.0, 0.42), 0.42);
    // flux_shift(0.5, ln 3) = 3 / (3 + (2 - 1)) = 3/4 = 0.75
    assert!((flux_shift(0.5, 3.0f64.ln()) - 0.75).abs() < 1e-12);
    assert_eq!(flux_shift(0.0, 1.15), 0.0);

    let zero_steps = FlowSchedule {
        family: FlowFamily::DiscreteFlow { shift: 3.0 },
        kind: ScheduleKind::Normal,
        steps: 0,
    };
    match zero_steps.sigmas() {
        Err(Error::Validation { message }) => {
            assert!(message.contains("steps"), "reason: {message}")
        }
        other => panic!("expected steps validation refusal, got {other:?}"),
    }
    let neg_shift = FlowSchedule {
        family: FlowFamily::Flux { shift: -0.5 },
        kind: ScheduleKind::Simple,
        steps: 8,
    };
    match neg_shift.sigmas() {
        Err(Error::Validation { message }) => {
            assert!(message.contains("shift"), "reason: {message}")
        }
        other => panic!("expected shift validation refusal, got {other:?}"),
    }
}
