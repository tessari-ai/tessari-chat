//! Domain identifiers and seed policies shared by all media generators.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Error, Result};

/// Maximum accepted character length for external job IDs.
const MAX_JOB_ID_BYTES: usize = 128;

/// Typed job identifier (UUID v4 string wrapper, never mixed with plain strings).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobId(String);

impl JobId {
    /// Generate a fresh unique job identifier.
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    /// Validate and wrap an external job identifier.
    pub fn parse(raw: &str) -> Result<Self> {
        if raw.trim().is_empty() {
            return Err(Error::validation("job id must not be empty"));
        }
        if raw.len() > MAX_JOB_ID_BYTES {
            return Err(Error::validation("job id exceeds 128 bytes"));
        }
        if raw.chars().any(char::is_control) {
            return Err(Error::validation(
                "job id must not contain control characters",
            ));
        }
        Ok(Self(raw.to_string()))
    }

    /// Borrow inner string identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for JobId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for JobId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Batch seed choice: random 32-bit seed (matching reference `uuid & 0xFFFFFFFF`) or fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeedSpec {
    Random,
    Fixed(u64),
}

impl SeedSpec {
    /// Resolve to a concrete non-negative batch seed within the supported domain.
    pub fn resolve_batch_seed(self) -> Result<u64> {
        match self {
            Self::Fixed(seed) => Ok(seed),
            Self::Random => {
                let raw = Uuid::new_v4().to_bytes_le();
                let slice = raw
                    .get(0..4)
                    .ok_or_else(|| Error::validation("uuid byte slice bounds"))?;
                let arr: [u8; 4] = slice
                    .try_into()
                    .map_err(|_| Error::validation("uuid 4-byte conversion"))?;
                Ok(u64::from(u32::from_le_bytes(arr)))
            }
        }
    }
}

/// Mirror reference rule `randomize or seed < 0 -> random else fixed`.
pub fn resolve_input_seed(seed_input: i64, randomize: bool) -> SeedSpec {
    if randomize || seed_input < 0 {
        SeedSpec::Random
    } else {
        match u64::try_from(seed_input) {
            Ok(value) => SeedSpec::Fixed(value),
            Err(_) => SeedSpec::Random,
        }
    }
}

/// Seed of frame/item `index` inside a batch started from `batch_seed` (`batch_seed + index`).
pub fn frame_seed(batch_seed: u64, index: u32) -> Result<u64> {
    batch_seed
        .checked_add(u64::from(index))
        .ok_or_else(|| Error::validation("frame seed overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_str, to_string};

    #[test]
    fn job_id_parse_rejects_empty_and_control_chars() {
        assert!(JobId::parse("").is_err());
        assert!(JobId::parse("   ").is_err());
        assert!(JobId::parse("bad\nid").is_err());
        assert!(JobId::parse("job-123_abc").is_ok());
        assert!(JobId::parse(&"x".repeat(200)).is_err());
        let a = JobId::new();
        let b = JobId::new();
        assert_ne!(a, b);
        let roundtrip: JobId = from_str(&to_string(&a).unwrap()).unwrap();
        assert_eq!(a, roundtrip);
    }

    #[test]
    fn seed_input_mapping_matches_reference() {
        assert_eq!(resolve_input_seed(42, false), SeedSpec::Fixed(42));
        assert_eq!(resolve_input_seed(0, false), SeedSpec::Fixed(0));
        assert_eq!(resolve_input_seed(-1, false), SeedSpec::Random);
        assert_eq!(resolve_input_seed(-5, true), SeedSpec::Random);
        assert_eq!(resolve_input_seed(42, true), SeedSpec::Random);
    }

    #[test]
    fn batch_seed_range_and_frame_seed_checked_add() {
        for _ in 0..100 {
            let s = SeedSpec::Random.resolve_batch_seed().unwrap();
            assert!(
                s <= u64::from(u32::MAX),
                "random seed stays in 32-bit range"
            );
        }
        assert_eq!(SeedSpec::Fixed(12345).resolve_batch_seed().unwrap(), 12345);
        assert_eq!(frame_seed(100, 3).unwrap(), 103);
        assert!(
            frame_seed(u64::MAX, 1).is_err(),
            "overflow refused via checked_add"
        );
    }
}

/// Terminal or partial state of one completed item in a multi-run loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunItemState {
    Completed,
    Failed,
    Cancelled,
}

/// Decide whether a multi-run loop starts another run.
///
/// Continues only when stop was not requested, the last run completed, and another run remains.
pub fn should_continue_after_run(
    stop_requested: bool,
    last_state: RunItemState,
    run_index: usize,
    runs_total: usize,
) -> bool {
    if stop_requested || last_state != RunItemState::Completed {
        return false;
    }
    run_index
        .checked_add(1)
        .is_some_and(|next| next < runs_total)
}

/// Decide whether a failure or cancel code must surface an error banner to the user.
///
/// Explicit user stop suppresses only cancellation codes; unrequested cancellation
/// (idle unload, eviction, reaper, crash) and non-cancel failures are reported.
pub fn should_report_generate_error(code: Option<&str>, stop_requested: bool) -> bool {
    match code {
        None => false,
        Some(c) if c.eq_ignore_ascii_case("cancelled") => !stop_requested,
        Some(_) => true,
    }
}

#[cfg(test)]
mod lifecycle_policy_tests {
    use super::*;

    #[test]
    fn should_continue_after_run_matches_truth_table() {
        let cases = [
            (true, RunItemState::Completed, 0, 5, false),
            (true, RunItemState::Failed, 0, 5, false),
            (true, RunItemState::Cancelled, 0, 5, false),
            (true, RunItemState::Completed, 4, 5, false),
            (false, RunItemState::Cancelled, 0, 5, false),
            (false, RunItemState::Cancelled, 2, 5, false),
            (false, RunItemState::Failed, 0, 5, false),
            (false, RunItemState::Failed, 3, 5, false),
            (false, RunItemState::Completed, 0, 0, false),
            (false, RunItemState::Completed, 0, 1, false),
            (false, RunItemState::Completed, 4, 5, false),
            (false, RunItemState::Completed, 0, 5, true),
            (false, RunItemState::Completed, 3, 5, true),
        ];
        for (stop, st, idx, total, want) in cases {
            assert_eq!(should_continue_after_run(stop, st, idx, total), want);
        }
    }

    #[test]
    fn should_report_generate_error_matches_table() {
        let cases = [
            (None, false, false),
            (None, true, false),
            (Some("Cancelled"), true, false),
            (Some("cancelled"), true, false),
            (Some("Cancelled"), false, true),
            (Some("cancelled"), false, true),
            (Some("OutOfMemory"), false, true),
            (Some("OutOfMemory"), true, true),
        ];
        for (code, stop, want) in cases {
            assert_eq!(should_report_generate_error(code, stop), want);
        }
    }
}
