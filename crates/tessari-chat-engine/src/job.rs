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
