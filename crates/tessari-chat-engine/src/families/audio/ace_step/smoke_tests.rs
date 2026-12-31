//! Explicit offline live real-weight music smokes (English synthpop, Russian ballad, short probe).

use crate::error::Result;

use super::smoke_help_tests::run_live_case;

#[test]
#[ignore = "offline live real-weight ACE-Step music smoke en_synthpop"]
fn ace_step_smoke_en_synthpop() -> Result<()> {
    run_live_case("en_synthpop", true, None, None)
}

#[test]
#[ignore = "offline live real-weight ACE-Step music smoke ru_ballad"]
fn ace_step_smoke_ru_ballad() -> Result<()> {
    run_live_case("ru_ballad", true, None, None)
}

#[test]
#[ignore = "offline short end-to-end pipeline smoke probe before full smokes"]
fn ace_step_probe_full_pipeline_short() -> Result<()> {
    run_live_case("probe_short", false, Some(3.0), Some(4))
}

#[test]
fn ace_step_substream_seeds_deterministic_domain_separated() {
    use super::sample::{substream_seed, NOISE_STREAM_DOMAIN, PLANNER_STREAM_DOMAIN};
    let a1 = substream_seed(42, PLANNER_STREAM_DOMAIN);
    let a2 = substream_seed(42, PLANNER_STREAM_DOMAIN);
    let b1 = substream_seed(42, NOISE_STREAM_DOMAIN);
    let c1 = substream_seed(43, PLANNER_STREAM_DOMAIN);
    assert_eq!(a1, a2);
    assert_ne!(a1, b1);
    assert_ne!(a1, c1);
}
