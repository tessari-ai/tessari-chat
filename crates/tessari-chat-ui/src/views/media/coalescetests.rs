//! Media Studio pure unit tests (coalescetests).

use super::coalesce::MediaCoalescer;
use super::messages::MediaMsg;

#[test]
fn progress_coalescing_keeps_all_terminal_events() {
    let mut c = MediaCoalescer::new(64);
    for i in 0..200 {
        c.push_progress(MediaMsg::EffectNotice(format!("progress-{i}")));
    }
    for k in 0..10 {
        assert!(c.push_terminal(MediaMsg::EffectNotice(format!("term-{k}"))));
    }
    let drained = c.drain();
    let terms: Vec<&str> = drained
        .iter()
        .filter_map(|m| match m {
            MediaMsg::EffectNotice(s) if s.starts_with("term-") => Some(s.as_str()),
            _ => None,
        })
        .collect();
    let progs: Vec<&str> = drained
        .iter()
        .filter_map(|m| match m {
            MediaMsg::EffectNotice(s) if s.starts_with("progress-") => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        terms,
        vec![
            "term-0", "term-1", "term-2", "term-3", "term-4", "term-5", "term-6", "term-7",
            "term-8", "term-9"
        ]
    );
    assert!(
        progs.len() <= 1,
        "progress coalesced to latest snapshot only"
    );
    assert_eq!(
        progs.first().copied(),
        if progs.is_empty() {
            None
        } else {
            Some("progress-199")
        }
    );
    assert_eq!(c.stats.terminal_in, c.stats.terminal_out);
    assert_eq!(
        c.stats.progress_in,
        c.stats.progress_out + c.stats.progress_replaced
    );
}

#[test]
fn coalescer_refuses_overflow_visibly() {
    let mut c = MediaCoalescer::new(3);
    for i in 0..3 {
        assert!(c.push_terminal(MediaMsg::EffectNotice(format!("t{i}"))));
    }
    assert!(
        !c.push_terminal(MediaMsg::EffectNotice("t3-overflow".into())),
        "over-cap push reports refusal"
    );
    assert_eq!(c.stats.refused_terminals, 1);
    assert_eq!(
        c.drain().len(),
        3,
        "existing terminals never silently evicted by overflow"
    );
}
