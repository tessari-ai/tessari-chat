//! C26 store tests: zero-usage round never erases last reported prompt tokens.

use super::policy::{context_used_pct, record_reported_prompt_tokens};

#[test]
fn context_meter_store_reported_prompt_never_erased_by_zero_round() {
    let mut last = 0u64;
    record_reported_prompt_tokens(&mut last, 694_000);
    assert_eq!(last, 694_000, "positive report sets anchor");
    record_reported_prompt_tokens(&mut last, 0);
    assert_eq!(
        last, 694_000,
        "zero reports never erase a real report (contract store/stream/part2.rs:6-7) — bug produced last prompt 0 tokens"
    );
    record_reported_prompt_tokens(&mut last, 710_500);
    assert_eq!(last, 710_500, "later positive report updates anchor");
    assert_eq!(context_used_pct(last, 1_048_576), 67);
}
