//! Per-turn guard against runaway `web_search` retries after consecutive failures.

/// Maximum consecutive failed `web_search` executions before pausing further searches this turn.
pub(crate) const MAX_CONSECUTIVE_WEB_SEARCH_FAILURES: u32 = 3;

#[derive(Default)]
pub(crate) struct WebSearchGuard {
    consecutive_failures: u32,
}

impl WebSearchGuard {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn check_call(&self, name: &str) -> Option<String> {
        if name == "web_search" && self.consecutive_failures >= MAX_CONSECUTIVE_WEB_SEARCH_FAILURES
        {
            return Some(format!(
                "error: web_search failed {} times in a row; nothing was searched. Stop searching and answer using information you have already gathered, and mention briefly that web search is currently unavailable.",
                self.consecutive_failures
            ));
        }
        None
    }

    pub(crate) fn observe_result(&mut self, name: &str, failed: bool) {
        if name == "web_search" {
            self.consecutive_failures = if failed {
                self.consecutive_failures.saturating_add(1)
            } else {
                0
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_three_consecutive_failed_searches_refuse_fourth_until_success_resets() {
        let mut g = WebSearchGuard::new();
        for round in 1..=3 {
            assert!(
                g.check_call("web_search").is_none(),
                "search {round} of allowed {MAX_CONSECUTIVE_WEB_SEARCH_FAILURES} must run"
            );
            g.observe_result("web_search", true);
        }
        let refusal = g
            .check_call("web_search")
            .expect("4th consecutive search must be refused");
        assert!(
            refusal.to_ascii_lowercase().contains("already gathered"),
            "refusal must instruct answering from gathered info: {refusal}"
        );
        assert!(
            g.check_call("read").is_none() && g.check_call("web_fetch").is_none(),
            "guard never blocks non-web_search tools"
        );

        // Non-web failures never increment this counter; successful search resets streak.
        g.observe_result("bash", true);
        assert!(g.check_call("web_search").is_some());
        g.observe_result("web_search", false);
        assert!(
            g.check_call("web_search").is_none(),
            "successful web_search resets consecutive failure counter"
        );
    }

    #[test]
    fn test_success_resets_partial_failure_streak() {
        let mut g = WebSearchGuard::new();
        g.observe_result("web_search", true);
        g.observe_result("web_search", true);
        assert!(g.check_call("web_search").is_none());
        g.observe_result("web_search", false);
        g.observe_result("web_search", true);
        assert!(
            g.check_call("web_search").is_none(),
            "streak after reset of 1 fail must not trip cap"
        );
    }
}
