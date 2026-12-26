//! Readiness-aware pull and push document polling for `LspSession`.

use serde_json::json;

use super::diagnostics::{parse_pull_envelope, CheckStatus, DiagnosticItem, DocumentCheckOutcome};
use super::error::{LspError, LspResult};
use super::session::{LspSession, MAX_TRACKED_URIS};

impl LspSession {
    pub(super) async fn pull_until_ready(
        &self,
        uri: &str,
        gen_before: u64,
        refresh_before: u64,
        push_before: u64,
        deadline: tokio::time::Instant,
    ) -> LspResult<DocumentCheckOutcome> {
        let pull_params = json!({"textDocument": {"uri": uri}});
        let mut last_progress_gen = gen_before;
        let mut quiet_since: Option<tokio::time::Instant> = None;
        let refresh_mark = refresh_before;
        let mut progress_rx = self.shared.progress_tx.subscribe();
        let mut refresh_rx = self.shared.refresh_tx.subscribe();
        let mut push_rx = self.shared.push_tx.subscribe();
        let mut close_rx = self.shared.close_tx.subscribe();

        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            let req_budget = remaining.min(self.shared.timeouts.request);
            match self
                .request("textDocument/diagnostic", &pull_params, req_budget)
                .await
            {
                Ok(body) => {
                    let (unchanged, items) = parse_pull_envelope(&body)?;
                    if !unchanged && !items.is_empty() {
                        self.cache_last_good(uri, &items);
                        return Ok(DocumentCheckOutcome {
                            status: CheckStatus::Ready,
                            items,
                        });
                    }
                    let active = self.active_tokens_inner();
                    let pg_now = *self.shared.progress_tx.borrow();
                    if active > 0 || pg_now != last_progress_gen {
                        quiet_since = None;
                        last_progress_gen = pg_now;
                    }
                    let rf_now = *self.shared.refresh_tx.borrow();
                    if active == 0 && rf_now != refresh_mark {
                        return Ok(DocumentCheckOutcome {
                            status: CheckStatus::Clean,
                            items: Vec::new(),
                        });
                    }
                    if *push_rx.borrow() != push_before {
                        if let Some(pushed) = self
                            .shared
                            .push_items
                            .lock()
                            .ok()
                            .and_then(|m| m.get(uri).cloned())
                        {
                            if !pushed.is_empty() {
                                self.cache_last_good(uri, &pushed);
                                return Ok(DocumentCheckOutcome {
                                    status: CheckStatus::Ready,
                                    items: pushed,
                                });
                            }
                            return Ok(DocumentCheckOutcome {
                                status: CheckStatus::Clean,
                                items: Vec::new(),
                            });
                        }
                    }
                    if active == 0 {
                        let now = tokio::time::Instant::now();
                        let since = *quiet_since.get_or_insert(now);
                        if now.saturating_duration_since(since) >= self.shared.timeouts.pull_settle
                        {
                            return Ok(DocumentCheckOutcome {
                                status: CheckStatus::Clean,
                                items: Vec::new(),
                            });
                        }
                    }
                }
                Err(LspError::Closed) => return Err(LspError::Closed),
                Err(e) => {
                    if let Some(cached) = self.last_good_for(uri) {
                        return Ok(DocumentCheckOutcome {
                            status: CheckStatus::Stale,
                            items: cached,
                        });
                    }
                    let transient = match &e {
                        LspError::Timeout { .. } => true,
                        LspError::Rpc { code, .. } => matches!(code, -32802..=-32800),
                        _ => false,
                    };
                    if !transient {
                        return Err(e);
                    }
                }
            }
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            let tick = rem.min(self.shared.timeouts.pull_poll_interval);
            tokio::select! {
                biased;
                _ = close_rx.changed() => return Err(LspError::Closed),
                _ = progress_rx.changed() => {}
                _ = refresh_rx.changed() => {}
                _ = push_rx.changed() => {}
                _ = tokio::time::timeout(tick, std::future::pending::<()>()) => {}
            }
        }
        if let Some(cached) = self.last_good_for(uri) {
            return Ok(DocumentCheckOutcome {
                status: CheckStatus::Stale,
                items: cached,
            });
        }
        Ok(DocumentCheckOutcome {
            status: CheckStatus::PendingTimeout,
            items: Vec::new(),
        })
    }

    pub(super) async fn wait_for_push(
        &self,
        uri: &str,
        push_before: u64,
        prev_push: Option<Vec<DiagnosticItem>>,
        deadline: tokio::time::Instant,
    ) -> LspResult<DocumentCheckOutcome> {
        let mut push_rx = self.shared.push_tx.subscribe();
        let mut close_rx = self.shared.close_tx.subscribe();
        loop {
            if *push_rx.borrow() != push_before {
                if let Some(items) = self
                    .shared
                    .push_items
                    .lock()
                    .ok()
                    .and_then(|m| m.get(uri).cloned())
                {
                    if items.is_empty() {
                        return Ok(DocumentCheckOutcome {
                            status: CheckStatus::Clean,
                            items: Vec::new(),
                        });
                    }
                    self.cache_last_good(uri, &items);
                    return Ok(DocumentCheckOutcome {
                        status: CheckStatus::Ready,
                        items,
                    });
                }
            }
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            let tick = rem.min(self.shared.timeouts.pull_poll_interval);
            tokio::select! {
                biased;
                _ = close_rx.changed() => return Err(LspError::Closed),
                _ = push_rx.changed() => {}
                _ = tokio::time::timeout(tick, std::future::pending::<()>()) => {}
            }
        }
        if let Some(prev) = prev_push.filter(|v| !v.is_empty()) {
            return Ok(DocumentCheckOutcome {
                status: CheckStatus::Stale,
                items: prev,
            });
        }
        if let Some(cached) = self.last_good_for(uri) {
            return Ok(DocumentCheckOutcome {
                status: CheckStatus::Stale,
                items: cached,
            });
        }
        Ok(DocumentCheckOutcome {
            status: CheckStatus::PendingTimeout,
            items: Vec::new(),
        })
    }

    pub(super) fn cache_last_good(&self, uri: &str, items: &[DiagnosticItem]) {
        if let Ok(mut m) = self.shared.last_good.lock() {
            if m.len() >= MAX_TRACKED_URIS && !m.contains_key(uri) {
                if let Some(k) = m.keys().next().cloned() {
                    m.remove(&k);
                }
            }
            m.insert(uri.to_string(), items.to_vec());
        }
    }

    pub(super) fn last_good_for(&self, uri: &str) -> Option<Vec<DiagnosticItem>> {
        self.shared
            .last_good
            .lock()
            .ok()
            .and_then(|m| m.get(uri).cloned())
            .filter(|v| !v.is_empty())
    }

    pub(crate) fn active_tokens_inner(&self) -> usize {
        self.shared
            .progress_tokens
            .lock()
            .map(|s| s.len())
            .unwrap_or(0)
    }
}
