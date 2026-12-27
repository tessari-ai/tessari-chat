//! Bounded self-terminating idle tok/s refresh task for live stream displays.

use std::time::Duration;

use gpui::Context;

use super::model::ms_until_tps_idle_refresh;
use crate::views::stats::now_millis;
use crate::views::RootView;

impl RootView {
    pub(crate) fn schedule_tps_idle_refresh(&mut self, cx: &mut Context<Self>) {
        self.tps_refresh_seq = self.tps_refresh_seq.saturating_add(1);
        let seq = self.tps_refresh_seq;
        let Some(reply) = self.state.streaming.as_ref() else {
            return;
        };
        let turn_anchor = reply.started_millis;
        let Some(ms) = ms_until_tps_idle_refresh(reply.last_token_millis, now_millis()) else {
            return;
        };
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(ms))
                .await;
            let _ = this.update(&mut *cx, |this, cx| {
                if this.tps_refresh_seq != seq {
                    return;
                }
                let Some(r) = this.state.streaming.as_ref() else {
                    cx.notify();
                    return;
                };
                if r.started_millis != turn_anchor {
                    return;
                }
                let now = now_millis();
                if ms_until_tps_idle_refresh(r.last_token_millis, now).is_none() {
                    cx.notify();
                } else {
                    this.schedule_tps_idle_refresh(cx);
                }
            });
        })
        .detach();
    }
}
