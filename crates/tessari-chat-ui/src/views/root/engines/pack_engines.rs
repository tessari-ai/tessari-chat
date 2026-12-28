//! RootView handlers for qwen4_fast/Basalt cards, pack downloads and Remote URL presets.

use super::*;

impl RootView {
    pub(crate) fn refresh_q4fast_status(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let res = store.q4fast_engine_status().await;
            let _ = this.update(&mut *cx, |this, cx| {
                match res {
                    Ok((installed, version)) => {
                        this.state.q4fast_installed = installed;
                        this.state.q4fast_version = version;
                    }
                    Err(error) => {
                        this.state.q4fast_note = format!("! qwen4_fast status failed: {error}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn refresh_basalt_status(&self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let res = store.basalt_engine_status().await;
            let _ = this.update(&mut *cx, |this, cx| {
                match res {
                    Ok((installed, version, note)) => {
                        this.state.basalt_installed = installed;
                        this.state.basalt_version = version;
                        if this.state.basalt_note.is_empty() || note.starts_with("Basalt runs") {
                            this.state.basalt_note = note;
                        }
                    }
                    Err(error) => {
                        this.state.basalt_note = format!("! Basalt status failed: {error}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn install_q4fast(&mut self, cx: &mut Context<Self>) {
        if self.state.engine_busy {
            return;
        }
        self.state.q4fast_note = "Installing qwen4_fast...".to_string();
        self.state.q4fast_update_available = None;
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.install_q4fast_engine().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx);
                match result {
                    Ok(label) => this.state.q4fast_note = label,
                    Err(error) => {
                        this.state.q4fast_note = format!("! {error}");
                    }
                }
                cx.notify();
                this.refresh_q4fast_status(cx);
            });
        })
        .detach();
    }

    pub(crate) fn check_q4fast_updates(&mut self, cx: &mut Context<Self>) {
        if self.state.engine_busy {
            return;
        }
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.check_q4fast_engine_update().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx);
                match result {
                    Ok((has_update, current, available)) if has_update => {
                        this.state.q4fast_note =
                            format!("Update available: {available} (installed {current})");
                        this.state.q4fast_update_available = Some(available);
                    }
                    Ok(_) => {
                        this.state.q4fast_note = "Up to date".to_string();
                        this.state.q4fast_update_available = None;
                    }
                    Err(error) => {
                        this.state.q4fast_update_available = None;
                        this.state.q4fast_note = format!("! Check for updates failed: {error}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn install_basalt(&mut self, cx: &mut Context<Self>) {
        if self.state.engine_busy {
            return;
        }
        self.state.basalt_note = "Installing Basalt...".to_string();
        self.state.basalt_update_available = None;
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.install_basalt_engine().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx);
                match result {
                    Ok(label) => this.state.basalt_note = label,
                    Err(error) => this.state.basalt_note = format!("! {error}"),
                }
                cx.notify();
                this.refresh_basalt_status(cx);
            });
        })
        .detach();
    }

    pub(crate) fn check_basalt_updates(&mut self, cx: &mut Context<Self>) {
        if self.state.engine_busy {
            return;
        }
        self.dispatch(Message::EngineBusy(true), cx);
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let result = store.check_basalt_engine_update().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::EngineBusy(false), cx);
                match result {
                    Ok((has_update, current, available)) if has_update => {
                        this.state.basalt_note =
                            format!("Update available: {available} (installed {current})");
                        this.state.basalt_update_available = Some(available);
                    }
                    Ok(_) => {
                        this.state.basalt_note = "Up to date".to_string();
                        this.state.basalt_update_available = None;
                    }
                    Err(error) => {
                        this.state.basalt_update_available = None;
                        this.state.basalt_note = format!("! Check for updates failed: {error}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn apply_remote_url_preset(
        &mut self,
        url: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let owned = url.to_string();
        self.remote_url_input
            .update(cx, |input, cx| input.set_value(owned, window, cx));
        cx.notify();
    }
}
