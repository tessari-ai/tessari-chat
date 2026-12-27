//! Chat chrome helpers for W3: global top bar info, live tok/s display, dropdown overlays and thinking pulse.

pub(crate) mod model;
mod refresh;
pub(crate) mod surface;
pub(crate) mod thinking_pulse;

pub(crate) use surface::popup_surface;

#[cfg(test)]
mod thinking_pulse_window_tests;
#[cfg(test)]
mod window_tests;
