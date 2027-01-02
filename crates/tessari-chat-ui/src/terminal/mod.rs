//! Interactive system terminal model, ports and pane view (`C22`).

pub(crate) mod ansi;
pub(crate) mod pane;
pub mod port;
pub(crate) mod state;
#[cfg(test)]
mod tests;
