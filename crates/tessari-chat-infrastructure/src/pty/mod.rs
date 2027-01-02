//! POSIX PTY process wrapper (macOS) using existing `libc`.

mod session;
mod sys;
#[cfg(test)]
mod tests;

pub use session::{PtyEvent, PtyProcess};
