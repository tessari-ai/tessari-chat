//! Self-contained GFM pipe-table parsing and GPUI rendering (C14 / CB-14).
//!
//! Streaming and GFM spec notes are cited in the project research note
//! `.bgv/projects/tessari-chat/research/2026-12-31-markdown-table-streaming-notes.md`.

mod column_width;
mod parser;
mod render;

pub(crate) use render::render_markdown_text;

#[cfg(test)]
mod tests;
