//! Virtualized transcript scroll handle bridge (`gpui::ListState` + compatible `ScrollHandle` methods).

use gpui::{ListState, Pixels, Point};

use crate::tool_blocks::TurnBlock;

/// One virtualized row in the transcript list.
#[derive(Clone)]
pub(crate) enum ChatListEntry {
    /// Historical turn block (thinking, text or tool group).
    Turn(TurnBlock),
    /// Optimistic pending user bubble.
    PendingUser,
    /// Live streaming turn blocks.
    LiveTurn,
}

/// Adapter exposing `ScrollHandle`-like pixel metrics over virtualized `ListState`.
#[derive(Clone)]
pub(crate) struct ChatScrollHandle {
    list: ListState,
}

impl ChatScrollHandle {
    pub fn new(list: ListState) -> Self {
        Self { list }
    }

    #[cfg(test)]
    pub fn max_offset(&self) -> Point<Pixels> {
        self.list.max_offset_for_scrollbar()
    }

    #[cfg(test)]
    pub fn offset(&self) -> Point<Pixels> {
        self.list.scroll_px_offset_for_scrollbar()
    }

    pub fn set_offset(&self, point: Point<Pixels>) {
        self.list.set_offset_from_scrollbar(point);
    }

    pub fn scroll_to_bottom(&self) {
        self.list.scroll_to_end();
    }
}
