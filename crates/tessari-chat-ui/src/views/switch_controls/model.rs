//! Pure placement and segment model for the `Chat | Coding` switch and iOS switch.

use tessari_chat_core::chats::ChatMode;

pub(crate) const IOS_SWITCH_W: f32 = 44.0;
pub(crate) const IOS_SWITCH_H: f32 = 26.0;
pub(crate) const IOS_KNOB: f32 = 20.0;
pub(crate) const CHAT_MODE_TRACK_W: f32 = 184.0;
pub(crate) const CHAT_MODE_TRACK_H: f32 = 32.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SwitchPlacement {
    TopBar,
    Center,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SegmentSpec {
    pub label: &'static str,
    pub id: &'static str,
    pub sel: &'static str,
    pub aria: &'static str,
    pub target: ChatMode,
}

pub(crate) const CHAT_SEGMENT: SegmentSpec = SegmentSpec {
    label: "Chat",
    id: "chat-mode-chat",
    sel: "chat-mode-chat",
    aria: "Chat mode (hooks disabled)",
    target: ChatMode::Chat,
};

pub(crate) const CODING_SEGMENT: SegmentSpec = SegmentSpec {
    label: "Coding",
    id: "chat-mode-coding",
    sel: "chat-mode-coding",
    aria: "Coding mode (hooks enabled)",
    target: ChatMode::Coding,
};

pub(crate) fn chat_mode_switch_placement(message_count: Option<usize>) -> SwitchPlacement {
    if message_count.unwrap_or(0) > 0 {
        SwitchPlacement::TopBar
    } else {
        SwitchPlacement::Center
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_is_top_bar_only_when_chat_has_messages() {
        assert_eq!(chat_mode_switch_placement(Some(3)), SwitchPlacement::TopBar);
        assert_eq!(chat_mode_switch_placement(Some(1)), SwitchPlacement::TopBar);
        assert_eq!(chat_mode_switch_placement(Some(0)), SwitchPlacement::Center);
        assert_eq!(chat_mode_switch_placement(None), SwitchPlacement::Center);
    }

    #[test]
    fn segments_are_distinct_left_chat_right_coding_and_metrics_fixed() {
        assert_eq!(CHAT_SEGMENT.label, "Chat");
        assert_eq!(CODING_SEGMENT.label, "Coding");
        assert_eq!(CHAT_SEGMENT.target, ChatMode::Chat);
        assert_eq!(CODING_SEGMENT.target, ChatMode::Coding);
        assert_ne!(CHAT_SEGMENT.id, CODING_SEGMENT.id);
        assert_ne!(CHAT_SEGMENT.sel, CODING_SEGMENT.sel);
        assert_ne!(CHAT_SEGMENT.aria, CODING_SEGMENT.aria);
        assert_eq!(IOS_SWITCH_W, 44.0);
        assert_eq!(IOS_SWITCH_H, 26.0);
        assert_eq!(IOS_KNOB, 20.0);
        assert_eq!(CHAT_MODE_TRACK_W, 184.0);
        assert_eq!(CHAT_MODE_TRACK_H, 32.0);
    }
}
