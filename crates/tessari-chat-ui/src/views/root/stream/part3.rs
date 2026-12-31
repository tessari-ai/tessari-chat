//! Stream slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

pub(crate) fn stream_event_to_message(
    event: std::result::Result<StreamEvent, String>,
) -> (Message, bool) {
    match event {
        Ok(StreamEvent::Token(delta)) => (Message::ReplyToken { delta }, false),
        Ok(StreamEvent::Reasoning(delta)) => (Message::ReplyReasoning { delta }, false),
        Ok(StreamEvent::ToolApproval {
            id,
            name,
            arguments,
        }) => (
            Message::ToolApproval {
                id,
                name,
                arguments,
            },
            false,
        ),
        Ok(StreamEvent::TodoList(tasks)) => (Message::TodoList(tasks), false),
        Ok(StreamEvent::TerminalChatLocked { chat_id, reason }) => (
            Message::TerminalChatLockState {
                chat_id,
                reason: Some(reason),
            },
            false,
        ),
        Ok(StreamEvent::TodoListFor { chat_id, tasks }) => {
            (Message::TodoListForChat { chat_id, tasks }, false)
        }
        Ok(StreamEvent::UserQuestion(prompt)) => (Message::UserQuestionReceived(prompt), false),
        Ok(StreamEvent::Usage {
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
        }) => (
            Message::ReplyUsage {
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
            },
            false,
        ),
        Ok(StreamEvent::Chat(chat)) => (Message::ChatUpserted(chat), false),
        Ok(StreamEvent::ToolCall {
            name,
            target,
            arguments,
        }) => (
            Message::ReplyTool {
                name,
                target,
                arguments,
            },
            false,
        ),
        Ok(StreamEvent::ToolFinished {
            name,
            output,
            failed,
        }) => (
            Message::ReplyToolFinished {
                name,
                output,
                failed,
            },
            false,
        ),
        Ok(StreamEvent::ToolDraft {
            index,
            name,
            target,
            bytes,
            lines,
            tail,
        }) => (
            Message::ReplyToolDraft {
                index,
                name,
                target,
                bytes,
                lines,
                tail,
            },
            false,
        ),
        Ok(StreamEvent::SupportedEfforts(levels)) => (Message::SupportedEfforts(levels), false),
        Ok(StreamEvent::ContextFill { used_pct, action }) => {
            (Message::ContextFill { used_pct, action }, false)
        }
        Ok(StreamEvent::CompactionStatus(status)) => (Message::CompactionStatus(status), false),
        Ok(StreamEvent::PluginHookNotice(text)) => (Message::SkillStatusNotice(Some(text)), false),
        Ok(StreamEvent::SteeredTexts { chat_id, texts }) => {
            (Message::SteeredQueueTexts { chat_id, texts }, false)
        }
        Err(error) => (Message::Error(error), true),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn tasks_bar_stream_todo_list_for_keeps_explicit_chat_id() {
        let cid = tessari_chat_types::ChatId::new();
        let (msg, is_err) = super::stream_event_to_message(Ok(super::StreamEvent::TodoListFor {
            chat_id: cid,
            tasks: Vec::new(),
        }));
        assert!(!is_err);
        assert!(matches!(msg, super::Message::TodoListForChat { chat_id, .. } if chat_id == cid));
    }
}
