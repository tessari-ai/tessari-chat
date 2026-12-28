// Internal shared store types.

/// Which engine family serves a model file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadRoute {
    /// GGUF single file → managed llama-server.
    LlamaCpp,
    /// Safetensors file or model directory → mlx_lm.server sidecar.
    Mlx,
    /// `.strata` pack (or Strata-compatible GGUF) → Strata control CLI.
    Strata,
    /// qwen4_fast `.q4iq` multi-file pack root directory.
    Qwen4Fast,
    /// Basalt `.basalt` pack file served by Basalt sidecar.
    Basalt,
}

/// Streams one agent round, forwarding events live. Returns a typed
/// `RoundOutcome` with protocol tool calls, unread-marker flag, finish reason
/// and usage, or the engine's error string.
#[derive(Default)]
pub(crate) struct RoundAccum {
    pub(crate) text: String,
    pub(crate) reasoning: String,
    pub(crate) saw_output: bool,
}

/// Storage + engine port implementation injected into the UI.
/// One pending write-tool approval slot entry.
pub(crate) struct PendingApproval {
    pub(crate) id: String,
    pub(crate) chat_key: String,
    pub(crate) name: String,
    pub(crate) sender: tokio::sync::oneshot::Sender<bool>,
}

/// One pending `ask_user_question` call: (request id, answer batch sender back to worker).
pub(crate) type PendingUserQuestion = (
    String,
    tokio::sync::oneshot::Sender<Vec<tessari_chat_ui::UserQuestionAnswer>>,
);

/// One applied history compaction: messages older than `keep_from` are
/// dropped from the engine-visible history and replaced by an ephemeral
/// system note carrying `summary`.
#[derive(Debug, Clone)]
pub(crate) struct Compaction {
    /// Model-written summary of the compacted part.
    pub(crate) summary: String,
    /// Messages at or after this timestamp stay visible.
    pub(crate) keep_from: std::time::SystemTime,
}
