//! Engine adapters: remote OpenAI-compatible clients and managed sidecars.

pub mod attachments;
pub mod basalt;
pub(crate) mod child_group;
mod cloud_anthropic;
mod cloud_anthropic_sse;
mod cloud_anthropic_wire;
mod cloud_chat_common;
mod cloud_http;
mod cloud_models;
mod cloud_models_parse;
mod cloud_openai;
mod echo;
mod install;
#[cfg(test)]
pub(crate) mod install_test_io;
mod llamacpp;
pub(crate) mod managed_paths;
pub mod manifest;
mod manifest_turboquant;
mod mlx;
pub mod mlx_installer;
pub mod mlx_runtime;
pub mod mlx_runtime_io;
mod openai;
pub mod paths;
pub mod qwen4_fast;
mod registry;
pub(crate) mod safe_unpack;
pub mod sidecar;
mod sse;
mod strata;
pub mod strata_catalog;
mod strata_config;
pub mod strata_download;
pub mod strata_download_stream;
pub mod strata_engine;
pub mod strata_group;
pub mod strata_models;
pub mod strata_plan;
mod strata_process;
pub mod strata_python;
mod strata_vision;
mod wire_history;

#[cfg(test)]
mod archive_safety_tests;
#[cfg(test)]
mod cloud_anthropic_loopback_tests;
#[cfg(test)]
mod cloud_anthropic_tests;
#[cfg(test)]
mod cloud_catalog_expansion_tests;
#[cfg(test)]
mod cloud_chat_reliability_tests;
#[cfg(test)]
mod cloud_kimi_c7_tests;
#[cfg(test)]
mod cloud_models_loopback_tests;
#[cfg(test)]
mod cloud_models_tests;
#[cfg(test)]
mod cloud_openai_kimi_issue3_tests;
#[cfg(test)]
mod cloud_openai_loopback_tests;
#[cfg(test)]
mod cloud_openai_tests;
#[cfg(test)]
mod cloud_subscription_loopback_tests;
#[cfg(test)]
pub(crate) mod loopback_testkit;
#[cfg(test)]
mod openai_stream_timeout_tests;
#[cfg(test)]
mod sse_serve_toolcalls_tests;

pub use cloud_anthropic::CloudAnthropicEngine;
pub use cloud_http::{
    build_chat_headers_anthropic, build_chat_headers_openai, build_fetch_headers,
    build_key_check_headers, ensure_not_own_server, key_check_url, models_urls, redact_secret,
    redacted_excerpt, validate_http_base_url, CloudFetchError, CloudTestCategory, CloudTestOutcome,
    CloudTimeouts, ANTHROPIC_VERSION,
};
pub use cloud_models::{fetch_models, test_connection, CloudFetchInput, CloudFetchResult};
pub use cloud_models_parse::extract_models;
pub use cloud_openai::CloudOpenAiEngine;
pub use echo::EchoEngine;
pub use install::{
    install_llamacpp, latest_release, list_releases, remove_install, server_binary_name,
    smoke_version, InstalledLlamaCpp, LlamaCppRelease, ReleaseAsset, ReleaseInfo,
};
pub use llamacpp::LlamaCppEngine;
pub use mlx::{resolve_python, MlxEngine};
pub use mlx_installer::{
    install_mlx_runtime_with, resolve_mlx_runtime, resolve_mlx_runtime_with, MlxInstallOutcome,
};
pub use mlx_runtime::{MlxInstallPlan, MlxPythonInfo, PythonProbe};
pub use mlx_runtime_io::{
    MlxCommandRunner, MlxInstallDeps, MlxRuntimeProbe, ProcessMlxRunner, RealMlxProbe,
};
pub use openai::OpenAiCompatibleEngine;
pub use registry::EngineRegistry;
pub use strata::{resolve_strata, StrataDrafting, StrataEngine, StrataOptions};
pub use wire_history::{decode_tool_turn_record, encode_tool_turn_record, DecodedToolCall};
