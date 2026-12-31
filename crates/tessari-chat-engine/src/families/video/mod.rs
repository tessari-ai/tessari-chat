//! Video model families (`feature = "video"`).
//!
//! Family submodules (Wan T2V, Wan VACE, ...) are added here as they are implemented.

pub mod handoff;
pub mod umt5;
pub mod wan;
pub mod wan_vace;
pub mod wan_vae;

pub use self::handoff::{
    VideoArtifact, VideoBackend, VideoMode, VideoRequest, WanT2VEngine, WanVaceEngine,
};
pub use crate::media_io::container::{extract_video_frame, probe_video, VideoProbe};
