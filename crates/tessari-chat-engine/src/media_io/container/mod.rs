//! Safe local container `ffmpeg`/`ffprobe` argv IO with path and protocol allowlists.

mod argv;
mod decode;
mod encode;
mod png;
mod probe;
mod runner;
mod validate;

#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod path_tests;
#[cfg(test)]
mod tests;

pub use self::argv::{Mp4Codec, DEFAULT_MAX_RAW_BYTES, FFMPEG_BIN, FFPROBE_BIN};
pub use self::decode::{decode_video_rgb, extract_frame, extract_video_frame, DecodedVideo};
pub use self::encode::{choose_mp4_codec, probe_encoders, EncoderAvailability, VideoEncoder};
pub use self::png::{
    rgb_frame_from_bytes, save_poster_and_thumb, write_poster_and_thumb_from_frame, write_rgb_png,
};
pub use self::probe::{probe_video, VideoProbe};
pub use self::validate::{validate_lattice_frames, validate_local_input_path};
