//! Player port trait, pure player controller seam and file metadata.

use std::path::{Path, PathBuf};

use super::model::PlayerState;

/// Backend playback seam (tests pass `FakePlayerPort`; UI controller never spawns shell strings).
pub trait PlayerPort {
    fn play(&mut self, path: &Path);
    fn pause(&mut self, path: &Path);
    fn stop(&mut self, path: &Path);
    fn seek(&mut self, path: &Path, position_ms: u64);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerAction {
    Toggle,
    SeekBack,
    SeekFwd,
    Stop,
}

/// Default non-spawning UI player port adapter: `PlayerState` drives controls without spawning OS shells.
pub struct UiPlayerPort;

impl PlayerPort for UiPlayerPort {
    fn play(&mut self, _path: &Path) {}
    fn pause(&mut self, _path: &Path) {}
    fn stop(&mut self, _path: &Path) {}
    fn seek(&mut self, _path: &Path, _position_ms: u64) {}
}

pub fn apply_player_action(
    state: &mut PlayerState,
    path: &Path,
    action: PlayerAction,
    port: &mut dyn PlayerPort,
) {
    state.path = Some(path.to_path_buf());
    match action {
        PlayerAction::Toggle => {
            if state.playing {
                state.playing = false;
                port.pause(path);
            } else {
                state.playing = true;
                port.play(path);
            }
        }
        PlayerAction::SeekFwd => {
            state.position_ms = state
                .position_ms
                .saturating_add(2_500)
                .min(state.duration_ms.max(1));
            port.seek(path, state.position_ms);
        }
        PlayerAction::SeekBack => {
            state.position_ms = state.position_ms.saturating_sub(2_500);
            port.seek(path, state.position_ms);
        }
        PlayerAction::Stop => {
            state.playing = false;
            state.position_ms = 0;
            port.stop(path);
        }
    }
}

#[cfg(test)]
#[derive(Debug, Default)]
pub struct FakePlayerPort {
    pub calls: Vec<String>,
}

#[cfg(test)]
impl PlayerPort for FakePlayerPort {
    fn play(&mut self, _path: &Path) {
        self.calls.push("play".to_string());
    }
    fn pause(&mut self, _path: &Path) {
        self.calls.push("pause".to_string());
    }
    fn stop(&mut self, _path: &Path) {
        self.calls.push("stop".to_string());
    }
    fn seek(&mut self, _path: &Path, position_ms: u64) {
        self.calls.push(format!("seek:{position_ms}"));
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileInfo {
    pub name: String,
    pub ext: String,
    pub size_bytes: u64,
    pub dimensions: Option<(u32, u32)>,
}

pub fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let sig: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.get(0..8)? != sig || bytes.get(12..16)? != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes(bytes.get(16..20)?.try_into().ok()?);
    let h = u32::from_be_bytes(bytes.get(20..24)?.try_into().ok()?);
    Some((w, h))
}

pub fn file_info(path: &Path) -> Result<FileInfo, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("metadata unavailable: {e}"))?;
    if !meta.is_file() {
        return Err("not a regular file".to_string());
    }
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let ext = path
        .extension()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let dimensions = if ext == "png" && meta.len() <= 32 * 1024 * 1024 {
        std::fs::read(path).ok().and_then(|b| png_dimensions(&b))
    } else {
        None
    };
    Ok(FileInfo {
        name,
        ext,
        size_bytes: meta.len(),
        dimensions,
    })
}

pub fn export_copy(src: &Path, dest_dir: &Path) -> Result<PathBuf, String> {
    let meta = std::fs::metadata(src).map_err(|e| format!("source unavailable: {e}"))?;
    if !meta.is_file() || meta.len() > 128 * 1024 * 1024 {
        return Err("source is not a regular file within size limit".to_string());
    }
    std::fs::create_dir_all(dest_dir).map_err(|e| format!("cannot create export dir: {e}"))?;
    let name = src
        .file_name()
        .ok_or_else(|| "source has no file name".to_string())?;
    let dest = dest_dir.join(name);
    std::fs::copy(src, &dest).map_err(|e| format!("export copy failed: {e}"))?;
    Ok(dest)
}
