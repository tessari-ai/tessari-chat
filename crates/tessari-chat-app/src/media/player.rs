//! Supervised audio playback behind a typed seam (`afplay` on macOS; fake player in tests).

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub trait AudioPlayback: Send + Sync {
    fn play(&self, item_id: &str, path: &Path) -> Result<(), String>;
    fn stop(&self);
    fn set_loop(&self, enabled: bool);
}

fn spawn_afplay(path: &Path) -> Result<Child, String> {
    let meta =
        std::fs::symlink_metadata(path).map_err(|e| format!("Audio file unreadable: {e}"))?;
    if !meta.is_file() {
        return Err("Audio playback refuses non-regular or symlink paths".to_string());
    }
    Command::new("afplay")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Could not start afplay: {e}"))
}

struct LoopControl {
    stop: Arc<AtomicBool>,
    loop_play: Arc<AtomicBool>,
}

pub struct AfplayPlayer {
    // std Mutex only for short pointer swaps (never across `.await` or blocking wait).
    current: Arc<Mutex<Option<LoopControl>>>,
}

impl Default for AfplayPlayer {
    fn default() -> Self {
        Self {
            current: Arc::new(Mutex::new(None)),
        }
    }
}

fn run_supervised_loop(path: PathBuf, stop: Arc<AtomicBool>, loop_play: Arc<AtomicBool>) {
    while !stop.load(Ordering::Relaxed) {
        let mut child = match spawn_afplay(&path) {
            Ok(c) => c,
            Err(_) => break,
        };
        loop {
            if stop.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => std::thread::park_timeout(Duration::from_millis(100)),
                Err(_) => {
                    let _ = child.kill();
                    return;
                }
            }
        }
        if !loop_play.load(Ordering::Relaxed) {
            break;
        }
    }
}

impl AudioPlayback for AfplayPlayer {
    fn play(&self, _item_id: &str, path: &Path) -> Result<(), String> {
        // Validate file before touching any existing playback state.
        let meta =
            std::fs::symlink_metadata(path).map_err(|e| format!("Audio file unreadable: {e}"))?;
        if !meta.is_file() {
            return Err("Audio playback refuses non-regular or symlink paths".to_string());
        }
        self.stop();
        let control = LoopControl {
            stop: Arc::new(AtomicBool::new(false)),
            loop_play: Arc::new(AtomicBool::new(false)),
        };
        let mut guard = self.current.lock().map_err(|_| "player lock poisoned")?;
        guard.replace(LoopControl {
            stop: Arc::clone(&control.stop),
            loop_play: Arc::clone(&control.loop_play),
        });
        drop(guard);
        let p = path.to_path_buf();
        std::thread::Builder::new()
            .name("media-afplay".to_string())
            .spawn(move || run_supervised_loop(p, control.stop, control.loop_play))
            .map_err(|e| format!("Could not start playback worker: {e}"))?;
        Ok(())
    }

    fn stop(&self) {
        if let Ok(mut guard) = self.current.lock() {
            if let Some(ctrl) = guard.take() {
                ctrl.stop.store(true, Ordering::Relaxed);
            }
        }
    }

    fn set_loop(&self, enabled: bool) {
        if let Ok(guard) = self.current.lock() {
            if let Some(ctrl) = guard.as_ref() {
                ctrl.loop_play.store(enabled, Ordering::Relaxed);
            }
        }
    }
}

pub(crate) fn handle_audio_effect(
    player: &Arc<dyn AudioPlayback>,
    effect: &tessari_chat_ui::views::media::effects::MediaEffect,
) -> Result<(), String> {
    use tessari_chat_ui::views::media::effects::MediaEffect;
    match effect {
        MediaEffect::ToggleAudioPlayback { item_id, path } => player.play(item_id, path),
        MediaEffect::StopAudioPlayback => {
            player.stop();
            Ok(())
        }
        MediaEffect::SetPlayerLoop(v) => {
            player.set_loop(*v);
            Ok(())
        }
        _ => Err("unsupported audio playback effect".to_string()),
    }
}

#[cfg(test)]
#[derive(Default)]
pub struct FakePlayer {
    pub state: Mutex<FakePlayerState>,
}

#[cfg(test)]
#[derive(Default, Debug, PartialEq, Eq)]
pub struct FakePlayerState {
    pub played: Vec<String>,
    pub stops: u32,
    pub loop_play: bool,
}

#[cfg(test)]
impl AudioPlayback for FakePlayer {
    fn play(&self, item_id: &str, _path: &Path) -> Result<(), String> {
        if let Ok(mut s) = self.state.lock() {
            s.played.push(item_id.to_string());
        }
        Ok(())
    }
    fn stop(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.stops = s.stops.saturating_add(1);
        }
    }
    fn set_loop(&self, enabled: bool) {
        if let Ok(mut s) = self.state.lock() {
            s.loop_play = enabled;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_player_routes_play_stop_loop_via_handle_audio_effect() -> Result<(), String> {
        let fake = Arc::new(FakePlayer::default());
        let player: Arc<dyn AudioPlayback> = fake.clone();
        handle_audio_effect(
            &player,
            &tessari_chat_ui::views::media::effects::MediaEffect::ToggleAudioPlayback {
                item_id: "clip-a".into(),
                path: std::path::PathBuf::from("unused-fake-path.wav"),
            },
        )?;
        handle_audio_effect(
            &player,
            &tessari_chat_ui::views::media::effects::MediaEffect::SetPlayerLoop(true),
        )?;
        handle_audio_effect(
            &player,
            &tessari_chat_ui::views::media::effects::MediaEffect::StopAudioPlayback,
        )?;
        let g = fake.state.lock().map_err(|e| e.to_string())?;
        assert_eq!(g.played, vec!["clip-a".to_string()]);
        assert_eq!(g.stops, 1);
        assert!(g.loop_play);
        Ok(())
    }

    #[test]
    fn audio_loop_stays_out_of_engine_audio_payload() -> Result<(), String> {
        use tessari_chat_ui::views::media::messages::MediaMsg;
        use tessari_chat_ui::views::media::model::MediaStudioModel;
        use tessari_chat_ui::views::media::update::update;

        let mut m = MediaStudioModel {
            mode: tessari_chat_ui::views::media::model::StudioMode::Music,
            ..Default::default()
        };
        let _ = update(&mut m, MediaMsg::AudioLoopToggled(true));
        assert!(m.audio_loop);
        m.draft_mut().prompt = "lofi beat".to_string();
        m.draft_mut().lyrics = "la la".to_string();
        let plugin = tessari_chat_engine::families::builtin_plugins()
            .into_iter()
            .find(|p| p.descriptor().modality == tessari_chat_engine::contract::Modality::Audio)
            .ok_or_else(|| "no built-in audio plugin available".to_string())?;
        let job = tessari_chat_ui::views::media::jobbuild::job_from_draft(
            m.draft(),
            m.mode,
            plugin.descriptor(),
            "job-loop-check",
            77,
            Vec::new(),
        )?;
        let serialized = format!("{:?}", job.spec);
        assert!(
            !serialized.to_ascii_lowercase().contains("loop"),
            "{serialized}"
        );
        Ok(())
    }
}
