//! Cluster SFX-G phase orchestration seam and staged-rename WAV/sidecar writer tests.

use std::path::{Path, PathBuf};

use crate::cancel::CancelToken;
use crate::error::Error;

use super::config::StableAudioConfig;
use super::pipeline::{run_sfx_phases, SfxPhaseHooks, SfxPhaseState};
use super::request::SfxRequest;
use super::sidecar::{write_sfx_outputs_atomic, SfxSidecarRecord};

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct FakeSfxHooks {
    pub cancel_handle: Option<CancelToken>,
    pub cancel_in_sample: bool,
    pub calls: Vec<String>,
    pub events: Vec<&'static str>,
    pub seen_req_durations: Vec<f64>,
    pub seen_state_durations: Vec<f64>,
    pub t5_loaded: bool,
    pub t5_dropped: bool,
    pub dit_loaded: bool,
    pub dit_dropped: bool,
    pub same_loaded: bool,
    pub out_dir: PathBuf,
}

impl FakeSfxHooks {
    fn new(out_dir: &Path) -> Self {
        Self {
            cancel_handle: None,
            cancel_in_sample: false,
            calls: Vec::new(),
            events: Vec::new(),
            seen_req_durations: Vec::new(),
            seen_state_durations: Vec::new(),
            t5_loaded: false,
            t5_dropped: false,
            dit_loaded: false,
            dit_dropped: false,
            same_loaded: false,
            out_dir: out_dir.to_path_buf(),
        }
    }
}

impl SfxPhaseHooks for FakeSfxHooks {
    fn condition(
        &mut self,
        _req: &SfxRequest,
        _cfg: &StableAudioConfig,
        _state: &mut SfxPhaseState,
    ) -> crate::error::Result<()> {
        self.calls.push("condition".to_string());
        self.t5_loaded = true;
        self.events.push("t5_load");
        Ok(())
    }

    fn sample(
        &mut self,
        req: &SfxRequest,
        _cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> crate::error::Result<()> {
        self.calls.push("sample".to_string());
        if self.t5_loaded {
            self.t5_loaded = false;
            self.t5_dropped = true;
            self.events.push("t5_drop");
        }
        self.dit_loaded = true;
        self.events.push("dit_load");
        self.seen_req_durations.push(req.duration_sec);
        self.seen_state_durations.push(state.duration_sec);
        state.audio_samples = vec![0.2, -0.2, 0.3, -0.3];
        if self.cancel_in_sample {
            if let Some(c) = &self.cancel_handle {
                c.cancel();
            }
        }
        Ok(())
    }

    fn decode(
        &mut self,
        _req: &SfxRequest,
        _cfg: &StableAudioConfig,
        _state: &mut SfxPhaseState,
    ) -> crate::error::Result<()> {
        self.calls.push("decode".to_string());
        if self.dit_loaded {
            self.dit_loaded = false;
            self.dit_dropped = true;
            self.events.push("dit_drop");
        }
        self.same_loaded = true;
        self.events.push("same_load");
        Ok(())
    }

    fn write(
        &mut self,
        req: &SfxRequest,
        cfg: &StableAudioConfig,
        state: &mut SfxPhaseState,
    ) -> crate::error::Result<()> {
        self.calls.push("write".to_string());
        self.events.push("write");
        let mut rec = SfxSidecarRecord {
            prompt: req.prompt.clone(),
            duration_sec: state.duration_sec,
            requested_duration_sec: req.duration_sec,
            seed: 42,
            ..Default::default()
        };
        let samples = if state.audio_samples.is_empty() {
            vec![0.1f32; 64]
        } else {
            state.audio_samples.clone()
        };
        let (art, r2) =
            write_sfx_outputs_atomic(&self.out_dir, &samples, cfg.sample_rate, 2, rec.clone())?;
        rec.sha256_wav = r2.sha256_wav;
        state.artifact = Some(art);
        state.sidecar = Some(rec);
        Ok(())
    }
}

fn pos_of(events: &[&'static str], target: &str) -> usize {
    events
        .iter()
        .position(|e| *e == target)
        .unwrap_or(usize::MAX)
}

#[test]
fn run_sfx_phases_order_drop_before_load_and_exact_durations() -> Res<()> {
    let cfg = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    for dur in [5.0f64, 10.0, 33.25] {
        let dir = std::env::temp_dir().join(format!("sfx-pipe-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir)?;
        let mut hooks = FakeSfxHooks::new(&dir);
        let mut req = SfxRequest::default_for_prompt("bright chime");
        req.duration_sec = dur;
        req.seed = crate::job::SeedSpec::Fixed(42);
        let cancel = CancelToken::new();

        let st = run_sfx_phases(&mut hooks, &req, &cfg, &cancel)?;
        let expected_completed: Vec<String> = ["condition", "sample", "decode", "write"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            st.completed, expected_completed,
            "phase completion order must be condition->sample->decode->write"
        );
        assert_eq!(
            hooks.seen_req_durations,
            vec![dur],
            "sampler hook must see exact req.duration_sec, never 120"
        );
        assert_eq!(hooks.seen_state_durations, vec![dur]);
        assert!(hooks.t5_dropped && hooks.dit_dropped && hooks.same_loaded);
        assert!(
            pos_of(&hooks.events, "t5_drop") < pos_of(&hooks.events, "dit_load"),
            "T5 must drop before DiT load: {:?}",
            hooks.events
        );
        assert!(
            pos_of(&hooks.events, "dit_drop") < pos_of(&hooks.events, "same_load"),
            "DiT must drop before SAME load: {:?}",
            hooks.events
        );
        assert!(st.artifact.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
    Ok(())
}

#[test]
fn run_sfx_phases_cancel_after_sampler_and_pre_cancel() -> Res<()> {
    let cfg = StableAudioConfig::from_json_bytes(include_bytes!("fixtures/model_config.json"))?;
    let dir = std::env::temp_dir().join(format!("sfx-cancel-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;
    let cancel = CancelToken::new();

    let mut hooks = FakeSfxHooks::new(&dir);
    hooks.cancel_in_sample = true;
    hooks.cancel_handle = Some(cancel.clone());
    let req = SfxRequest::default_for_prompt("wind");
    let res = run_sfx_phases(&mut hooks, &req, &cfg, &cancel);
    assert!(
        matches!(res, Err(Error::Cancelled)),
        "cancel after sampler must return Error::Cancelled"
    );
    assert_eq!(
        hooks.calls,
        vec!["condition".to_string(), "sample".to_string()],
        "decode/write hooks must never run after cancel"
    );
    assert_eq!(
        std::fs::read_dir(&dir)?.count(),
        0,
        "cancelled run must leave zero files in output dir"
    );

    let cancel_pre = CancelToken::new();
    cancel_pre.cancel();
    let mut hooks_pre = FakeSfxHooks::new(&dir);
    let res_pre = run_sfx_phases(&mut hooks_pre, &req, &cfg, &cancel_pre);
    assert!(matches!(res_pre, Err(Error::Cancelled)));
    assert!(
        hooks_pre.calls.is_empty(),
        "pre-cancelled must not start any phase"
    );
    assert_eq!(std::fs::read_dir(&dir)?.count(), 0);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
