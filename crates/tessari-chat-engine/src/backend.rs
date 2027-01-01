//! Backend-neutral media session trait and typed session wrapper.

use crate::cancel::CancelToken;
use crate::contract::{FamilyId, JobRequest, Modality, RunOutcome};
use crate::error::{Error, Result};
use crate::progress::ProgressSink;
use crate::registry::ModelInstance;

/// Object-safe backend interface driven by the session host worker.
pub trait MediaBackend {
    fn descriptor_id(&self) -> &str;
    fn family_id(&self) -> &FamilyId;
    fn modality(&self) -> Modality;
    fn estimated_resident_bytes(&self) -> u64;
    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome>;
}

/// Concrete session wrapping a loaded `ModelInstance` with explicit model identity.
pub struct MediaModelSession {
    model_id: String,
    family_id: FamilyId,
    modality: Modality,
    inner: Box<dyn ModelInstance>,
}

impl MediaModelSession {
    pub fn new(
        model_id: impl Into<String>,
        modality: Modality,
        inner: Box<dyn ModelInstance>,
    ) -> Result<Self> {
        if let Some(t) = inner.capabilities().available_tasks.first() {
            if t.modality() != modality {
                return Err(Error::validation(
                    "session modality mismatches instance available task modality",
                ));
            }
        }
        Ok(Self {
            model_id: model_id.into(),
            family_id: inner.family_id().clone(),
            modality,
            inner,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}

impl MediaBackend for MediaModelSession {
    fn descriptor_id(&self) -> &str {
        &self.model_id
    }

    fn family_id(&self) -> &FamilyId {
        &self.family_id
    }

    fn modality(&self) -> Modality {
        self.modality
    }

    fn estimated_resident_bytes(&self) -> u64 {
        self.inner.resident_bytes()
    }

    fn run(
        &mut self,
        request: &JobRequest,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<RunOutcome> {
        self.inner.run(request, cancel, progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{JobPayload, RuntimeCapabilities, SfxParams, TaskKind};
    use crate::job::{JobId, SeedSpec};

    struct FakeInst {
        id: FamilyId,
        caps: RuntimeCapabilities,
    }

    impl ModelInstance for FakeInst {
        fn family_id(&self) -> &FamilyId {
            &self.id
        }
        fn capabilities(&self) -> &RuntimeCapabilities {
            &self.caps
        }
        fn resident_bytes(&self) -> u64 {
            1234
        }
        fn run(
            &mut self,
            request: &JobRequest,
            cancel: &CancelToken,
            _progress: &mut dyn ProgressSink,
        ) -> Result<RunOutcome> {
            if cancel.is_cancelled() {
                return Ok(RunOutcome::Cancelled {
                    completed: Vec::new(),
                });
            }
            assert_eq!(request.family_id, self.id);
            Err(Error::conflict("inner-backend-invoked-marker"))
        }
    }

    #[test]
    fn media_model_session_delegates_run_and_cancel_and_modality_guard() -> Result<()> {
        fn assert_send<T: Send>() {}
        assert_send::<candle_core::Tensor>();
        assert_send::<Box<dyn MediaBackend + Send>>();
        let id = FamilyId::new("stable-audio-sfx")?;
        let caps = RuntimeCapabilities {
            available_tasks: vec![TaskKind::SoundEffect],
            max_batch: 1,
            supports_cancel: true,
        };
        let wrong = MediaModelSession::new(
            "m",
            Modality::Image,
            Box::new(FakeInst {
                id: id.clone(),
                caps: caps.clone(),
            }),
        );
        assert!(wrong.is_err());

        let mut sess = MediaModelSession::new(
            "stable-audio-3-small-sfx",
            Modality::Audio,
            Box::new(FakeInst { id, caps }),
        )?;
        assert_eq!(
            MediaBackend::descriptor_id(&sess),
            "stable-audio-3-small-sfx"
        );
        assert_eq!(MediaBackend::estimated_resident_bytes(&sess), 1234);
        let req = JobRequest {
            job_id: JobId::parse("job-test-1")?,
            family_id: sess.family_id().clone(),
            task: TaskKind::SoundEffect,
            files: Vec::new(),
            payload: JobPayload::Sfx(SfxParams {
                prompt: "soft chime".into(),
                negative_prompt: None,
                duration_sec: 5.0,
                steps: 8,
                seed: SeedSpec::Fixed(42),
            }),
        };
        let tok = CancelToken::new();
        let mut sink = |_s: crate::progress::ProgressSnapshot| {};
        let out = MediaBackend::run(&mut sess, &req, &tok, &mut sink);
        assert!(
            matches!(out, Err(Error::Conflict { .. })),
            "must delegate to inner run: {out:?}"
        );

        tok.cancel();
        let out_c = MediaBackend::run(&mut sess, &req, &tok, &mut sink)?;
        assert!(matches!(out_c, RunOutcome::Cancelled { .. }));
        Ok(())
    }
}
