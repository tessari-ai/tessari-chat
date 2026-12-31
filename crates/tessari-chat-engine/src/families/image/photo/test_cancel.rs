//! Cancellation before save tests: cancelled frames must write zero final PNG files.

use std::collections::BTreeMap;
use std::path::Path;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::media_io::ModelIdentity;
use candle_core::Device;

use super::test_support::TempDir;
use super::testkit::{sample_frame_spec, FakeBackend};
use super::{render_frame_lifecycle, FrameRunCtx};

fn count_png_files(dir: &Path) -> Result<usize> {
    if !dir.is_dir() {
        return Ok(0);
    }
    let mut n = 0usize;
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.extension().is_some_and(|x| x == "png") {
            n = n.saturating_add(1);
        }
    }
    Ok(n)
}

#[test]
fn lifecycle_cancel_during_denoise_or_before_save_writes_zero_pngs() -> Result<()> {
    let tmp = TempDir::new()?;
    let model = ModelIdentity {
        path_or_id: "m".to_string(),
        sha256: "ab".repeat(32),
        quant_label: "Q5_K".to_string(),
        family: "qwen-image-2.1".to_string(),
    };
    let shas = BTreeMap::new();

    // 1) Cancel inside denoise -> returns Cancelled before decode/save.
    {
        let dir = tmp.path.join("case1");
        let spec = sample_frame_spec(&dir)?;
        let cancel = CancelToken::new();
        let ctx = FrameRunCtx {
            target_area: 65_536,
            device: &Device::Cpu,
            cancel: &cancel,
            model: &model,
            lora_shas: &shas,
            offload_policy: "x",
        };
        let mut fake = FakeBackend::new(cancel.clone());
        fake.cancel_in_denoise = true;
        let res = render_frame_lifecycle(&mut fake, &spec, &ctx);
        assert!(
            matches!(res, Err(Error::Cancelled)),
            "expected Cancelled from denoise cancel"
        );
        assert_eq!(count_png_files(&dir)?, 0);
        assert!(!fake.events.iter().any(|e| e == "decode"));
    }

    // 2) Decode returns Ok but cancels token before returning -> pre-save cancel check blocks PNG write.
    {
        let dir = tmp.path.join("case2");
        let spec = sample_frame_spec(&dir)?;
        let cancel = CancelToken::new();
        let ctx = FrameRunCtx {
            target_area: 65_536,
            device: &Device::Cpu,
            cancel: &cancel,
            model: &model,
            lora_shas: &shas,
            offload_policy: "x",
        };
        let mut fake = FakeBackend::new(cancel.clone());
        fake.cancel_in_decode_and_return_ok = true;
        let res = render_frame_lifecycle(&mut fake, &spec, &ctx);
        assert!(
            matches!(res, Err(Error::Cancelled)),
            "expected Cancelled from pre-save check"
        );
        assert!(fake.events.iter().any(|e| e == "decode"));
        assert_eq!(
            count_png_files(&dir)?,
            0,
            "cancel must write 0 new final PNGs even if decode succeeded"
        );
    }
    Ok(())
}
