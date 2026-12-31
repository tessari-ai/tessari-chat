//! Unit tests for frame lifecycle order, true CFG gating and PNG recipe output.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use candle_core::Device;

use super::accelerator::LoraFileSpec;
use super::request::{PhotoFrameSpec, RenderedImage};
use super::test_support::TempDir;
use super::testkit::{sample_frame_spec, write_rgb_png, FakeBackend};
use super::{render_frame_lifecycle, FrameRunCtx};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::media_io::{read_recipe_png, ImageRecipe, ModelIdentity};

fn lora_map(spec: &mut PhotoFrameSpec, path: &Path, shas: &mut BTreeMap<PathBuf, String>) {
    spec.sampling.loras = vec![LoraFileSpec {
        path: path.to_path_buf(),
        strength: 1.0,
    }];
    shas.insert(path.to_path_buf(), "ef".repeat(32));
}

#[test]
fn lifecycle_cfg4_encodes_pos_and_neg_before_denoise_and_saves_exact_recipe() -> Result<()> {
    let tmp = TempDir::new()?;
    let ref_png = tmp.path.join("cond.png");
    write_rgb_png(&ref_png, 64, 64, [40, 80, 120])?;
    let mut spec = sample_frame_spec(&tmp.path)?;
    spec.width = 64;
    spec.height = 64;
    spec.steps = 4;
    spec.cfg = 4.0;
    spec.sampling.steps = 4;
    spec.sampling.cfg = 4.0;
    spec.negative_text = "bad quality".to_string();
    spec.input_refs = vec![ref_png];
    spec.anchor_source_job_id = Some("frame0".to_string());

    let mut shas = BTreeMap::new();
    let lora_path = tmp.path.join("fake-turbo.safetensors");
    lora_map(&mut spec, &lora_path, &mut shas);

    let model = ModelIdentity {
        path_or_id: "/models/alt-Q4_K_M.gguf".to_string(),
        sha256: "ab".repeat(32),
        quant_label: "Q4_K".to_string(),
        family: "qwen-image-2.1".to_string(),
    };
    let cancel = CancelToken::new();
    let ctx = FrameRunCtx {
        target_area: 65_536,
        device: &Device::Cpu,
        cancel: &cancel,
        model: &model,
        lora_shas: &shas,
        offload_policy: "streaming",
    };
    let mut fake = FakeBackend::new(cancel.clone());
    let rendered: RenderedImage = render_frame_lifecycle(&mut fake, &spec, &ctx)?;

    assert_eq!(
        fake.events,
        vec![
            "encode_text",
            "encode_text",
            "ref_latents",
            "denoise",
            "decode"
        ]
    );
    assert_eq!(
        fake.prompts,
        vec![spec.full_prompt.clone(), "bad quality".to_string()]
    );
    assert_eq!(fake.cond_counts, vec![1usize, 1, 1]);
    assert_eq!(fake.neg_seen, vec![true]);

    assert!(rendered.path.is_file(), "final PNG must be saved on disk");
    assert_eq!(rendered.width, 64);
    assert_eq!(rendered.height, 64);
    let rec: Option<ImageRecipe> = read_recipe_png(&rendered.path)?;
    let r = rec.ok_or_else(|| Error::validation("saved PNG missing recipe"))?;
    assert_eq!(r.batch_seed, spec.batch_seed);
    assert_eq!(r.seed, spec.seed);
    assert_eq!(r.steps, 4);
    assert!((r.cfg - 4.0).abs() < 1e-12);
    assert_eq!(r.id, spec.job_id);
    assert_eq!(r.anchor_source_id.as_deref(), Some("frame0"));
    assert_eq!(r.model.path_or_id, "/models/alt-Q4_K_M.gguf");
    assert_eq!(r.loras.len(), 1);
    assert_eq!(r.loras[0].sha256, "ef".repeat(32));
    assert_eq!(r.engine.crate_name, "tessari-chat-engine");
    Ok(())
}

#[test]
fn lifecycle_true_cfg_gate_empty_negative_or_cfg1_single_encode() -> Result<()> {
    let tmp = TempDir::new()?;
    for (cfg, neg_text) in [(4.0f64, ""), (1.0f64, "blur")] {
        let mut spec = sample_frame_spec(&tmp.path)?;
        spec.cfg = cfg;
        spec.sampling.cfg = cfg;
        spec.negative_text = neg_text.to_string();
        let shas = BTreeMap::new();
        let model = ModelIdentity {
            path_or_id: "m".to_string(),
            sha256: "ab".repeat(32),
            quant_label: "Q5_K".to_string(),
            family: "qwen-image-2.1".to_string(),
        };
        let cancel = CancelToken::new();
        let ctx = FrameRunCtx {
            target_area: 65_536,
            device: &Device::Cpu,
            cancel: &cancel,
            model: &model,
            lora_shas: &shas,
            offload_policy: "streaming",
        };
        let mut fake = FakeBackend::new(cancel.clone());
        let rendered = render_frame_lifecycle(&mut fake, &spec, &ctx)?;
        assert_eq!(
            fake.prompts.len(),
            1,
            "single CFG encode expected for cfg={cfg} neg={neg_text:?}"
        );
        assert_eq!(fake.neg_seen, vec![false]);
        let r =
            read_recipe_png(&rendered.path)?.ok_or_else(|| Error::validation("missing recipe"))?;
        assert!(r.loras.is_empty());
    }
    Ok(())
}

#[test]
fn lifecycle_t2i_no_condition_images_passes_empty_refs_and_saves_png() -> Result<()> {
    let tmp = TempDir::new()?;
    let spec = sample_frame_spec(&tmp.path)?;
    let model = ModelIdentity {
        path_or_id: "m".to_string(),
        sha256: "ab".repeat(32),
        quant_label: "Q5_K".to_string(),
        family: "qwen-image-2.1".to_string(),
    };
    let shas = BTreeMap::new();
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
    let rendered = render_frame_lifecycle(&mut fake, &spec, &ctx)?;
    assert_eq!(fake.cond_counts, vec![0usize, 0]);
    assert_eq!(fake.ref_rows, vec![0usize, 0usize]);
    assert!(rendered.path.is_file());
    let r = read_recipe_png(&rendered.path)?.ok_or_else(|| Error::validation("missing recipe"))?;
    assert_eq!(r.anchor_source_id, None);
    assert!(r.loras.is_empty());
    Ok(())
}
