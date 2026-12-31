//! Hand-pinned CPU tensor goldens for Qwen3-TTS prefill embedding assembly.

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};

use super::prompt_tests::{toy_cfg, Res};
use super::{
    build_prefill_state, PrefillInputs, PromptEmbeddingState, PromptMode, Qwen3TtsConfig,
    TextConditioningMode, TokenizedPrompt, TtsModelType,
};

fn emb_row(id: u32) -> Vec<f32> {
    let x = id as f32;
    vec![x, x + 10.0, x + 20.0, x + 30.0]
}

fn proj_row(id: u32) -> Vec<f32> {
    let x = id as f32;
    vec![
        2.0 * x + 1.0,
        2.0 * x + 21.0,
        2.0 * x + 41.0,
        2.0 * x + 61.0,
    ]
}

fn add4(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

fn tts_pad4() -> Vec<f32> {
    proj_row(8)
}

fn lookup(table: &Tensor, ids: &[u32]) -> Result<Tensor> {
    let idx = Tensor::from_vec(ids.to_vec(), vec![ids.len()], table.device())?;
    Ok(table.index_select(&idx, 0)?)
}

fn run_prefill(cfg: &Qwen3TtsConfig, inp: &PrefillInputs<'_>) -> Result<PromptEmbeddingState> {
    let mut tv = Vec::new();
    for i in 0..256u32 {
        tv.extend(emb_row(i));
    }
    let mut cv = Vec::new();
    for i in 0..64u32 {
        cv.extend(emb_row(i));
    }
    let tt = Tensor::from_vec(tv, (256, 4), &Device::Cpu)?;
    let ct = Tensor::from_vec(cv, (64, 4), &Device::Cpu)?;
    build_prefill_state(cfg, inp, &|s| lookup(&tt, s), &|s| lookup(&ct, s), &|t| {
        t.affine(2.0, 1.0).map_err(Error::from)
    })
}

fn tp_def() -> Res<TokenizedPrompt> {
    Ok(TokenizedPrompt::from_validated_parts(
        vec![50, 52, 7, 77, 78, 79, 51, 7, 50, 52, 7],
        vec![],
    )?)
}

fn inp<'a>(mode: PromptMode, prompt: &'a TokenizedPrompt) -> PrefillInputs<'a> {
    PrefillInputs {
        mode,
        prompt,
        language: "ru",
        speaker: None,
        text_cond: TextConditioningMode::Prefill,
        speaker_embedding: None,
    }
}

#[test]
fn prefill_customvoice_ru_with_instruct_matches_hand_golden() -> Res<()> {
    let cfg = toy_cfg(false)?;
    let ins = vec![50u32, 53, 7, 79, 77, 74, 69, 51, 7];
    let tp = TokenizedPrompt::from_validated_parts(
        vec![50, 52, 7, 77, 78, 79, 51, 7, 50, 52, 7],
        ins.clone(),
    )?;
    let mut i = inp(PromptMode::CustomVoice, &tp);
    i.speaker = Some("Vivian");
    let st = run_prefill(&cfg, &i)?;
    let got = st.prompt.to_vec2::<f32>()?;
    let c = [11u32, 12, 21, 13, 38, 14, 15];
    let mut exp: Vec<Vec<f32>> = ins.iter().map(|&id| proj_row(id)).collect();
    exp.extend([proj_row(50), proj_row(52), proj_row(7)]);
    for &cid in c.iter().take(5) {
        exp.push(add4(&tts_pad4(), &emb_row(cid)));
    }
    exp.push(add4(&proj_row(5), &emb_row(14)));
    for r in [proj_row(77), proj_row(78), proj_row(79), proj_row(6)] {
        exp.push(add4(&r, &emb_row(14)));
    }
    exp.push(add4(&tts_pad4(), &emb_row(15)));
    assert_eq!(got, exp);
    let off = ins.len() + 3;
    assert_eq!(got.get(off), Some(&vec![28.0, 58.0, 88.0, 118.0]));
    assert_eq!(got.get(off + 4), Some(&vec![55.0, 85.0, 115.0, 145.0]));
    assert_eq!(got.get(off + 5), Some(&vec![25.0, 55.0, 85.0, 115.0]));
    assert_eq!(got.last(), Some(&vec![32.0, 62.0, 92.0, 122.0]));
    assert_eq!(
        st.trailing_text.to_vec2::<f32>()?,
        vec![vec![17.0, 37.0, 57.0, 77.0]]
    );
    assert_eq!(st.tts_pad.to_vec1::<f32>()?, vec![17.0, 37.0, 57.0, 77.0]);
    Ok(())
}

#[test]
fn prefill_customvoice_auto_and_voice_design_no_speaker() -> Res<()> {
    let mut cfg = toy_cfg(false)?;
    let tp = tp_def()?;
    let mut ai = inp(PromptMode::CustomVoice, &tp);
    ai.language = "auto";
    ai.speaker = Some("Vivian");
    let st = run_prefill(&cfg, &ai)?;
    let got = st.prompt.to_vec2::<f32>()?;
    let mut exp = vec![proj_row(50), proj_row(52), proj_row(7)];
    for cid in [10u32, 12, 13, 38] {
        exp.push(add4(&tts_pad4(), &emb_row(cid)));
    }
    exp.push(add4(&proj_row(5), &emb_row(14)));
    for r in [proj_row(77), proj_row(78), proj_row(79), proj_row(6)] {
        exp.push(add4(&r, &emb_row(14)));
    }
    exp.push(add4(&tts_pad4(), &emb_row(15)));
    assert_eq!(got, exp);
    assert_eq!(got.get(6), Some(&vec![55.0, 85.0, 115.0, 145.0]));

    cfg.tts_model_type = TtsModelType::VoiceDesign;
    let vd_tp = TokenizedPrompt::from_validated_parts(
        tp.input_ids().to_vec(),
        vec![50, 53, 7, 79, 77, 74, 69, 51, 7],
    )?;
    let vst = run_prefill(&cfg, &inp(PromptMode::VoiceDesign, &vd_tp))?;
    let vgot = vst.prompt.to_vec2::<f32>()?;
    assert!(
        !vgot.contains(&vec![55.0, 85.0, 115.0, 145.0]),
        "VoiceDesign must not include speaker codec row"
    );
    assert_eq!(vgot.last(), Some(&vec![32.0, 62.0, 92.0, 122.0]));
    Ok(())
}

#[test]
fn prefill_base_x_vector_prefill_and_incremental_hand_goldens() -> Res<()> {
    let cfg = toy_cfg(true)?;
    let tp = tp_def()?;
    let spk_vec = Tensor::from_vec(vec![1000.0f32, 1001.0, 1002.0, 1003.0], (4,), &Device::Cpu)?;
    let mut pi = inp(PromptMode::BaseXVector, &tp);
    pi.language = "en";
    pi.speaker_embedding = Some(&spk_vec);
    let pst = run_prefill(&cfg, &pi)?;
    let pgot = pst.prompt.to_vec2::<f32>()?;
    let spk_row = vec![1000.0, 1001.0, 1002.0, 1003.0];
    let mut exp_pre = vec![proj_row(50), proj_row(52), proj_row(7)];
    for r in [
        emb_row(11),
        emb_row(12),
        emb_row(20),
        emb_row(13),
        spk_row.clone(),
    ] {
        exp_pre.push(add4(&tts_pad4(), &r));
    }
    exp_pre.push(add4(&proj_row(5), &emb_row(14)));
    for r in [proj_row(77), proj_row(78), proj_row(79), proj_row(6)] {
        exp_pre.push(add4(&r, &emb_row(14)));
    }
    exp_pre.push(add4(&tts_pad4(), &emb_row(15)));
    assert_eq!(pgot, exp_pre);
    assert!(pgot.contains(&vec![1017.0, 1038.0, 1059.0, 1080.0]));

    let ii = PrefillInputs {
        text_cond: TextConditioningMode::Incremental,
        ..pi
    };
    let ist = run_prefill(&cfg, &ii)?;
    let igot = ist.prompt.to_vec2::<f32>()?;
    let mut exp_inc = vec![proj_row(50), proj_row(52), proj_row(7)];
    for r in [emb_row(11), emb_row(12), emb_row(20), emb_row(13), spk_row] {
        exp_inc.push(add4(&tts_pad4(), &r));
    }
    exp_inc.push(add4(&proj_row(5), &emb_row(14)));
    exp_inc.push(add4(&proj_row(77), &emb_row(15)));
    assert_eq!(igot, exp_inc);
    assert_eq!(igot.last(), Some(&vec![170.0, 200.0, 230.0, 260.0]));
    assert_eq!(
        ist.trailing_text.to_vec2::<f32>()?,
        vec![proj_row(78), proj_row(79), proj_row(6)]
    );
    Ok(())
}

#[test]
fn prefill_refuses_variant_mode_speaker_and_embedding_mismatches() -> Res<()> {
    let cfg_cv = toy_cfg(false)?;
    let tp = tp_def()?;
    let bi = inp(PromptMode::BaseXVector, &tp);
    assert!(matches!(
        run_prefill(&cfg_cv, &bi),
        Err(Error::Validation { .. })
    ));
    let no_spk = PrefillInputs {
        mode: PromptMode::CustomVoice,
        speaker: None,
        ..bi
    };
    assert!(matches!(
        run_prefill(&cfg_cv, &no_spk),
        Err(Error::Validation { .. })
    ));
    let bad_spk = PrefillInputs {
        mode: PromptMode::CustomVoice,
        speaker: Some("bob"),
        ..bi
    };
    assert!(matches!(
        run_prefill(&cfg_cv, &bad_spk),
        Err(Error::Validation { .. })
    ));

    let cfg_base = toy_cfg(true)?;
    let bad_dims = Tensor::from_vec(vec![0.0f32; 8], (2, 4), &Device::Cpu)?;
    let wide_spk = Tensor::from_vec(vec![0.0f32; 5], (5,), &Device::Cpu)?;
    for bad_t in [&bad_dims, &wide_spk] {
        let inp_bad = PrefillInputs {
            speaker_embedding: Some(bad_t),
            ..bi
        };
        assert!(matches!(
            run_prefill(&cfg_base, &inp_bad),
            Err(Error::Validation { .. })
        ));
    }
    Ok(())
}
