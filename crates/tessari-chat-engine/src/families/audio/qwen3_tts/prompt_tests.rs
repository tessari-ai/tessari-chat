//! Tests for Qwen3-TTS assistant/instruct prompt strings and token boundary checks.

use crate::error::{Error, Result};

use super::{
    build_assistant_prompt, build_instruct_prompt, build_prompt_tokens, PromptEncoder,
    Qwen3TtsConfig, SPEAKERS,
};

pub(super) type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn fake_encode(text: &str) -> Vec<u32> {
    if text == "\n" {
        return vec![7];
    }
    let keys = ["<|im_start|>", "<|im_end|>", "assistant", "\n", "user"];
    let ids = [50u32, 51, 52, 7, 53];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        if let Some((idx, k)) = keys.iter().enumerate().find(|(_, k)| rest.starts_with(**k)) {
            out.push(ids[idx]);
            i += k.len();
        } else if let Some(c) = text[i..].chars().next() {
            out.push(60 + u32::from(c) % 20);
            i += c.len_utf8();
        }
    }
    out
}

pub(super) struct FakeEnc;
impl PromptEncoder for FakeEnc {
    fn encode_prompt_text(&self, text: &str) -> Result<Vec<u32>> {
        Ok(fake_encode(text))
    }
}

struct FixedIds(Vec<u32>);
impl PromptEncoder for FixedIds {
    fn encode_prompt_text(&self, text: &str) -> Result<Vec<u32>> {
        if text == "\n" {
            Ok(vec![7])
        } else {
            Ok(self.0.clone())
        }
    }
}

pub(super) fn toy_cfg(base: bool) -> Res<Qwen3TtsConfig> {
    let bytes: &[u8] = if base {
        include_bytes!("fixtures/base_config.json")
    } else {
        include_bytes!("fixtures/customvoice_config.json")
    };
    let mut c = Qwen3TtsConfig::from_json_bytes(bytes)?;
    c.tts_bos_token_id = 5;
    c.tts_eos_token_id = 6;
    c.tts_pad_token_id = 8;
    c.im_start_token_id = 50;
    c.im_end_token_id = 51;
    c.assistant_token_id = 52;
    c.talker_config.hidden_size = 4;
    c.talker_config.text_hidden_size = 4;
    c.talker_config.codec_nothink_id = 10;
    c.talker_config.codec_think_id = 11;
    c.talker_config.codec_think_bos_id = 12;
    c.talker_config.codec_think_eos_id = 13;
    c.talker_config.codec_pad_id = 14;
    c.talker_config.codec_bos_id = 15;
    let lang = [
        ("english", 20u32),
        ("russian", 21),
        ("chinese", 22),
        ("beijing_dialect", 23),
        ("sichuan_dialect", 24),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    c.talker_config.codec_language_id = lang;
    if !base {
        c.talker_config.spk_id = SPEAKERS
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), 30 + u32::try_from(i).unwrap_or(0)))
            .collect();
    }
    Ok(c)
}

#[test]
fn prompt_strings_exact_templates() {
    assert_eq!(
        build_assistant_prompt("hello"),
        "<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        build_instruct_prompt("warm"),
        "<|im_start|>user\nwarm<|im_end|>\n"
    );
    assert_eq!(fake_encode("<|im_start|>assistant\n"), vec![50, 52, 7]);
    assert_eq!(fake_encode("abc"), vec![77, 78, 79]);
}

#[test]
fn prompt_tokens_build_roles_text_ids_and_instruct() -> Res<()> {
    let cfg = toy_cfg(false)?;
    let p = build_prompt_tokens(&FakeEnc, &cfg, "abc", None)?;
    assert_eq!(p.input_ids(), &[50, 52, 7, 77, 78, 79, 51, 7, 50, 52, 7]);
    assert_eq!(p.role_ids(), &[50, 52, 7]);
    assert_eq!(p.text_ids(), &[77, 78, 79]);
    assert!(p.instruct_ids().is_empty());
    let p2 = build_prompt_tokens(&FakeEnc, &cfg, "abc", Some("warm"))?;
    assert_eq!(
        p2.instruct_ids(),
        fake_encode("<|im_start|>user\nwarm<|im_end|>\n").as_slice()
    );
    assert_eq!(p2.instruct_ids().first().copied(), Some(50));
    assert_eq!(p2.instruct_ids().get(1).copied(), Some(53));
    assert!(build_prompt_tokens(&FakeEnc, &cfg, "abc", Some(""))?
        .instruct_ids()
        .is_empty());
    Ok(())
}

#[test]
fn prompt_tokens_refuse_short_bad_role_bad_tail_or_newline() -> Res<()> {
    let cfg = toy_cfg(false)?;
    let cases = vec![
        vec![50, 52, 7, 1, 2, 51, 7],
        vec![99, 52, 7, 77, 78, 79, 51, 7, 50, 52, 7],
        vec![50, 99, 7, 77, 78, 79, 51, 7, 50, 52, 7],
        vec![50, 52, 7, 77, 78, 79, 51, 7, 50, 52, 0],
    ];
    for ids in cases {
        assert!(matches!(
            build_prompt_tokens(&FixedIds(ids), &cfg, "abc", None),
            Err(Error::Validation { .. })
        ));
    }
    struct BadNl;
    impl PromptEncoder for BadNl {
        fn encode_prompt_text(&self, text: &str) -> Result<Vec<u32>> {
            if text == "\n" {
                Ok(vec![7, 8])
            } else {
                Ok(fake_encode(text))
            }
        }
    }
    assert!(matches!(
        build_prompt_tokens(&BadNl, &cfg, "abc", None),
        Err(Error::Validation { .. })
    ));
    Ok(())
}
