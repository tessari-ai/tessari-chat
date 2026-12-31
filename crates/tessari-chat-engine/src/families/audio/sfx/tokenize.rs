//! T5Gemma prompt tokenizer loading from embedded sidecar bytes with pad/truncate contract.

use crate::error::{Error, Result};
use crate::weights::gguf::PackedGguf;

pub const T5_TOKENIZER_SIDECAR: &str = "t5gemma-b-b-ul2/tokenizer.json";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedPrompt {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
    pub valid_len: usize,
}

#[derive(Debug)]
pub struct SfxTokenizer {
    inner: tokenizers::Tokenizer,
    pad_token_id: u32,
    vocab_size: usize,
}

impl SfxTokenizer {
    pub fn from_bytes(bytes: &[u8], pad_token_id: u32, vocab_size: usize) -> Result<Self> {
        if vocab_size == 0 {
            return Err(Error::validation("tokenizer vocab_size must be positive"));
        }
        let pad_usize = usize::try_from(pad_token_id)
            .map_err(|_| Error::validation("pad_token_id conversion failed"))?;
        if pad_usize >= vocab_size {
            return Err(Error::validation("pad_token_id out of vocab_size range"));
        }
        let inner =
            tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| Error::WeightsInvalid {
                detail: format!("invalid T5 tokenizer.json: {e}"),
            })?;
        Ok(Self {
            inner,
            pad_token_id,
            vocab_size,
        })
    }

    pub fn from_packed(packed: &PackedGguf, pad_token_id: u32, vocab_size: usize) -> Result<Self> {
        Self::from_bytes(
            packed.sidecar(T5_TOKENIZER_SIDECAR)?,
            pad_token_id,
            vocab_size,
        )
    }

    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Error::validation(format!("T5 tokenization failed: {e}")))?;
        let ids = enc.get_ids().to_vec();
        for &id in &ids {
            let ok = usize::try_from(id)
                .map(|u| u < self.vocab_size)
                .unwrap_or(false);
            if !ok {
                return Err(Error::validation(format!(
                    "token id {id} outside configured vocab_size {}",
                    self.vocab_size
                )));
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| Error::validation(format!("T5 token decode failed: {e}")))
    }

    pub fn pad_or_truncate(&self, ids: &[u32], max_length: usize) -> Result<TokenizedPrompt> {
        if max_length == 0 {
            return Err(Error::validation("tokenizer max_length must be positive"));
        }
        for &id in ids {
            let ok = usize::try_from(id)
                .map(|u| u < self.vocab_size)
                .unwrap_or(false);
            if !ok {
                return Err(Error::validation("token id outside configured vocab_size"));
            }
        }
        let valid_len = ids.len().min(max_length);
        let mut input_ids = vec![self.pad_token_id; max_length];
        input_ids[..valid_len].copy_from_slice(&ids[..valid_len]);
        let mut attention_mask = vec![0u32; max_length];
        for m in attention_mask.iter_mut().take(valid_len) {
            *m = 1;
        }
        Ok(TokenizedPrompt {
            input_ids,
            attention_mask,
            valid_len,
        })
    }

    pub fn encode_prompt(&self, text: &str, max_length: usize) -> Result<TokenizedPrompt> {
        let ids = self.encode(text)?;
        self.pad_or_truncate(&ids, max_length)
    }
}
