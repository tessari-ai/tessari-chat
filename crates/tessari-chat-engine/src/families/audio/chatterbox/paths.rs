//! Local checkpoint and tokenizer file paths for Chatterbox TTS.

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// Local paths to the five required Chatterbox checkpoint/tokenizer files (read-only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatterboxPaths {
    /// `t3_mtl23ls_v2.safetensors` path.
    pub t3_safetensors: PathBuf,
    /// `s3gen.pt` path.
    pub s3gen_pt: PathBuf,
    /// `ve.pt` path.
    pub ve_pt: PathBuf,
    /// `conds.pt` path.
    pub conds_pt: PathBuf,
    /// `grapheme_mtl_merged_expanded_v1.json` tokenizer path.
    pub tokenizer_json: PathBuf,
}

impl ChatterboxPaths {
    /// Resolves and validates all five files inside `dir` without writing to `dir`.
    pub fn from_snapshot_dir(dir: &Path) -> Result<Self> {
        let p = Self {
            t3_safetensors: dir.join("t3_mtl23ls_v2.safetensors"),
            s3gen_pt: dir.join("s3gen.pt"),
            ve_pt: dir.join("ve.pt"),
            conds_pt: dir.join("conds.pt"),
            tokenizer_json: dir.join("grapheme_mtl_merged_expanded_v1.json"),
        };
        p.validate_existing()?;
        Ok(p)
    }

    /// Resolves local read-only snapshot paths (`TCH_CHATTERBOX_SNAPSHOT` override or default HF cache).
    pub fn default_local() -> Result<Self> {
        let dir = std::env::var("TCH_CHATTERBOX_SNAPSHOT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(
                    "/Users/boogvar/.cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
                )
            });
        Self::from_snapshot_dir(&dir)
    }

    pub(crate) fn validate_existing(&self) -> Result<()> {
        for p in [
            &self.t3_safetensors,
            &self.s3gen_pt,
            &self.ve_pt,
            &self.conds_pt,
            &self.tokenizer_json,
        ] {
            if !p.is_file() {
                return Err(Error::WeightsNotFound {
                    name: p.display().to_string(),
                });
            }
        }
        Ok(())
    }
}
