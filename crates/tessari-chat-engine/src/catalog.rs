//! Model catalog helpers bridging `FamilyRegistry` descriptors for Media Studio and session host.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::contract::{FamilyId, Modality, ModelDescriptor, QuantSpec};
use crate::discovery::LocalModelCandidate;
use crate::error::Result;
use crate::families::register_builtin;
use crate::registry::FamilyRegistry;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantSourceKind {
    RemoteDownload,
    LocalOnly,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantOption {
    pub id: String,
    pub label: String,
    pub file_name: Option<String>,
    pub bytes: u64,
    pub sha256: Option<String>,
    pub download_url: Option<String>,
    pub source_kind: QuantSourceKind,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CatalogModelEntry {
    pub descriptor: ModelDescriptor,
    pub installed_locally: bool,
    pub local_paths: Vec<PathBuf>,
}

pub fn quant_source_kind(q: &QuantSpec) -> QuantSourceKind {
    if q.download_repo.is_some() && q.download_file.is_some() {
        QuantSourceKind::RemoteDownload
    } else {
        QuantSourceKind::LocalOnly
    }
}

pub fn quant_option_from_spec(q: &QuantSpec) -> QuantOption {
    let source_kind = quant_source_kind(q);
    let download_url = if source_kind == QuantSourceKind::RemoteDownload {
        q.download_repo
            .as_ref()
            .zip(q.download_file.as_ref())
            .map(|(repo, file)| format!("{repo}/{file}"))
    } else {
        None
    };
    QuantOption {
        id: q.id.clone(),
        label: q.label.clone(),
        file_name: q.download_file.clone(),
        bytes: q.size_bytes,
        sha256: q.sha256.clone(),
        download_url,
        source_kind,
    }
}

pub fn supports_control(d: &ModelDescriptor, control_key: &str) -> bool {
    d.controls.iter().any(|c| c.key == control_key)
}

pub struct ModelCatalogRegistry {
    inner: FamilyRegistry,
}

impl ModelCatalogRegistry {
    pub fn builtin() -> Result<Self> {
        let mut inner = FamilyRegistry::new();
        register_builtin(&mut inner)?;
        Ok(Self { inner })
    }

    pub fn from_registry(inner: FamilyRegistry) -> Self {
        Self { inner }
    }

    pub fn registry(&self) -> &FamilyRegistry {
        &self.inner
    }

    pub fn descriptors(&self) -> Vec<ModelDescriptor> {
        self.inner.list_descriptors()
    }

    pub fn for_modality(&self, modality: Modality) -> Vec<ModelDescriptor> {
        self.inner.for_modality(modality)
    }

    pub fn find_by_id(&self, family_id: &FamilyId) -> Option<ModelDescriptor> {
        self.inner.get(family_id).map(|p| p.descriptor().clone())
    }

    pub fn merge_local_candidates(
        &self,
        candidates: &[LocalModelCandidate],
    ) -> Vec<CatalogModelEntry> {
        let mut by_family: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        for c in candidates {
            if let Some(fid) = c.matched_family_id.as_deref() {
                by_family
                    .entry(fid.to_string())
                    .or_default()
                    .push(c.path.clone());
            }
        }
        for paths in by_family.values_mut() {
            paths.sort();
        }
        self.descriptors()
            .into_iter()
            .map(|descriptor| {
                let key = descriptor.family_id.as_str();
                let paths = by_family.get(key).cloned().unwrap_or_default();
                CatalogModelEntry {
                    descriptor,
                    installed_locally: !paths.is_empty(),
                    local_paths: paths,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::LocalCandidateKind;
    use crate::error::Error;

    #[test]
    fn local_only_quant_never_has_internet_download_url() {
        let local_q = QuantSpec {
            id: "local-q8".into(),
            label: "Q8_0".into(),
            size_bytes: 1000,
            sha256: None,
            download_repo: None,
            download_file: None,
        };
        assert_eq!(quant_source_kind(&local_q), QuantSourceKind::LocalOnly);
        assert_eq!(quant_option_from_spec(&local_q).download_url, None);

        let remote_q = QuantSpec {
            id: "remote-q8".into(),
            label: "Q8_0".into(),
            size_bytes: 1000,
            sha256: None,
            download_repo: Some("org/repo".into()),
            download_file: Some("weights-q8.gguf".into()),
        };
        assert_eq!(
            quant_source_kind(&remote_q),
            QuantSourceKind::RemoteDownload
        );
        assert_eq!(
            quant_option_from_spec(&remote_q).download_url.as_deref(),
            Some("org/repo/weights-q8.gguf")
        );
    }

    #[test]
    fn catalog_registry_reuses_family_descriptors_and_controls() -> Result<()> {
        let reg = ModelCatalogRegistry::builtin()?;
        assert!(reg.descriptors().len() >= 6);
        let fid = FamilyId::new("qwen3-tts-customvoice")?;
        let cv = reg
            .find_by_id(&fid)
            .ok_or_else(|| Error::validation("customvoice missing"))?;
        assert!(supports_control(&cv, "speaker"));
        assert!(!supports_control(&cv, "nonexistent_hidden_control"));
        assert!(!reg.for_modality(Modality::Audio).is_empty());
        Ok(())
    }

    #[test]
    fn local_candidates_mark_matching_models_installed_immediately() -> Result<()> {
        let reg = ModelCatalogRegistry::builtin()?;
        let cands = vec![LocalModelCandidate {
            path: PathBuf::from("/tmp/models/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"),
            bytes: 2817055200,
            kind: LocalCandidateKind::GgufWeights,
            matched_family_id: Some("qwen3-tts-customvoice".into()),
        }];
        let entries = reg.merge_local_candidates(&cands);
        let fid = FamilyId::new("qwen3-tts-customvoice")?;
        let entry = entries
            .iter()
            .find(|e| e.descriptor.family_id == fid)
            .ok_or_else(|| Error::validation("entry missing"))?;
        assert!(entry.installed_locally);
        assert_eq!(entry.local_paths.len(), 1);
        let base_fid = FamilyId::new("qwen3-tts-base")?;
        let base_e = entries
            .iter()
            .find(|e| e.descriptor.family_id == base_fid)
            .ok_or_else(|| Error::validation("base missing"))?;
        assert!(!base_e.installed_locally);
        Ok(())
    }
}
