//! Cloud providers domain: provider configs and keys persisted in TessariKV.

mod convert;
mod entity;
#[cfg(test)]
mod reopen_tests;
mod repository;
mod service;
#[cfg(test)]
mod subscription_tests;
mod tessarikv;
#[cfg(test)]
mod tests;

pub(crate) use repository::CloudProvidersRepository;
pub use service::{CloudProviderRecord, CloudProviderView, CloudProvidersService};
pub(crate) use tessarikv::TessariKvCloudProvidersRepository;

pub use tessari_chat_types::{CloudModelOption, CloudProviderDraft};

/// Options for the cloud providers keyspace (small config payloads).
pub(crate) fn keyspace_options() -> ::tessarikv::KeyspaceOptions {
    ::tessarikv::KeyspaceOptions::point_lookup()
}

#[cfg(test)]
mod catalog_tests;
#[cfg(test)]
mod kimi_tests;
