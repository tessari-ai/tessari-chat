//! Media Studio pure Model–Messages–Update state machine, persistence and GPUI views (R-011).

pub(crate) mod bridge;
pub(crate) mod builderui;
pub mod coalesce;
pub mod composer;
pub mod controls;
pub mod draft;
pub(crate) mod editflow;
pub mod effects;
pub(crate) mod formflow;
pub(crate) mod icons;
pub(crate) mod inputsui;
pub mod jobbuild;
pub(crate) mod jobflow;
pub mod manifest;
pub(crate) mod manualui;
pub(crate) mod memoryui;
pub(crate) mod menus;
pub mod messages;
pub mod model;
pub mod modes;
pub(crate) mod navflow;
pub mod navtypes;
pub(crate) mod newmedia;
pub mod options;
pub mod page;
pub(crate) mod panels;
pub(crate) mod picker;
pub(crate) mod pickflow;
pub mod ports;
pub(crate) mod promptui;
pub(crate) mod resultsui;
pub(crate) mod rowcard;
pub mod store;
pub mod text;
pub mod update;
pub mod zipbuild;

#[cfg(test)]
mod buildtests;
#[cfg(test)]
mod coalescetests;
#[cfg(test)]
mod contracttests;
#[cfg(test)]
mod drafttests;
#[cfg(test)]
mod effecttests;
#[cfg(test)]
mod filetests;
#[cfg(test)]
mod flowtests;
#[cfg(test)]
mod formtests;
#[cfg(test)]
mod jobtests;
#[cfg(test)]
mod menutests;
#[cfg(test)]
mod msgtests;
#[cfg(test)]
mod paneltests;
#[cfg(test)]
mod storetests;
#[cfg(test)]
mod testsupport;
#[cfg(test)]
mod windowtests;
