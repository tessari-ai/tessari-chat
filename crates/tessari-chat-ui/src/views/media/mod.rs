//! Media Studio pure Model–Messages–Update state machine, persistence and GPUI views (R-011).

pub(crate) mod bridge;
pub(crate) mod builderui;
pub mod coalesce;
pub mod composer;
pub(crate) mod confirmview;
pub mod controls;
pub mod draft;
pub(crate) mod editflow;
pub mod effects;
pub(crate) mod emptyview;
pub(crate) mod formflow;
pub(crate) mod gallery;
pub(crate) mod gridcards;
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
pub(crate) mod playview;
pub mod ports;
pub(crate) mod promptui;
pub(crate) mod resultsui;
pub(crate) mod rowcard;
pub mod sections;
pub mod store;
pub mod text;
pub mod update;
pub(crate) mod viewer;
pub mod zipbuild;

#[cfg(test)]
mod a11ytests;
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
mod gallerytests;
#[cfg(test)]
mod grouptests;
#[cfg(test)]
mod interacttests;
#[cfg(test)]
mod jobtests;
#[cfg(test)]
mod jobuitests;
#[cfg(test)]
mod menutests;
#[cfg(test)]
mod msgtests;
#[cfg(test)]
mod paneltests;
#[cfg(test)]
mod playtests;
#[cfg(test)]
mod sectiontests;
#[cfg(test)]
mod storetests;
#[cfg(test)]
mod testsupport;
#[cfg(test)]
mod windowhelp;
#[cfg(test)]
mod windowtests;
