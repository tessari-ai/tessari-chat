//! Media Studio pure Model–Messages–Update state machine, persistence and GPUI views (R-011).

pub(crate) mod coalesce;
pub(crate) mod composer;
pub(crate) mod controls;
pub(crate) mod draft;
pub(crate) mod editflow;
pub(crate) mod effects;
pub(crate) mod formflow;
pub(crate) mod jobbuild;
pub(crate) mod jobflow;
pub(crate) mod manifest;
pub(crate) mod messages;
pub(crate) mod model;
pub(crate) mod modes;
pub(crate) mod navflow;
pub(crate) mod navtypes;
pub(crate) mod options;
pub(crate) mod pickflow;
pub(crate) mod ports;
pub(crate) mod store;
pub(crate) mod text;
pub(crate) mod update;
pub(crate) mod zipbuild;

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
mod formtests;
#[cfg(test)]
mod jobtests;
#[cfg(test)]
mod menutests;
#[cfg(test)]
mod msgtests;
#[cfg(test)]
mod storetests;
#[cfg(test)]
mod testsupport;
