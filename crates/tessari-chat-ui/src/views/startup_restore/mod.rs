//! Startup cloud engine restore notice helper (pure) and window tests.

pub(crate) fn startup_restore_notice(
    result: &std::result::Result<Option<(String, Option<u64>)>, String>,
) -> Option<String> {
    match result {
        Ok(_) => None,
        Err(error) => Some(format!(
            "Could not restore previous cloud connection: {error}"
        )),
    }
}

#[cfg(test)]
mod tests;
