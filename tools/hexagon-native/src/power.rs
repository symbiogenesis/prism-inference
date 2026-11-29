//! Read-only owner-workload power snapshots, without policy changes.

use crate::Error;

/// One Windows power-source and battery-saver observation.
///
/// Equal endpoints do not establish uninterrupted stability or energy usage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerStatus {
    /// AC connected, with the documented Windows unknown sentinel preserved.
    pub ac_connected: Option<bool>,
    /// Current Windows battery-saver flag.
    pub battery_saver: bool,
    /// Remaining battery percentage, preserving unknown rather than guessing.
    pub battery_percent: Option<u8>,
}

/// Observe current power conditions without changing any process/device policy.
///
/// # Errors
/// Rejects unsupported platforms, failed queries and undocumented native values.
#[cfg_attr(
    not(all(windows, target_arch = "aarch64")),
    allow(
        clippy::missing_const_for_fn,
        reason = "Supported native targets perform a read-only OS call."
    )
)]
pub fn power_status() -> Result<PowerStatus, Error> {
    #[cfg(all(windows, target_arch = "aarch64"))]
    {
        map_snapshot(bonsai_windows_process::power_status())
    }
    #[cfg(not(all(windows, target_arch = "aarch64")))]
    {
        Err(Error::UnsupportedPlatform)
    }
}

#[cfg(all(windows, target_arch = "aarch64"))]
fn map_snapshot(
    result: std::io::Result<bonsai_windows_process::PowerStatus>,
) -> Result<PowerStatus, Error> {
    let status = result.map_err(|error| {
        if error.kind() == std::io::ErrorKind::InvalidData && error.raw_os_error().is_none() {
            Error::Contract
        } else {
            Error::File(error)
        }
    })?;
    Ok(PowerStatus {
        ac_connected: status.ac_online,
        battery_saver: status.battery_saver,
        battery_percent: status.battery_percent,
    })
}

#[cfg(all(test, windows, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn snapshots_preserve_observations_and_query_error_kinds() -> Result<(), Error> {
        assert_eq!(
            map_snapshot(Ok(bonsai_windows_process::PowerStatus {
                ac_online: None,
                battery_percent: None,
                battery_saver: false,
            }))?,
            PowerStatus {
                ac_connected: None,
                battery_percent: None,
                battery_saver: false
            }
        );
        assert_eq!(
            map_snapshot(Ok(bonsai_windows_process::PowerStatus {
                ac_online: Some(true),
                battery_percent: Some(100),
                battery_saver: true,
            }))?,
            PowerStatus {
                ac_connected: Some(true),
                battery_percent: Some(100),
                battery_saver: true
            }
        );
        assert!(matches!(
            map_snapshot(Err(std::io::ErrorKind::InvalidData.into())),
            Err(Error::Contract)
        ));
        assert!(matches!(
            map_snapshot(Err(std::io::Error::from_raw_os_error(13))),
            Err(Error::File(error)) if error.raw_os_error() == Some(13)
        ));
        Ok(())
    }
}
