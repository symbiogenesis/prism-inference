//! Native calls are deliberately limited to SCM, signature, loader and query.

use super::{CDSP_DOMAIN, Capability, CapabilityRequest, Error, GET_DSP_INFO};
use std::ffi::{CStr, c_void};
use std::fs::{File, OpenOptions};
use std::marker::PhantomData;
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};
use std::os::windows::io::AsRawHandle as _;
use std::path::{Component, Path, PathBuf, Prefix};
use std::ptr::{NonNull, null, null_mut};
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};
use windows_sys::Win32::{
    Foundation::{FreeLibrary, GetLastError},
    Security::WinTrust::{
        WINTRUST_ACTION_GENERIC_VERIFY_V2, WINTRUST_DATA, WINTRUST_DATA_0, WINTRUST_FILE_INFO,
        WTD_CACHE_ONLY_URL_RETRIEVAL, WTD_CHOICE_FILE, WTD_REVOKE_NONE, WTD_STATEACTION_CLOSE,
        WTD_STATEACTION_VERIFY, WTD_UI_NONE, WinVerifyTrust,
    },
    Storage::FileSystem::{FILE_ATTRIBUTE_REPARSE_POINT, FILE_SHARE_READ},
    System::{
        LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
            LoadLibraryExW,
        },
        Services::{
            CloseServiceHandle, OpenSCManagerW, OpenServiceW, QUERY_SERVICE_CONFIGW,
            QueryServiceConfigW, SC_MANAGER_CONNECT, SERVICE_QUERY_CONFIG,
        },
        SystemInformation::GetWindowsDirectoryW,
    },
};

#[path = "compute_native.rs"]
mod compute_native;
#[path = "mapping.rs"]
mod mapping;
#[path = "session_mapping_native.rs"]
mod session_mapping_native;
#[path = "session_native.rs"]
mod session_native;

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe crate root consumes the native driver"
)]
pub(super) fn reference_q2_projection(
    driver: Driver,
    package: &Path,
    limits: crate::Q2ProjectionLimits,
    progress: impl FnMut(&crate::Q2ProjectionReport),
    work: impl FnOnce(&mut dyn crate::GuardedQ2Submitter) -> Result<(), Error>,
) -> Result<crate::Q2ProjectionReport, Error> {
    compute_native::projection(driver, package, limits, progress, work)
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe crate root consumes the native driver"
)]
pub(super) fn reference_hmx_q2_projection(
    driver: Driver,
    package: &Path,
    limits: crate::HmxQ2ProjectionLimits,
    progress: impl FnMut(&crate::HmxQ2ProjectionReport),
    work: impl FnOnce(&mut dyn crate::HmxQ2Submitter) -> Result<(), Error>,
) -> Result<crate::HmxQ2ProjectionReport, Error> {
    compute_native::hmx_projection(driver, package, limits, progress, work)
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe crate root consumes the native driver"
)]
pub(crate) use compute_native::NativeQ2Session;

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe crate root consumes the native driver"
)]
pub(super) fn reference_native_q2_projection(
    driver: Driver,
    package: &Path,
    limits: crate::NativeQ2ProjectionLimits,
    progress: impl FnMut(&crate::NativeQ2ProjectionReport),
    work: impl FnOnce(&mut dyn crate::NativeQ2Submitter) -> Result<(), Error>,
) -> Result<crate::NativeQ2ProjectionReport, Error> {
    compute_native::native_q2_projection(driver, package, limits, progress, work)
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe crate root consumes the native driver"
)]
pub(super) fn open_native_q2_session(
    driver: Driver,
    package: &Path,
    limits: crate::NativeQ2ProjectionLimits,
) -> Result<NativeQ2Session, Error> {
    compute_native::open_native_q2_session(driver, package, limits)
}

type Control = unsafe extern "C" fn(u32, *mut c_void, u32) -> i32;
type RawExport = unsafe extern "system" fn() -> isize;

static DRIVER_LEASE: Mutex<()> = Mutex::new(());

fn last_error(stage: &'static str) -> Error {
    // SAFETY: GetLastError takes no pointers and preserves the last native code.
    Error::Native(stage, i64::from(unsafe { GetLastError() }))
}

struct ServiceHandle(NonNull<c_void>);

impl Drop for ServiceHandle {
    fn drop(&mut self) {
        // SAFETY: each successful SCM/service handle has one owner here.
        unsafe {
            CloseServiceHandle(self.0.as_ptr());
        }
    }
}

fn wide(path: &Path) -> Result<Vec<u16>, Error> {
    let mut value: Vec<u16> = path.as_os_str().encode_wide().collect();
    if value.contains(&0) || value.len() >= 32767 {
        return Err(Error::InvalidDriverPath);
    }
    value.push(0);
    Ok(value)
}

fn windows_directory() -> Result<PathBuf, Error> {
    let mut output = vec![0_u16; 32768];
    // SAFETY: the output buffer has the full declared capacity and stays live.
    let length = unsafe { GetWindowsDirectoryW(output.as_mut_ptr(), 32768) };
    if length == 0 {
        return Err(last_error("windows-directory"));
    }
    let length = usize::try_from(length).map_err(|_| Error::InvalidDriverPath)?;
    if length >= output.len() {
        return Err(Error::InvalidDriverPath);
    }
    let value = String::from_utf16(&output[..length]).map_err(|_| Error::InvalidDriverPath)?;
    Ok(PathBuf::from(value))
}

fn service_binary() -> Result<String, Error> {
    // SAFETY: null machine/database select the local active SCM; access is query-only.
    let manager = unsafe { OpenSCManagerW(null(), null(), SC_MANAGER_CONNECT) };
    let manager = ServiceHandle(NonNull::new(manager).ok_or_else(|| last_error("scm-open"))?);
    let name: Vec<u16> = "qcnspmcdm\0".encode_utf16().collect();
    // SAFETY: manager is live and the service name is a terminated UTF-16 string.
    let service = unsafe { OpenServiceW(manager.0.as_ptr(), name.as_ptr(), SERVICE_QUERY_CONFIG) };
    let service = ServiceHandle(NonNull::new(service).ok_or_else(|| last_error("service-open"))?);
    let mut needed = 0;
    // SAFETY: this is the documented zero-buffer size query; needed is writable.
    let status = unsafe { QueryServiceConfigW(service.0.as_ptr(), null_mut(), 0, &raw mut needed) };
    if status != 0 || !(64..=65536).contains(&needed) {
        return Err(Error::InvalidDriverPath);
    }
    // A usize vector supplies the alignment required by QUERY_SERVICE_CONFIGW.
    let words = usize::try_from(needed)
        .map_err(|_| Error::InvalidDriverPath)?
        .div_ceil(size_of::<usize>());
    let mut storage = vec![0_usize; words];
    let config = storage.as_mut_ptr().cast::<QUERY_SERVICE_CONFIGW>();
    // SAFETY: storage is aligned, writable and at least needed bytes long.
    if unsafe { QueryServiceConfigW(service.0.as_ptr(), config, needed, &raw mut needed) } == 0 {
        return Err(last_error("service-config"));
    }
    // SAFETY: successful QueryServiceConfigW initializes the header in storage.
    let binary = unsafe { (*config).lpBinaryPathName };
    let start = storage.as_ptr().addr();
    let end = start + storage.len() * size_of::<usize>();
    if binary.is_null()
        || binary.addr() < start
        || binary.addr() >= end
        || !binary.addr().is_multiple_of(2)
    {
        return Err(Error::InvalidDriverPath);
    }
    let count = (end - binary.addr()) / 2;
    // SAFETY: the pointer was checked inside initialized zeroed allocation bounds.
    let buffer = unsafe { std::slice::from_raw_parts(binary, count) };
    let length = buffer
        .iter()
        .position(|value| *value == 0)
        .ok_or(Error::InvalidDriverPath)?;
    String::from_utf16(&buffer[..length]).map_err(|_| Error::InvalidDriverPath)
}

fn no_reparse(path: &Path) -> Result<(), Error> {
    for ancestor in path.ancestors() {
        let metadata = std::fs::symlink_metadata(ancestor).map_err(Error::File)?;
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(Error::InvalidDriverPath);
        }
    }
    Ok(())
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Native helpers stay restricted to their safe parent rather than becoming unreachable public API"
)]
pub(super) fn inspect_system() -> Result<PathBuf, Error> {
    let system = windows_directory()?;
    let service = service_binary()?;
    if service.chars().any(char::is_control) || service.contains('"') || service.contains('/') {
        return Err(Error::InvalidDriverPath);
    }
    let prefix = "\\SystemRoot\\";
    let normalized = if service
        .to_ascii_lowercase()
        .starts_with(&prefix.to_ascii_lowercase())
    {
        system.join(&service[prefix.len()..])
    } else {
        PathBuf::from(service)
    };
    if !normalized.is_absolute()
        || normalized.components().any(|component| match component {
            Component::Prefix(prefix) => !matches!(prefix.kind(), Prefix::Disk(_)),
            Component::ParentDir | Component::CurDir => true,
            Component::Normal(value) => value.to_string_lossy().contains(':'),
            Component::RootDir => false,
        })
    {
        return Err(Error::InvalidDriverPath);
    }
    // Normalize repeated interior separators using Windows path components,
    // after refusing UNC/device prefixes and traversal. Do not canonicalize to
    // a verbatim namespace or follow a reparse point.
    let normalized: PathBuf = normalized.components().collect();
    let dll = normalized
        .parent()
        .ok_or(Error::InvalidDriverPath)?
        .join("libcdsprpc.dll");
    let allowed = system.join("System32/DriverStore/FileRepository");
    let allowed = allowed
        .to_string_lossy()
        .replace('/', "\\")
        .to_ascii_lowercase()
        + "\\";
    if !dll
        .to_string_lossy()
        .to_ascii_lowercase()
        .starts_with(&allowed)
    {
        return Err(Error::InvalidDriverPath);
    }
    no_reparse(&dll)?;
    if !dll.is_file() {
        return Err(Error::InvalidDriverPath);
    }
    Ok(dll)
}

fn verify_signature(path: &Path, file: &File) -> Result<(), Error> {
    let wide = wide(path)?;
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: u32::try_from(size_of::<WINTRUST_FILE_INFO>()).map_err(|_| Error::Contract)?,
        pcwszFilePath: wide.as_ptr(),
        hFile: file.as_raw_handle(),
        pgKnownSubject: null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: u32::try_from(size_of::<WINTRUST_DATA>()).map_err(|_| Error::Contract)?,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 {
            pFile: &raw mut info,
        },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL,
        ..WINTRUST_DATA::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: all documented WINTRUST_DATA/FILE_INFO pointers stay live; no UI
    // or network retrieval is permitted and the file handle denies mutation.
    let result = unsafe {
        WinVerifyTrust(
            std::ptr::without_provenance_mut(usize::MAX),
            &raw mut action,
            (&raw mut data).cast(),
        )
    };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: close uses the same live state and input objects after verification.
    let close = unsafe {
        WinVerifyTrust(
            std::ptr::without_provenance_mut(usize::MAX),
            &raw mut action,
            (&raw mut data).cast(),
        )
    };
    if result != 0 {
        return Err(Error::Native(
            "authenticode-cache-policy",
            i64::from(result),
        ));
    }
    if close != 0 {
        return Err(Error::Native("authenticode-state-close", i64::from(close)));
    }
    Ok(())
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "The raw native owner is intentionally restricted to its safe parent API"
)]
pub(super) struct Driver {
    library: DriverLibrary,
    control: Control,
    _file: File,
    // The vendor control API has no established concurrent-call contract here.
    _single_thread: PhantomData<Rc<()>>,
    // One native owner across all threads/instances; held through unload/file
    // close, or permanently pinned by a terminal mapping owner's ManuallyDrop.
    _lease: MutexGuard<'static, ()>,
}

impl Driver {
    pub(super) fn open(path: &Path) -> Result<Self, Error> {
        let lease = DRIVER_LEASE.try_lock().map_err(|_| Error::Contract)?;
        if mapping::terminal() {
            return Err(Error::Contract);
        }
        no_reparse(path)?;
        let file = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)
            .map_err(Error::File)?;
        if file.metadata().map_err(Error::File)?.len() > 16 * 1024 * 1024 {
            return Err(Error::InvalidDriverPath);
        }
        verify_signature(path, &file)?;
        let wide = wide(path)?;
        // SAFETY: this absolute, validated, signed DriverStore DLL is retained
        // deny-write/delete. Dependencies search only its directory and System32.
        let library = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        let library =
            DriverLibrary(NonNull::new(library).ok_or_else(|| last_error("vendor-driver-load"))?);
        let symbol = library.export(c"remote_handle_control", "capability-export")?;
        // SAFETY: pinned vendor/ggml sources establish the exact C function ABI.
        let control = unsafe { std::mem::transmute::<RawExport, Control>(symbol) };
        Ok(Self {
            library,
            control,
            _file: file,
            _single_thread: PhantomData,
            _lease: lease,
        })
    }

    pub(super) fn capability(&mut self, capability: Capability) -> Result<u32, Error> {
        if mapping::terminal() {
            return Err(Error::Contract);
        }
        let mut query = CapabilityRequest {
            domain: CDSP_DOMAIN,
            attribute_id: capability.id(),
            capability: 0,
        };
        // SAFETY: the only exposed request writes the fixed 12-byte C structure;
        // the library and deny-mutation file guard remain owned throughout.
        let result = unsafe { (self.control)(GET_DSP_INFO, (&raw mut query).cast(), 12) };
        if result != 0 {
            return Err(Error::Native("capability-query", i64::from(result)));
        }
        if query.domain != CDSP_DOMAIN || query.attribute_id != capability.id() {
            return Err(Error::Contract);
        }
        Ok(query.capability)
    }

    pub(super) fn prepare_session_metadata(
        &mut self,
    ) -> Result<crate::SessionPreparationReport, Error> {
        if mapping::terminal() {
            return Err(Error::Contract);
        }
        session_native::prepare(self)
    }
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe parent may consume the private native owner"
)]
pub(super) fn mapping_probe(driver: Driver) -> Result<crate::MappingProbeReport, Error> {
    mapping::probe(driver)
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe parent may consume the private native session owner"
)]
pub(super) fn session_mapping_probe(
    driver: Driver,
    package: &Path,
    progress: impl FnMut(&crate::SessionMappingReport),
) -> Result<crate::SessionMappingReport, Error> {
    session_mapping_native::probe(driver, package, progress)
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe parent may select the separate fixed reference initializer"
)]
pub(super) fn reference_session_mapping_probe(
    driver: Driver,
    package: &Path,
    progress: impl FnMut(&crate::SessionMappingReport),
) -> Result<crate::SessionMappingReport, Error> {
    session_mapping_native::reference_probe(driver, package, progress)
}
#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe parent may consume the private native compute owner"
)]
pub(super) fn reference_queue_compute_probe(
    driver: Driver,
    package: &Path,
    progress: impl FnMut(&crate::QueueComputeReport),
) -> Result<crate::QueueComputeReport, Error> {
    compute_native::probe(driver, package, progress)
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe parent selects the private fixed guarded-Q2 control"
)]
pub(super) fn reference_queue_q2_probe(
    driver: Driver,
    package: &Path,
    progress: impl FnMut(&crate::QueueComputeReport),
) -> Result<crate::QueueComputeReport, Error> {
    compute_native::probe_fixture(
        driver,
        package,
        progress,
        crate::compute::ComputeFixture::GuardedQ2,
    )
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe parent selects the private fixed nonblocking F32 control"
)]
pub(super) fn reference_queue_noblock_probe(
    driver: Driver,
    package: &Path,
    progress: impl FnMut(&crate::QueueComputeReport),
) -> Result<crate::QueueComputeReport, Error> {
    compute_native::probe_fixture(
        driver,
        package,
        progress,
        crate::compute::ComputeFixture::F32NoBlock,
    )
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Only the safe parent selects the private fixed nonblocking guarded-Q2 control"
)]
pub(super) fn reference_queue_q2_noblock_probe(
    driver: Driver,
    package: &Path,
    progress: impl FnMut(&crate::QueueComputeReport),
) -> Result<crate::QueueComputeReport, Error> {
    compute_native::probe_fixture(
        driver,
        package,
        progress,
        crate::compute::ComputeFixture::GuardedQ2NoBlock,
    )
}

struct DriverLibrary(NonNull<c_void>);

impl DriverLibrary {
    fn export(&self, name: &CStr, stage: &'static str) -> Result<RawExport, Error> {
        // SAFETY: this owner retains its loader handle and CStr supplies a NUL-terminated name.
        unsafe { GetProcAddress(self.0.as_ptr(), name.as_ptr().cast()) }
            .ok_or_else(|| last_error(stage))
    }
}

impl Drop for DriverLibrary {
    fn drop(&mut self) {
        // SAFETY: this owner completed only fixed queries or pre-mapping cleanup.
        // Terminal mapping owners never reach Drop after a mapping attempt;
        // their DLL/file lease remains pinned until supervised process death.
        unsafe {
            FreeLibrary(self.0.as_ptr());
        }
    }
}

const _: () = assert!(size_of::<WINTRUST_FILE_INFO>() == 32);
const _: () = assert!(size_of::<WINTRUST_DATA>() == 88);
const _: () = assert!(size_of::<QUERY_SERVICE_CONFIGW>() == 64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_lease_rejects_another_owner_without_waiting() -> Result<(), Error> {
        let first = DRIVER_LEASE.try_lock().map_err(|_| Error::Contract)?;
        assert!(DRIVER_LEASE.try_lock().is_err());
        drop(first);
        let second = DRIVER_LEASE.try_lock().map_err(|_| Error::Contract)?;
        drop(second);
        Ok(())
    }
}
