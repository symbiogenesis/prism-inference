//! Audited Windows read-only file-mapping owner.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Explicit crate-only visibility keeps raw OS mapping handles behind the safe wrapper."
)]

use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::windows::io::AsRawHandle;
use std::ptr::{self, NonNull};
use std::sync::{Arc, OnceLock};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_NOT_LOCKED, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
};
#[cfg(test)]
use windows_sys::Win32::System::Memory::PAGE_READWRITE;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY, PrefetchVirtualMemory,
    UnmapViewOfFile, VirtualQuery, VirtualUnlock, WIN32_MEMORY_RANGE_ENTRY,
};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

struct MappingHandle(HANDLE);

// SAFETY: a read-only Windows section handle is not thread-affine and is closed once on Drop.
unsafe impl Send for MappingHandle {}

// SAFETY: shared references never mutate or close `MappingHandle` before Drop.
unsafe impl Sync for MappingHandle {}

impl Drop for MappingHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by `CreateFileMappingW` and is closed once here
        // after any mapped view derived from it has already been unmapped.
        unsafe { CloseHandle(self.0) };
    }
}

struct MappedView(NonNull<u8>);

// SAFETY: a read-only mapped view address is process-wide valid and only unmapped on Drop.
unsafe impl Send for MappedView {}

// SAFETY: concurrent shared reads from `&MappedView` observe immutable bytes until Drop.
unsafe impl Sync for MappedView {}

impl Drop for MappedView {
    fn drop(&mut self) {
        let address = MEMORY_MAPPED_VIEW_ADDRESS {
            Value: self.0.as_ptr().cast(),
        };
        // SAFETY: `self.0` is the live view base returned by `MapViewOfFile` and is
        // unmapped exactly once when all references to `MappingOwner` have dropped.
        unsafe { UnmapViewOfFile(address) };
    }
}

pub(crate) struct MappingOwner {
    len: usize,
    view: Option<MappedView>,
    _mapping: Option<MappingHandle>,
    _file: Option<File>,
}

impl std::fmt::Debug for MappingOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappingOwner")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl MappingOwner {
    pub(crate) fn map_file(file: &File, expected_bytes: u64) -> io::Result<Arc<Self>> {
        let owned = file.try_clone()?;
        let actual_len = owned.metadata()?.len();
        if actual_len != expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Mapped file length does not match expected size.",
            ));
        }
        let len = usize::try_from(expected_bytes)
            .map_err(|_| io::Error::other("Mapped file length exceeds address space."))?;
        if len == 0 {
            return Ok(Arc::new(Self {
                len: 0,
                view: None,
                _mapping: None,
                _file: Some(owned),
            }));
        }

        // SAFETY: `owned` is an open read-only file handle whose size was verified to be
        // nonzero; `PAGE_READONLY` with zero max size creates an immutable section for
        // the file's entire length without security attributes or global name.
        let handle = unsafe {
            CreateFileMappingW(
                owned.as_raw_handle(),
                ptr::null(),
                PAGE_READONLY,
                0,
                0,
                ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mapping = MappingHandle(handle);

        // SAFETY: `mapping.0` is a valid read-only section object covering `len` bytes;
        // requesting a read-only view from offset 0 returns either null or a valid
        // view base at least `len` bytes long.
        let view_addr = unsafe { MapViewOfFile(mapping.0, FILE_MAP_READ, 0, 0, len) };
        let Some(base) = NonNull::new(view_addr.Value.cast::<u8>()) else {
            return Err(io::Error::last_os_error());
        };
        let view = MappedView(base);

        Ok(Arc::new(Self {
            len,
            view: Some(view),
            _mapping: Some(mapping),
            _file: Some(owned),
        }))
    }

    pub(crate) fn close_inherited_handle(raw_handle: usize) {
        let handle: HANDLE = ptr::without_provenance_mut::<c_void>(raw_handle);
        if raw_handle == 0
            || raw_handle == usize::MAX
            || u64::try_from(raw_handle).is_ok_and(|value| value == u64::from(u32::MAX))
            || handle.is_null()
            || ptr::eq(handle, INVALID_HANDLE_VALUE)
        {
            return;
        }
        drop(MappingHandle(handle));
    }

    pub(crate) fn map_inherited_section(
        raw_handle: usize,
        expected_bytes: u64,
    ) -> io::Result<Arc<Self>> {
        let handle: HANDLE = ptr::without_provenance_mut::<c_void>(raw_handle);
        if raw_handle == 0
            || raw_handle == usize::MAX
            || u64::try_from(raw_handle).is_ok_and(|value| value == u64::from(u32::MAX))
            || handle.is_null()
            || ptr::eq(handle, INVALID_HANDLE_VALUE)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Inherited section handle is invalid.",
            ));
        }
        // Immediately wrap the inherited handle so every error path closes it once on Drop.
        let mapping = MappingHandle(handle);

        if expected_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Inherited section requires a positive byte length.",
            ));
        }
        let len = usize::try_from(expected_bytes)
            .map_err(|_| io::Error::other("Inherited section length exceeds address space."))?;

        // SAFETY: `mapping.0` is a non-null inherited handle owned by `MappingHandle`.
        // Probing `FILE_MAP_WRITE` must fail for a read-only section; if Windows
        // grants a writable view, unmap it immediately via `MappedView` and fail closed.
        let writable_addr = unsafe { MapViewOfFile(mapping.0, FILE_MAP_WRITE, 0, 0, 1) };
        if let Some(writable_base) = NonNull::new(writable_addr.Value.cast::<u8>()) {
            let _writable_view = MappedView(writable_base);
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Inherited section handle must not permit writable mapping.",
            ));
        }

        // SAFETY: `mapping.0` is a non-writable section handle wrapped in `MappingHandle`;
        // requesting a read-only view of `len` bytes from offset 0 returns either null
        // or a view base whose commitment, protection, and size are checked below.
        let view_addr = unsafe { MapViewOfFile(mapping.0, FILE_MAP_READ, 0, 0, len) };
        let Some(base) = NonNull::new(view_addr.Value.cast::<u8>()) else {
            return Err(io::Error::last_os_error());
        };
        let view = MappedView(base);

        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `base` is the live mapped view base and `mbi` is a mutable
        // `MEMORY_BASIC_INFORMATION` buffer of exact struct byte length.
        let queried = unsafe {
            VirtualQuery(
                base.as_ptr().cast::<c_void>(),
                &raw mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 {
            return Err(io::Error::last_os_error());
        }
        if queried < size_of::<MEMORY_BASIC_INFORMATION>()
            || mbi.State != MEM_COMMIT
            || mbi.Protect != PAGE_READONLY
            || mbi.RegionSize < len
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Inherited section failed committed PAGE_READONLY size verification.",
            ));
        }

        Ok(Arc::new(Self {
            len,
            view: Some(view),
            _mapping: Some(mapping),
            _file: None,
        }))
    }

    pub(crate) const fn as_bytes(&self) -> &[u8] {
        let Some(view) = &self.view else {
            return &[];
        };
        // SAFETY: when `self.view` is `Some`, `self.len > 0` and `view.0` points to
        // `self.len` immutable mapped bytes kept alive for writes until `Drop`.
        unsafe { std::slice::from_raw_parts(view.0.as_ptr(), self.len) }
    }

    pub(crate) fn prefetch_range(&self, offset: usize, len: usize) {
        let Some(slice) = offset
            .checked_add(len)
            .and_then(|end| self.as_bytes().get(offset..end))
        else {
            return;
        };
        if slice.is_empty() {
            return;
        }
        let mut entry = WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: slice.as_ptr().cast_mut().cast::<c_void>(),
            NumberOfBytes: slice.len(),
        };
        // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the calling process.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: `process` is the current process pseudo-handle and `entry` points to
        // a single live `WIN32_MEMORY_RANGE_ENTRY` describing a valid mapped slice.
        let _ = unsafe { PrefetchVirtualMemory(process, 1, &raw mut entry, 0) };
    }

    pub(crate) fn retire_range(&self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        let Some(end) = offset.checked_add(len) else {
            return;
        };
        if end > self.as_bytes().len() {
            return;
        }
        let (first, last) = crate::mmap::inward_align_range(offset, end, system_page_size());
        if first >= last {
            return;
        }
        let Some(aligned) = self.as_bytes().get(first..last) else {
            return;
        };
        let ptr = aligned.as_ptr().cast_mut().cast::<c_void>();
        // SAFETY: `aligned` points to complete OS pages inside the live read-only mapped view;
        // `VirtualUnlock` only advises Windows to retire unlocked working-set pages and keeps
        // the mapped view valid.
        let unlocked = unsafe { VirtualUnlock(ptr, aligned.len()) };
        if unlocked == 0 {
            // SAFETY: `GetLastError` reads the calling thread's last Win32 error code immediately
            // after `VirtualUnlock` returns zero (`ERROR_NOT_LOCKED` is expected for unlocked pages).
            let error = unsafe { GetLastError() };
            let _ = error == ERROR_NOT_LOCKED;
        }
    }
}

pub(crate) fn system_page_size() -> usize {
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let mut info = SYSTEM_INFO::default();
        // SAFETY: `info` is a valid mutable `SYSTEM_INFO` struct populated by `GetSystemInfo`.
        unsafe { GetSystemInfo(&raw mut info) };
        let size = usize::try_from(info.dwPageSize).unwrap_or(0);
        if size.is_power_of_two() && size != 0 {
            size
        } else {
            4096
        }
    })
}

#[cfg(test)]
pub(crate) fn is_page_resident(addr: *const u8) -> io::Result<bool> {
    use windows_sys::Win32::System::ProcessStatus::{
        PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx,
    };

    let mut info = PSAPI_WORKING_SET_EX_INFORMATION {
        VirtualAddress: addr.cast_mut().cast::<c_void>(),
        ..Default::default()
    };
    let cb = u32::try_from(size_of::<PSAPI_WORKING_SET_EX_INFORMATION>())
        .map_err(|_| io::Error::other("PSAPI_WORKING_SET_EX_INFORMATION size exceeds u32"))?;
    // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the calling process.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: `process` is the current process pseudo-handle and `info` points to a valid
    // `PSAPI_WORKING_SET_EX_INFORMATION` entry whose byte length equals `cb`.
    let ok = unsafe { QueryWorkingSetEx(process, (&raw mut info).cast::<c_void>(), cb) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `VirtualAttributes` is a repr(C) union initialized by `QueryWorkingSetEx`;
    // reading `Flags` inspects bit 0 (`Valid`) without violating alignment or aliasing.
    let flags = unsafe { info.VirtualAttributes.Flags };
    Ok((flags & 1) != 0)
}

#[cfg(test)]
pub(crate) fn create_test_section(file: &File, writable: bool) -> io::Result<usize> {
    let protect = if writable {
        PAGE_READWRITE
    } else {
        PAGE_READONLY
    };
    // SAFETY: `file` is an open file handle; creating an unnamed section for its
    // full extent returns either null or a valid section handle owned by the caller.
    let handle = unsafe {
        CreateFileMappingW(
            file.as_raw_handle(),
            ptr::null(),
            protect,
            0,
            0,
            ptr::null(),
        )
    };
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(handle.addr())
}
