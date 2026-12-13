//! Safe read-only file-mapping views and chunked prefetched SHA-256 verification.

use std::fs::File;
use std::io;
use std::ops::Deref;
#[cfg(windows)]
use std::sync::{Arc, Weak};
#[cfg(windows)]
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};

#[cfg(windows)]
use crate::Sha256;
#[cfg(windows)]
use crate::mmap_windows::MappingOwner;

const HASH_CHUNK_BYTES: usize = 4 * 1024 * 1024;
#[cfg(any(windows, test))]
const PREFETCH_WINDOW_BYTES: usize = 16 * 1024 * 1024;
#[cfg(windows)]
const MIN_PIPELINED_HASH_BYTES: usize = 4 * PREFETCH_WINDOW_BYTES;

#[cfg(windows)]
fn hash_mapped_windows(
    bytes: &[u8],
    checkpoint: &mut (impl FnMut(u64) -> io::Result<()> + ?Sized),
    mut prefetch_window: impl FnMut(usize, usize),
) -> io::Result<[u8; 32]> {
    let mut hash = Sha256::new()?;
    for (index, chunk) in bytes.chunks(HASH_CHUNK_BYTES).enumerate() {
        let offset = index * HASH_CHUNK_BYTES;
        checkpoint(u64::try_from(offset).map_err(io::Error::other)?)?;
        if offset.is_multiple_of(PREFETCH_WINDOW_BYTES) {
            prefetch_window(offset, (bytes.len() - offset).min(PREFETCH_WINDOW_BYTES));
        }
        hash.update(chunk)?;
    }
    checkpoint(u64::try_from(bytes.len()).map_err(io::Error::other)?)?;
    hash.finish()
}

#[cfg(windows)]
fn hash_mapped_windows_pipelined(
    bytes: &[u8],
    checkpoint: &mut (impl FnMut(u64) -> io::Result<()> + ?Sized),
    prefetch: &(impl Fn(usize, usize) + Sync + ?Sized),
) -> io::Result<[u8; 32]> {
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (pending, windows) = mpsc::sync_channel::<(usize, usize)>(1);
        let worker_finished = &finished;
        let Ok(worker) = std::thread::Builder::new().spawn_scoped(scope, move || {
            for (offset, len) in windows {
                if worker_finished.load(Ordering::Acquire) {
                    break;
                }
                prefetch(offset, len);
            }
        }) else {
            return hash_mapped_windows(bytes, checkpoint, prefetch);
        };
        let result = hash_mapped_windows(bytes, checkpoint, |offset, len| {
            if offset == 0 {
                prefetch(offset, len);
            }
            let next = offset + len;
            if next < bytes.len() {
                // Skip an advisory hint if the worker is already busy with its
                // current and pending windows. Mapped reads still cover every byte.
                let next_len = (bytes.len() - next).min(PREFETCH_WINDOW_BYTES);
                let _ = pending.try_send((next, next_len));
            }
        });
        finished.store(true, Ordering::Release);
        drop(pending);
        let _ = worker.join();
        result
    })
}

#[cfg(any(windows, test))]
pub(crate) const fn inward_align_range(
    first: usize,
    last: usize,
    page_size: usize,
) -> (usize, usize) {
    if page_size == 0 || !page_size.is_power_of_two() || first >= last {
        return (first, first);
    }
    let mask = page_size - 1;
    let offset_in_page = first & mask;
    let aligned_first = if offset_in_page == 0 {
        first
    } else {
        first.saturating_add(page_size - offset_in_page)
    };
    let aligned_last = last & !mask;
    if aligned_last <= aligned_first {
        (aligned_first, aligned_first)
    } else {
        (aligned_first, aligned_last)
    }
}

#[cfg(any(windows, test))]
fn hint_rows(
    offset: usize,
    len: usize,
    rows: &mut [usize],
    row_bytes: usize,
    page_size: usize,
    mut hint: impl FnMut(usize, usize),
) -> usize {
    let Some(limit) = offset.checked_add(len) else {
        return 0;
    };
    if rows.len() > 2048 || !page_size.is_power_of_two() || row_bytes == 0 {
        return 0;
    }
    let row_count = len / row_bytes;
    if !len.is_multiple_of(row_bytes) || rows.iter().any(|&row| row >= row_count) {
        return 0;
    }
    rows.sort_unstable();
    let Some((&first, rest)) = rows.split_first() else {
        return 0;
    };

    // All complete rows fit below limit. Count whole pages in file coordinates,
    // including partial pages shared with the tensors on either side.
    let pages = |row: usize| {
        let start = offset + row * row_bytes;
        start / page_size..(start + row_bytes).div_ceil(page_size)
    };
    let mut remaining = PREFETCH_WINDOW_BYTES / page_size;
    let mut count = 0;
    let mut offer = |range: std::ops::Range<usize>| {
        if range.len() <= remaining {
            remaining -= range.len();
            let start = (range.start * page_size).max(offset);
            let end = range.end.saturating_mul(page_size).min(limit);
            hint(start, end - start);
            count += 1;
        }
    };
    let mut pending = pages(first);
    for &row in rest {
        let next = pages(row);
        if next.start > pending.end {
            offer(pending);
            pending = next;
        } else {
            pending.end = next.end;
        }
    }
    offer(pending);
    count
}

/// Returns whether read-only file mapping is available on this platform.
#[must_use]
pub const fn is_supported() -> bool {
    cfg!(windows)
}

/// Closes an unconsumed inherited Windows section handle without mapping a view.
#[cfg(windows)]
pub fn close_inherited_handle(raw_handle: usize) {
    MappingOwner::close_inherited_handle(raw_handle);
}

/// An immutable whole-file read-only memory mapping backed by an open shared file lock.
#[derive(Clone, Debug)]
pub struct MappedReadOnlyFile {
    #[cfg(windows)]
    owner: Arc<MappingOwner>,
    #[cfg(not(windows))]
    _private: (),
}

/// An immutable reference-counted byte range backed by a [`MappedReadOnlyFile`].
#[derive(Clone, Debug)]
pub struct MappedSlice {
    #[cfg(windows)]
    owner: Arc<MappingOwner>,
    #[cfg(windows)]
    offset: usize,
    #[cfg(windows)]
    len: usize,
    #[cfg(not(windows))]
    _private: (),
}

/// A weak non-owning handle to a [`MappedSlice`].
#[derive(Clone, Debug)]
pub struct WeakMappedSlice {
    #[cfg(windows)]
    owner: Weak<MappingOwner>,
    #[cfg(windows)]
    offset: usize,
    #[cfg(windows)]
    len: usize,
    #[cfg(not(windows))]
    _private: (),
}

impl MappedReadOnlyFile {
    /// Maps an already opened read-only `file` covering `expected_bytes`.
    ///
    /// Returns `Ok(None)` on targets where native read-only mapping is not enabled.
    ///
    /// # Errors
    /// Returns an I/O error if the file length differs from `expected_bytes`,
    /// exceeds the address space, or fails OS section/view creation.
    pub fn try_map(file: &File, expected_bytes: u64) -> io::Result<Option<Self>> {
        #[cfg(windows)]
        {
            MappingOwner::map_file(file, expected_bytes).map(|owner| Some(Self { owner }))
        }
        #[cfg(not(windows))]
        {
            let _ = (file, expected_bytes);
            Ok(None)
        }
    }

    /// Maps an inherited read-only Windows section handle covering `expected_bytes`.
    ///
    /// Takes ownership of `raw_handle` immediately and closes it on every error
    /// path as well as on [`Drop`]. Rejects null/invalid handles, zero sizes,
    /// writable section handles, uncommitted views, non-`PAGE_READONLY` views,
    /// and undersized sections.
    ///
    /// # Errors
    /// Returns an I/O error if the handle is invalid, permits write access,
    /// fails `MapViewOfFile`, or fails `VirtualQuery` verification.
    #[cfg(windows)]
    pub fn from_inherited_section(raw_handle: usize, expected_bytes: u64) -> io::Result<Self> {
        MappingOwner::map_inherited_section(raw_handle, expected_bytes).map(|owner| Self { owner })
    }

    /// Returns the total byte length of the mapped file.
    #[must_use]
    pub fn len(&self) -> usize {
        #[cfg(windows)]
        {
            self.owner.as_bytes().len()
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    /// Returns `true` when the mapped file has zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the entire mapped file as an immutable byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        #[cfg(windows)]
        {
            self.owner.as_bytes()
        }
        #[cfg(not(windows))]
        {
            &[]
        }
    }

    /// Issues an advisory OS prefetch hint for `offset..offset + len` when in bounds.
    pub fn prefetch_range(&self, offset: usize, len: usize) {
        #[cfg(windows)]
        {
            self.owner.prefetch_range(offset, len);
        }
        #[cfg(not(windows))]
        {
            let _ = (offset, len);
        }
    }

    /// Advises the OS to retire complete pages inside `offset..offset + len` from
    /// the process working set while preserving boundary pages and the live view.
    pub fn retire_range(&self, offset: usize, len: usize) {
        #[cfg(windows)]
        {
            self.owner.retire_range(offset, len);
        }
        #[cfg(not(windows))]
        {
            let _ = (offset, len);
        }
    }

    /// Creates a cheap reference-counted zero-copy slice view covering `offset..offset + len`.
    ///
    /// # Errors
    /// Returns `InvalidInput` if `offset + len` overflows or exceeds the mapped file length.
    pub fn slice(&self, offset: usize, len: usize) -> io::Result<MappedSlice> {
        let in_bounds = offset
            .checked_add(len)
            .is_some_and(|end| end <= self.as_bytes().len());
        if !in_bounds {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Mapped tensor slice falls outside the verified file range.",
            ));
        }
        #[cfg(windows)]
        {
            Ok(MappedSlice {
                owner: Arc::clone(&self.owner),
                offset,
                len,
            })
        }
        #[cfg(not(windows))]
        {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Read-only file mapping is unsupported on this target.",
            ))
        }
    }

    /// Computes SHA-256 in order with 4 MiB checkpoints and distinct 16 MiB
    /// read-ahead hints. Large files offer the next window to a bounded worker
    /// which is joined before returning.
    ///
    /// # Errors
    /// Returns any checkpoint cancellation error or OS SHA-256 error.
    pub fn sha256_with_checkpoint(
        &self,
        checkpoint: &mut (impl FnMut(u64) -> io::Result<()> + ?Sized),
    ) -> io::Result<[u8; 32]> {
        #[cfg(not(windows))]
        {
            let _ = (checkpoint, HASH_CHUNK_BYTES);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Read-only file mapping is unsupported on this target.",
            ))
        }
        #[cfg(windows)]
        {
            let bytes = self.as_bytes();
            let prefetch = |offset, len| self.prefetch_range(offset, len);
            if bytes.len() >= MIN_PIPELINED_HASH_BYTES {
                hash_mapped_windows_pipelined(bytes, checkpoint, &prefetch)
            } else {
                hash_mapped_windows(bytes, checkpoint, prefetch)
            }
        }
    }

    /// Computes the SHA-256 digest of the entire mapped file in a single pass.
    ///
    /// # Errors
    /// Returns an OS SHA-256 error if hashing fails.
    pub fn sha256(&self) -> io::Result<[u8; 32]> {
        self.sha256_with_checkpoint(&mut |_| Ok(()))
    }
}

impl MappedSlice {
    /// Offer the pages of fixed-width rows as merged, slice-bounded prefetch hints.
    ///
    /// The scratch row IDs may be sorted in place. Invalid rows, incomplete
    /// tables, more than 2,048 IDs or unsupported mappings yield no hints.
    /// Skip ranges that would exceed 16 MiB of pages per call. The returned
    /// count measures ranges offered, with no guarantee of residency.
    pub fn prefetch_rows(&self, rows: &mut [usize], row_bytes: usize) -> usize {
        #[cfg(windows)]
        {
            hint_rows(
                self.offset,
                self.len,
                rows,
                row_bytes,
                crate::mmap_windows::system_page_size(),
                |offset, len| self.owner.prefetch_range(offset, len),
            )
        }
        #[cfg(not(windows))]
        {
            let _ = (rows, row_bytes);
            0
        }
    }

    /// Returns the immutable byte slice covered by this view.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(windows)]
        {
            let end = self.offset.saturating_add(self.len);
            &self.owner.as_bytes()[self.offset..end]
        }
        #[cfg(not(windows))]
        {
            &[]
        }
    }

    /// Returns `true` when `this` and `other` reference the same byte range of
    /// the same underlying file mapping.
    #[must_use]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        #[cfg(windows)]
        {
            Arc::ptr_eq(&this.owner, &other.owner)
                && this.offset == other.offset
                && this.len == other.len
        }
        #[cfg(not(windows))]
        {
            let _ = (this, other);
            false
        }
    }

    /// Returns the strong reference count of the underlying mapping owner.
    #[must_use]
    pub fn strong_count(this: &Self) -> usize {
        #[cfg(windows)]
        {
            Arc::strong_count(&this.owner)
        }
        #[cfg(not(windows))]
        {
            let _ = this;
            0
        }
    }

    /// Advises the OS to retire complete interior pages covered by this slice from
    /// the process working set while keeping partial boundary pages and the mapped
    /// view intact.
    pub fn retire_working_set(&self) {
        #[cfg(windows)]
        {
            self.owner.retire_range(self.offset, self.len);
        }
    }

    /// Creates a weak non-owning handle to this mapped slice.
    #[must_use]
    pub fn downgrade(&self) -> WeakMappedSlice {
        #[cfg(windows)]
        {
            WeakMappedSlice {
                owner: Arc::downgrade(&self.owner),
                offset: self.offset,
                len: self.len,
            }
        }
        #[cfg(not(windows))]
        {
            WeakMappedSlice { _private: () }
        }
    }
}

impl Deref for MappedSlice {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for MappedSlice {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl WeakMappedSlice {
    /// Attempts to upgrade this weak handle back into a [`MappedSlice`].
    #[must_use]
    pub fn upgrade(&self) -> Option<MappedSlice> {
        #[cfg(windows)]
        {
            self.owner.upgrade().map(|owner| MappedSlice {
                owner,
                offset: self.offset,
                len: self.len,
            })
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use crate::hash_bytes;
    #[cfg(windows)]
    use std::io::{Read, Seek, SeekFrom, Write};
    #[cfg(windows)]
    use std::sync::atomic::AtomicU64;

    #[cfg(windows)]
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    #[cfg(windows)]
    struct TempFile(std::path::PathBuf);

    #[cfg(windows)]
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn mapped_row_hints_merge_in_file_pages_and_clip_to_unaligned_slice() {
        let boundary = 1_usize << 32;
        let mut hints = Vec::new();
        let count = hint_rows(
            boundary - 512,
            30 * 512,
            &mut [29, 1, 0, 9, 1],
            512,
            4096,
            |offset, len| hints.push(offset..offset + len),
        );
        assert_eq!(count, 2);
        assert_eq!(
            hints,
            [
                boundary - 512..boundary + 8192,
                boundary + 12_288..boundary + 14_848,
            ]
        );
        hints.clear();
        hint_rows(3900, 3 * 1536, &mut [0], 1536, 4096, |offset, len| {
            hints.push(offset..offset + len);
        });
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0], 3900..8192);
    }

    #[test]
    fn mapped_row_hints_validate_before_issuing_and_limit_page_traffic() {
        let mut hints = Vec::new();
        let mut record = |offset, len| hints.push((offset, len));
        for (offset, len, width, row) in [
            (0, 8192, 1, usize::MAX),
            (0, 8192, 1, 8192),
            (usize::MAX, 8192, 1, 1),
            (0, 8192, 0, 1),
            (0, 8192, 3, 1),
            (1, PREFETCH_WINDOW_BYTES, PREFETCH_WINDOW_BYTES, 0),
        ] {
            assert_eq!(
                hint_rows(offset, len, &mut [0, row], width, 4096, &mut record),
                0
            );
        }
        let mut oversized = vec![0; 2049];
        assert_eq!(hint_rows(0, 4096, &mut oversized, 1, 4096, &mut record), 0);
        assert_eq!(hint_rows(0, 4096, &mut [], 1, 4096, &mut record), 0);
        assert_eq!(hint_rows(0, 4096, &mut [0], 1, 0, &mut record), 0);
        let width = PREFETCH_WINDOW_BYTES;
        assert_eq!(hint_rows(0, 3 * width, &mut [0, 2], width, 4096, record), 1);
        assert_eq!(hints, [(0, width)]);
    }

    #[test]
    #[cfg(windows)]
    fn mapped_row_hints_leave_the_entire_slice_readable() -> io::Result<()> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "bonsai-native-hash-rows-{}-{id}.bin",
            std::process::id()
        ));
        let _guard = TempFile(path.clone());
        let page = crate::mmap_windows::system_page_size();
        let payload = vec![0x47; 6 * page + 1];
        std::fs::write(&path, &payload)?;
        let file = File::open(&path)?;
        let mapped = MappedReadOnlyFile::try_map(&file, file.metadata()?.len())?
            .ok_or_else(|| io::Error::other("expected Windows file mapping"))?;
        let table = mapped.slice(1, 6 * page)?;
        drop(mapped);
        assert_eq!(table.prefetch_rows(&mut [5, 0, 5], page), 2);
        assert_eq!(table.prefetch_rows(&mut [0, 6], page), 0);
        assert_eq!(&*table, &payload[1..]);
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn mapped_sha256_and_slices_match_contiguous_bytes() -> io::Result<()> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "bonsai-native-hash-mmap-{}-{id}.bin",
            std::process::id()
        ));
        let _guard = TempFile(path.clone());
        let mut payload = vec![0_u8; MIN_PIPELINED_HASH_BYTES + 123];
        for (i, byte) in payload.iter_mut().step_by(4093).enumerate() {
            *byte = u8::try_from((i * 131 + 17) & 0xff).map_err(io::Error::other)?;
        }
        *payload
            .last_mut()
            .ok_or_else(|| io::Error::other("missing short tail"))? = 0x79;
        {
            let mut file = File::create(&path)?;
            file.write_all(&payload)?;
            file.flush()?;
        }

        let file = File::open(&path)?;
        let expected_len = u64::try_from(payload.len()).map_err(io::Error::other)?;
        let mapped = MappedReadOnlyFile::try_map(&file, expected_len)?
            .ok_or_else(|| io::Error::other("expected Windows file mapping"))?;
        assert_eq!(mapped.as_bytes().len(), payload.len());
        assert_eq!(mapped.sha256()?, hash_bytes(&payload)?);

        let a = mapped.slice(1024, 4096)?;
        let a_clone = a.clone();
        let b = mapped.slice(1024 + 4096, 4096)?;
        assert_eq!(&*a, &payload[1024..5120]);
        assert_eq!(&*b, &payload[5120..9216]);
        assert!(MappedSlice::ptr_eq(&a, &a_clone));
        assert!(!MappedSlice::ptr_eq(&a, &b));

        let weak = a.downgrade();
        assert!(weak.upgrade().is_some());
        drop(mapped);
        drop(a);
        drop(a_clone);
        assert!(weak.upgrade().is_some());
        drop(b);
        assert!(weak.upgrade().is_none());

        let mut recheck = File::open(&path)?;
        recheck.seek(SeekFrom::Start(0))?;
        let mut head = [0_u8; 4];
        recheck.read_exact(&mut head)?;
        assert_eq!(head, payload[..4]);
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn mapped_hash_hints_cover_distinct_windows_and_hash_the_short_tail() -> io::Result<()> {
        let mut payload = vec![0_u8; PREFETCH_WINDOW_BYTES + HASH_CHUNK_BYTES + 3];
        payload[PREFETCH_WINDOW_BYTES] = 0x9a;
        let end = payload.len();
        payload[end - 1] = 0x39;
        let mut hints = Vec::new();
        let mut checks = Vec::new();
        let digest = hash_mapped_windows(
            &payload,
            &mut |offset| {
                checks.push(usize::try_from(offset).map_err(io::Error::other)?);
                Ok(())
            },
            |offset, len| hints.push((offset, len)),
        )?;
        assert_eq!(digest, hash_bytes(&payload)?);
        assert_eq!(
            hints,
            [
                (0, PREFETCH_WINDOW_BYTES),
                (PREFETCH_WINDOW_BYTES, HASH_CHUNK_BYTES + 3),
            ]
        );
        assert!(
            checks.into_iter().eq((0..end)
                .step_by(HASH_CHUNK_BYTES)
                .chain(std::iter::once(end)))
        );
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn mapped_hash_keeps_checking_cancellation_with_a_full_hint_queue() {
        use std::{sync::Mutex, time::Duration};

        let payload = vec![0_u8; 3 * PREFETCH_WINDOW_BYTES + 1];
        let timeout = Duration::from_secs(5);
        let (started, wait_for_start) = mpsc::channel();
        let (cancel, wait_for_cancel) = mpsc::channel();
        let wait_for_cancel = Mutex::new(wait_for_cancel);
        let joined = AtomicBool::new(false);
        let hash = hash_mapped_windows_pipelined(
            &payload,
            &mut |offset| {
                let offset = usize::try_from(offset).map_err(io::Error::other)?;
                if offset == HASH_CHUNK_BYTES {
                    wait_for_start
                        .recv_timeout(timeout)
                        .map_err(io::Error::other)?;
                }
                if offset == 2 * PREFETCH_WINDOW_BYTES + HASH_CHUNK_BYTES {
                    cancel.send(()).map_err(io::Error::other)?;
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                Ok(())
            },
            &|offset, _| {
                if offset == PREFETCH_WINDOW_BYTES {
                    let _ = started.send(());
                    joined.store(
                        wait_for_cancel
                            .lock()
                            .is_ok_and(|receiver| receiver.recv_timeout(timeout).is_ok()),
                        Ordering::Release,
                    );
                }
            },
        );
        assert!(hash.is_err_and(|error| error.kind() == io::ErrorKind::Interrupted));
        assert!(joined.load(Ordering::Acquire));
    }

    #[test]
    fn inward_align_range_covers_partial_and_aligned_boundaries() {
        assert_eq!(inward_align_range(0, 0, 4096), (0, 0));
        assert_eq!(inward_align_range(100, 50, 4096), (100, 100));
        assert_eq!(inward_align_range(100, 4000, 4096), (4096, 4096));
        assert_eq!(inward_align_range(2048, 6144, 4096), (4096, 4096));
        assert_eq!(inward_align_range(0, 8192, 4096), (0, 8192));
        assert_eq!(inward_align_range(2048, 22528, 4096), (4096, 20480));
        assert_eq!(inward_align_range(0, 8192, 0), (0, 0));
        assert_eq!(inward_align_range(0, 8192, 3000), (0, 0));
    }

    #[test]
    #[cfg(windows)]
    fn retire_working_set_evicts_interior_pages_and_preserves_boundaries() -> io::Result<()> {
        let page_size = crate::mmap_windows::system_page_size();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "bonsai-native-hash-retire-{}-{id}.bin",
            std::process::id()
        ));
        let _guard = TempFile(path.clone());
        let total_pages = 8_usize;
        let payload_len = total_pages * page_size;
        let mut payload = vec![0_u8; payload_len];
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte = u8::try_from((i * 73 + 19) & 0xff).map_err(io::Error::other)?;
        }
        {
            let mut file = File::create(&path)?;
            file.write_all(&payload)?;
            file.flush()?;
        }

        let file = File::open(&path)?;
        let expected_len = u64::try_from(payload.len()).map_err(io::Error::other)?;
        let mapped = MappedReadOnlyFile::try_map(&file, expected_len)?
            .ok_or_else(|| io::Error::other("expected Windows file mapping"))?;
        let base_ptr = mapped.as_bytes().as_ptr();

        // Fault pages 0..=5 into the working set.
        for page in 0..6_usize {
            let offset = page * page_size;
            std::hint::black_box(mapped.as_bytes()[offset]);
            assert!(
                crate::mmap_windows::is_page_resident(base_ptr.wrapping_add(offset))?,
                "page {page} should be resident after fault-in"
            );
        }

        // Retire a slice spanning [page 0.5 .. page 5.5]: interior complete pages 1..=4
        // must be retired while partial boundary pages 0 and 5 remain resident.
        let slice_start = page_size / 2;
        let slice_len = 5 * page_size;
        let slice = mapped.slice(slice_start, slice_len)?;
        slice.retire_working_set();

        assert!(
            crate::mmap_windows::is_page_resident(base_ptr)?,
            "leading partial page 0 must remain resident"
        );
        for page in 1..5_usize {
            assert!(
                !crate::mmap_windows::is_page_resident(base_ptr.wrapping_add(page * page_size))?,
                "interior complete page {page} should be retired from working set"
            );
        }
        assert!(
            crate::mmap_windows::is_page_resident(base_ptr.wrapping_add(5 * page_size))?,
            "trailing partial page 5 must remain resident"
        );

        // Live view and all slice bytes must remain readable after working-set retirement.
        assert_eq!(&*slice, &payload[slice_start..slice_start + slice_len]);
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn inherited_section_accepts_readonly_and_rejects_invalid_undersized_and_writable()
    -> io::Result<()> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "bonsai-native-hash-inherited-{}-{id}.bin",
            std::process::id()
        ));
        let _guard = TempFile(path.clone());
        let mut payload = vec![0x3a_u8; 8192];
        payload[0] = 0x11;
        payload[4096] = 0x55;
        payload[8191] = 0xee;
        {
            let mut file = File::create(&path)?;
            file.write_all(&payload)?;
            file.flush()?;
        }

        // Valid PAGE_READONLY inherited section maps exact bytes and matches SHA-256.
        {
            let file = File::open(&path)?;
            let raw = crate::mmap_windows::create_test_section(&file, false)?;
            drop(file);
            let mapped = MappedReadOnlyFile::from_inherited_section(raw, 8192)?;
            assert_eq!(mapped.len(), 8192);
            assert_eq!(mapped.as_bytes(), payload.as_slice());
            assert_eq!(mapped.sha256()?, hash_bytes(&payload)?);
            let slice = mapped.slice(4096, 4096)?;
            assert_eq!(&*slice, &payload[4096..8192]);
        }

        // Invalid raw handles and zero expected_bytes fail closed (and close valid handle).
        assert!(MappedReadOnlyFile::from_inherited_section(0, 4096).is_err());
        assert!(MappedReadOnlyFile::from_inherited_section(usize::MAX, 4096).is_err());
        assert!(
            MappedReadOnlyFile::from_inherited_section(
                usize::try_from(u32::MAX).unwrap_or(0),
                4096
            )
            .is_err()
        );
        {
            let file = File::open(&path)?;
            let raw = crate::mmap_windows::create_test_section(&file, false)?;
            drop(file);
            assert!(MappedReadOnlyFile::from_inherited_section(raw, 0).is_err());
        }

        // Undersized section fails closed and closes the handle.
        {
            let file = File::open(&path)?;
            let raw = crate::mmap_windows::create_test_section(&file, false)?;
            drop(file);
            assert!(MappedReadOnlyFile::from_inherited_section(raw, 16_384).is_err());
        }

        // Writable PAGE_READWRITE section fails closed and closes the handle.
        {
            let writable_file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)?;
            let raw = crate::mmap_windows::create_test_section(&writable_file, true)?;
            drop(writable_file);
            let Err(err) = MappedReadOnlyFile::from_inherited_section(raw, 8192) else {
                return Err(io::Error::other(
                    "expected writable PAGE_READWRITE section rejection",
                ));
            };
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        }

        // All section handles and views were closed on drop/error, so file removal succeeds.
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
