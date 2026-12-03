//! Complete, bounded SHA-256 streams without retaining their payloads.
//!
//! Windows uses the operating system's CPU-dispatched CNG provider through an
//! isolated audited boundary. Other targets retain the portable Rust baseline.
//! Provider, read, length and cancellation failures never return a digest.

#![deny(unsafe_code)]

use std::io::{self, Read};

#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "The private audited CNG owner retains its handle and borrows input only during synchronous calls."
)]
mod windows;
#[cfg(windows)]
use windows::Sha256;

pub mod mmap;
#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "The private audited memory-map owner retains OS mapping handles and exposes checked immutable slices."
)]
mod mmap_windows;
#[allow(
    unsafe_code,
    reason = "Persistent scoped worker pool erases short-lived Sync closure borrows across joined dispatch frames."
)]
pub mod row_pool;

#[cfg(not(windows))]
mod portable;
#[cfg(not(windows))]
use portable::Sha256;

/// Hashes exactly `expected` bytes from the current position through EOF.
///
/// The caller owns a reusable, nonempty read buffer and a cancellation checkpoint
/// invoked before every read, including retries after interruption. No payload is
/// retained and no input is decoded or normalized. This function does not seek,
/// open files or change their sharing/identity protections. Use a bounded reader
/// when hashing one range within a larger stream.
///
/// # Errors
/// Rejects an empty buffer, short/long streams, overflow, failed reads or native
/// hashing, and checkpoint failure. No partial digest is returned on any error.
pub fn hash_reader(
    reader: &mut (impl Read + ?Sized),
    expected: u64,
    buffer: &mut [u8],
    checkpoint: &mut (impl FnMut() -> io::Result<()> + ?Sized),
) -> io::Result<[u8; 32]> {
    if buffer.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "SHA-256 requires a nonempty read buffer.",
        ));
    }
    let mut hash = Sha256::new()?;
    let mut total = 0_u64;
    loop {
        checkpoint()?;
        let count = match reader.read(buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        total = total
            .checked_add(u64::try_from(count).map_err(io::Error::other)?)
            .ok_or_else(|| io::Error::other("SHA-256 stream length overflow."))?;
        if total > expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SHA-256 stream exceeds the expected length.",
            ));
        }
        hash.update(&buffer[..count])?;
    }
    if total != expected {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "SHA-256 stream is shorter than the expected length.",
        ));
    }
    hash.finish()
}

#[cfg(windows)]
const HASH_BUFFER_BYTES: usize = 65_536;

/// Incremental SHA-256 digest state backed by Windows CNG (`Win32_Security_Cryptography`).
///
/// Uses hardware `ARMv8` SHA-2 instructions on Windows and the audited portable baseline elsewhere.
/// On Windows, small updates are staged into a bounded buffer to reduce OS boundary calls.
pub struct Hasher {
    inner: Sha256,
    #[cfg(windows)]
    buffer: Vec<u8>,
}

impl Hasher {
    /// Open a new incremental SHA-256 hash state.
    ///
    /// # Errors
    /// Returns an I/O error if the operating system cryptographic provider fails to initialize.
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            inner: Sha256::new()?,
            #[cfg(windows)]
            buffer: Vec::new(),
        })
    }

    /// Feed a contiguous slice of bytes into the SHA-256 digest state.
    ///
    /// # Errors
    /// Returns an I/O error if the cryptographic provider rejects the update or
    /// staging buffer allocation fails.
    pub fn update(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        #[cfg(not(windows))]
        {
            self.inner.update(bytes)
        }
        #[cfg(windows)]
        {
            if self.buffer.is_empty() && bytes.len() >= HASH_BUFFER_BYTES {
                return self.inner.update(bytes);
            }
            let available = HASH_BUFFER_BYTES.saturating_sub(self.buffer.len());
            if bytes.len() > available {
                self.inner.update(&self.buffer)?;
                self.buffer.clear();
                if bytes.len() >= HASH_BUFFER_BYTES {
                    return self.inner.update(bytes);
                }
            }
            if self.buffer.capacity() < HASH_BUFFER_BYTES {
                self.buffer
                    .try_reserve_exact(HASH_BUFFER_BYTES.saturating_sub(self.buffer.len()))?;
            }
            self.buffer.extend_from_slice(bytes);
            if self.buffer.len() == HASH_BUFFER_BYTES {
                self.inner.update(&self.buffer)?;
                self.buffer.clear();
            }
            Ok(())
        }
    }

    /// Finalize the SHA-256 digest and return the 32-byte hash.
    ///
    /// # Errors
    /// Returns an I/O error if the cryptographic provider fails to flush or finalize.
    pub fn finish(self) -> io::Result<[u8; 32]> {
        #[cfg(windows)]
        let Self {
            mut inner,
            mut buffer,
        } = self;
        #[cfg(not(windows))]
        let Self { inner } = self;
        #[cfg(windows)]
        if !buffer.is_empty() {
            inner.update(&buffer)?;
            buffer.clear();
        }
        inner.finish()
    }
}

/// Compute the 32-byte SHA-256 digest of an in-memory byte slice.
///
/// # Errors
/// Returns an I/O error if the cryptographic provider fails.
pub fn hash_bytes(bytes: &[u8]) -> io::Result<[u8; 32]> {
    #[cfg(windows)]
    {
        windows::hash_bytes(bytes)
    }
    #[cfg(not(windows))]
    {
        portable::hash_bytes(bytes)
    }
}
