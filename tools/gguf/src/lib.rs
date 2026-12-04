//! Bounded GGUF v3 tooling for verified artifacts, with opt-in pinned Prism types.
//!
//! Inspection skips tensor data unless a PQ2 census is requested. PTQ1 export
//! preserves raw weight symbols and scales; inference equivalence and performance
//! remain unqualified. PowerShell retains provisioning and external-path policy.

#![forbid(unsafe_code)]

#[cfg(feature = "report")]
mod census;
#[cfg(feature = "report")]
mod export;
mod inspect;
mod metadata;
pub mod stream;

#[cfg(feature = "report")]
use std::fs;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
#[cfg(feature = "report")]
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(feature = "report")]
use serde_json::Value;

use bonsai_native_hash::mmap::MappedReadOnlyFile;
pub use bonsai_native_hash::mmap::{MappedSlice, WeakMappedSlice};
pub use inspect::TensorDescriptor;
pub use metadata::{Metadata, MetadataArray, MetadataValue, MetadataValueRef};
pub use stream::{
    IndexPolicy, IndexValue, IndexedTensor, ParsedIndex, read_index, read_index_cancellable,
};

/// The only supported private GGUF tensor dialect.
pub const PRISM_DIALECT: &str = "Prism-73bfe6cc485554822f80c473a3c0c4f25e80f41b";
/// `NariQ` trellis-quantized GGUF tensor dialect (`TRL1`–`TRL6`, `I32`).
pub const NARIQ_DIALECT: &str = "NariQ-trellis-v1";
/// Immutable Prism codec revision used by the private dialect.
pub const CODEC_COMMIT: &str = "73bfe6cc485554822f80c473a3c0c4f25e80f41b";
/// A failed I/O, artifact verification, or bounded format operation.
pub type Error = Box<dyn std::error::Error + Send + Sync>;
/// A checked tooling result.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(windows)]
const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
const HASH_BUFFER_BYTES: usize = 1_048_576;
const MIN_MAPPED_MODEL_BYTES: u64 = 4 * 1024 * 1024;

pub(crate) fn invalid_data(message: impl Into<String>) -> Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}

fn open_read(path: &Path) -> Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1); // FILE_SHARE_READ: deny write/delete during use.
        options.custom_flags(FILE_FLAG_SEQUENTIAL_SCAN);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(invalid_data("GGUF: a regular input file is required."));
    }
    Ok(file)
}

#[cfg(feature = "report")]
fn path_basename(path: &Path, fallback: &str) -> String {
    path.file_name().map_or_else(
        || fallback.to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

#[cfg(feature = "report")]
pub(crate) fn digest_hex(hash: bonsai_native_hash::Hasher) -> Result<String> {
    Ok(bytes_hex(hash.finish()?))
}

fn bytes_hex(digest: [u8; 32]) -> String {
    const_hex::encode(digest)
}
pub(crate) fn hash_range(file: &mut File, start: u64, length: u64) -> Result<String> {
    let restore = file.stream_position()?;
    let result = (|| {
        file.seek(SeekFrom::Start(start))?;
        let mut buffer = Vec::new();
        buffer.try_reserve_exact(HASH_BUFFER_BYTES)?;
        buffer.resize(HASH_BUFFER_BYTES, 0);
        let digest = bonsai_native_hash::hash_reader(
            &mut Read::by_ref(file).take(length),
            length,
            &mut buffer,
            &mut || Ok(()),
        )?;
        Ok(bytes_hex(digest))
    })();
    file.seek(SeekFrom::Start(restore))?;
    result
}

fn validate_expected_identity(expected_bytes: u64, expected_sha256: &str) -> Result<()> {
    if expected_bytes == 0
        || expected_sha256.len() != 64
        || !expected_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(invalid_data(
            "GGUF: a positive byte count and 64-digit SHA-256 are required.",
        ));
    }
    Ok(())
}

fn verify_with_optional_mapping(
    file: &mut File,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<Option<MappedReadOnlyFile>> {
    validate_expected_identity(expected_bytes, expected_sha256)?;
    if file.metadata()?.len() != expected_bytes {
        return Err(invalid_data("GGUF: artifact size mismatch."));
    }
    if expected_bytes >= MIN_MAPPED_MODEL_BYTES
        && let Some(mapped) = MappedReadOnlyFile::try_map(file, expected_bytes)?
    {
        let actual_hex = bytes_hex(mapped.sha256()?);
        if !actual_hex.eq_ignore_ascii_case(expected_sha256) {
            return Err(invalid_data("GGUF: artifact SHA-256 mismatch."));
        }
        return Ok(Some(mapped));
    }
    if !hash_range(file, 0, expected_bytes)?.eq_ignore_ascii_case(expected_sha256) {
        return Err(invalid_data("GGUF: artifact SHA-256 mismatch."));
    }
    Ok(None)
}

fn verify_file(file: &mut File, expected_bytes: u64, expected_sha256: &str) -> Result<()> {
    let _ = verify_with_optional_mapping(file, expected_bytes, expected_sha256)?;
    Ok(())
}

/// Verifies and retains bounded vocabulary metadata, including legacy GGUF v2.
///
/// Version 2 is admitted only for files without model tensors. Version 3 retains
/// the ordinary stock descriptor checks; no tensor payload is read. Verified
/// model execution and artifact inspection retain their strict v3 contract.
///
/// # Errors
/// Rejects identity mismatches, unsupported versions, v2 model tensors, malformed
/// metadata, invalid extents and metadata exceeding `memory_limit`.
pub fn read_vocabulary(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
    memory_limit: usize,
) -> Result<Metadata> {
    let mut file = open_read(path)?;
    verify_file(&mut file, expected_bytes, expected_sha256)?;
    Ok(inspect::inspect_vocabulary(&mut file, path, memory_limit)?.metadata)
}

/// A bounded model header and the exact file handle whose identity was checked.
///
/// Unlike the inspection report, this retains tokenizer strings and complete
/// arrays. Header retention is charged conservatively against the supplied
/// budget before allocating string/array payloads. Parsing additionally uses a
/// fixed 64 KiB input buffer and bounded descriptor-validation bookkeeping.
/// Buffered reads can include bytes beyond the header; no tensor payload is
/// materialized or retained by header parsing. Later payload reads seek to
/// their validated absolute offsets through the same verified file handle.
/// On Windows the handle denies concurrent writes and deletion for its lifetime.
pub struct VerifiedModel {
    file: Option<File>,
    mapped: Option<MappedReadOnlyFile>,
    inspection: inspect::Inspection,
}

impl VerifiedModel {
    /// Verifies file identity and parses the existing bounded GGUF v3 dialect.
    ///
    /// # Errors
    /// Rejects identity mismatches, malformed metadata/descriptors, unsupported
    /// dialects/encodings, invalid extents, allocation failures, and metadata
    /// exceeding `memory_limit`. No tensor payload is retained by this operation.
    pub fn open(
        path: &Path,
        dialect: &str,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
    ) -> Result<Self> {
        let mut file = open_read(path)?;
        let mapped = verify_with_optional_mapping(&mut file, expected_bytes, expected_sha256)?;
        let inspection = if let Some(ref mapped_file) = mapped {
            inspect::inspect_retained_slice(
                mapped_file.as_bytes(),
                path,
                dialect,
                Some(memory_limit),
            )?
        } else {
            inspect::inspect_retained(&mut file, path, dialect, Some(memory_limit))?
        };
        Ok(Self {
            file: Some(file),
            mapped,
            inspection,
        })
    }

    /// Parses a pre-verified read-only mapping directly without reopening or re-hashing.
    ///
    /// The caller is responsible for cryptographic attestation of `mapping`'s contents
    /// before calling this constructor (for example via an inherited read-only OS section
    /// attested by a trusted parent broker).
    ///
    /// # Errors
    /// Rejects invalid expected identity parameters, byte-length mismatches, malformed
    /// GGUF metadata/descriptors, unsupported dialects/encodings, invalid extents,
    /// allocation failures, and metadata exceeding `memory_limit`.
    pub fn from_verified_mapping(
        mapping: MappedReadOnlyFile,
        dialect: &str,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
    ) -> Result<Self> {
        validate_expected_identity(expected_bytes, expected_sha256)?;
        if u64::try_from(mapping.len())? != expected_bytes {
            return Err(invalid_data("GGUF: artifact size mismatch."));
        }
        let inspection = inspect::inspect_retained_slice(
            mapping.as_bytes(),
            Path::new("attested.gguf"),
            dialect,
            Some(memory_limit),
        )?;
        Ok(Self {
            file: None,
            mapped: Some(mapping),
            inspection,
        })
    }

    /// Returns `true` when tensor payloads are backed by a read-only file mapping.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        self.mapped.is_some()
    }

    /// Returns exact retained scalar, tokenizer, array and template metadata.
    #[must_use]
    pub const fn metadata(&self) -> &Metadata {
        &self.inspection.metadata
    }

    /// Returns validated tensor descriptors in file descriptor order.
    #[must_use]
    pub fn tensors(&self) -> &[TensorDescriptor] {
        &self.inspection.tensors
    }

    /// Returns the conservative retained-header charge against the model budget.
    #[must_use]
    pub const fn retained_bytes(&self) -> usize {
        self.inspection.retained_bytes
    }

    /// Reads one tensor from the verified handle within a caller's byte budget.
    ///
    /// `max_bytes` is the remaining payload budget, rather than a fresh budget
    /// for every tensor. Callers retaining multiple tensors must subtract each
    /// successful payload length before making another call.
    ///
    /// # Errors
    /// Rejects missing tensors, payloads exceeding `max_bytes`, allocation
    /// failures, checked-offset overflow, and truncated or unreadable payloads.
    pub fn read_tensor(&mut self, index: usize, max_bytes: usize) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.read_tensor_into(index, &mut bytes, max_bytes)?;
        Ok(bytes)
    }

    /// Reads one tensor into caller-owned reusable storage within a byte budget.
    ///
    /// Existing bytes in `dst` are cleared before validation and on any error so
    /// stale bytes are never retained. Capacity is reused across calls when large
    /// enough. `max_bytes` is the remaining payload budget, rather than a fresh
    /// budget for every tensor.
    ///
    /// # Errors
    /// Rejects missing tensors, payloads exceeding `max_bytes`, allocation
    /// failures, checked-offset overflow, and truncated or unreadable payloads.
    pub fn read_tensor_into(
        &mut self,
        index: usize,
        dst: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<()> {
        dst.clear();
        let tensor = self
            .inspection
            .tensors
            .get(index)
            .ok_or_else(|| invalid_data("GGUF: tensor index is out of bounds."))?;
        let length = usize::try_from(tensor.bytes)?;
        if length > max_bytes {
            return Err(invalid_data(
                "GGUF: tensor payload exceeds remaining memory budget.",
            ));
        }
        let offset = self
            .inspection
            .data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid_data("GGUF: tensor payload offset overflow."))?;
        if let Some(file) = &mut self.file {
            file.seek(SeekFrom::Start(offset))?;
            if length > dst.capacity() {
                dst.try_reserve_exact(length)?;
            }
            dst.resize(length, 0);
            if let Err(error) = file.read_exact(&mut dst[..length]) {
                dst.clear();
                return Err(error.into());
            }
        } else if let Some(mapped) = &self.mapped {
            let start = usize::try_from(offset)?;
            let end = start
                .checked_add(length)
                .ok_or_else(|| invalid_data("GGUF: tensor payload offset overflow."))?;
            let src = mapped
                .as_bytes()
                .get(start..end)
                .ok_or_else(|| invalid_data("GGUF: tensor payload exceeds mapped bounds."))?;
            if length > dst.capacity() {
                dst.try_reserve_exact(length)?;
            }
            dst.extend_from_slice(src);
        } else {
            return Err(invalid_data(
                "GGUF: verified model has neither file handle nor mapping.",
            ));
        }
        Ok(())
    }

    /// Reads a validated byte sub-range of one tensor into `dst` without
    /// materializing the complete tensor payload.
    ///
    /// # Errors
    /// Rejects missing tensors, out-of-bounds sub-ranges, checked-offset
    /// overflow, and truncated or unreadable payloads.
    pub fn read_tensor_range_into(
        &mut self,
        index: usize,
        relative_offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        let tensor = self
            .inspection
            .tensors
            .get(index)
            .ok_or_else(|| invalid_data("GGUF: tensor index is out of bounds."))?;
        let length_u64 = u64::try_from(dst.len())?;
        let relative_end = relative_offset
            .checked_add(length_u64)
            .ok_or_else(|| invalid_data("GGUF: tensor sub-range offset overflow."))?;
        if relative_end > tensor.bytes {
            return Err(invalid_data(
                "GGUF: tensor sub-range exceeds tensor payload.",
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let offset = self
            .inspection
            .data_offset
            .checked_add(tensor.offset)
            .and_then(|base| base.checked_add(relative_offset))
            .ok_or_else(|| invalid_data("GGUF: tensor payload offset overflow."))?;
        if let Some(mapped) = &self.mapped {
            let start = usize::try_from(offset)?;
            let end = start
                .checked_add(dst.len())
                .ok_or_else(|| invalid_data("GGUF: tensor payload offset overflow."))?;
            let src = mapped
                .as_bytes()
                .get(start..end)
                .ok_or_else(|| invalid_data("GGUF: tensor payload exceeds mapped bounds."))?;
            dst.copy_from_slice(src);
        } else if let Some(file) = &mut self.file {
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(dst)?;
        } else {
            return Err(invalid_data(
                "GGUF: verified model has neither file handle nor mapping.",
            ));
        }
        Ok(())
    }

    /// Returns a zero-copy mapped slice for `index` when backed by a read-only mapping.
    ///
    /// Returns `Ok(None)` when the model was opened without a file mapping.
    ///
    /// # Errors
    /// Rejects missing tensors, payloads exceeding `max_bytes`, overflow, or
    /// ranges outside the verified mapped file.
    pub fn mapped_tensor(&self, index: usize, max_bytes: usize) -> Result<Option<MappedSlice>> {
        let Some(mapped) = &self.mapped else {
            return Ok(None);
        };
        let tensor = self
            .inspection
            .tensors
            .get(index)
            .ok_or_else(|| invalid_data("GGUF: tensor index is out of bounds."))?;
        let length = usize::try_from(tensor.bytes)?;
        if length > max_bytes {
            return Err(invalid_data(
                "GGUF: tensor payload exceeds remaining memory budget.",
            ));
        }
        let offset = self
            .inspection
            .data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid_data("GGUF: tensor payload offset overflow."))?;
        let offset = usize::try_from(offset)?;
        Ok(Some(mapped.slice(offset, length)?))
    }

    /// Consumes the verified reader and transfers its retained metadata.
    #[must_use]
    pub fn into_metadata(self) -> Metadata {
        self.inspection.metadata
    }
}

/// Verifies an artifact and inspects metadata, optionally streaming PQ2 payloads.
///
/// # Errors
/// Rejects identity mismatches, unsupported dialects, malformed or over-limit
/// metadata/descriptors, invalid extents, and I/O failures.
#[cfg(feature = "report")]
pub fn inspect(
    path: &Path,
    dialect: &str,
    census: bool,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<Value> {
    if census && dialect != PRISM_DIALECT {
        return Err(invalid_data(
            "GGUF: PQ2 census requires the explicitly pinned Prism dialect.",
        ));
    }
    let mut file = open_read(path)?;
    verify_file(&mut file, expected_bytes, expected_sha256)?;
    let mut inspection = inspect::inspect(&mut file, path, dialect)?;
    if census {
        inspection.report["Pq2Census"] = census::count_pq2_symbols(&mut file, &inspection)?;
        inspection.report["TensorPayloadRead"] = true.into();
    }
    inspection.report["ArtifactSha256"] = expected_sha256.to_ascii_lowercase().into();
    inspection.report["ArtifactVerification"] = "verified-size-and-sha256".into();
    Ok(inspection.report)
}

/// Verifies and exports an experimental PTQ1 GGUF to a new output name.
///
/// Writes a unique sibling partial, validates its identity and metadata, then
/// publishes using a hard link that cannot replace an existing destination.
/// Failed partials remain available for diagnosis. Publication requires a
/// filesystem supporting hard links, such as NTFS.
///
/// # Errors
/// Rejects artifact mismatches, invalid tensors/scales/symbols, deadlines outside
/// one second through one hour, existing output paths, and filesystem failures.
#[cfg(feature = "report")]
pub fn export_ptq1(
    source: &Path,
    output: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
    timeout: Duration,
) -> Result<Value> {
    if timeout < Duration::from_secs(1) || timeout > Duration::from_hours(1) {
        return Err(invalid_data(
            "GGUF: export deadline must be between one second and one hour.",
        ));
    }
    if fs::exists(output)? {
        return Err(invalid_data("GGUF: output must name a new file."));
    }
    let mut file = open_read(source)?;
    verify_file(&mut file, expected_bytes, expected_sha256)?;
    let inspection = inspect::inspect(&mut file, source, PRISM_DIALECT)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let mut partial_name = output.as_os_str().to_os_string();
    partial_name.push(format!(".partial-{}-{nonce}", std::process::id()));
    let partial = std::path::PathBuf::from(partial_name);
    let result = (|| {
        let mut report = export::write_ptq1_export(&mut file, &partial, &inspection, timeout)?;
        let mut exported = open_read(&partial)?;
        let output_bytes = report["OutputBytes"]
            .as_u64()
            .ok_or_else(|| invalid_data("missing output size"))?;
        let output_hash = report["OutputSha256"]
            .as_str()
            .ok_or_else(|| invalid_data("missing output hash"))?;
        verify_file(&mut exported, output_bytes, output_hash)?;
        let checked = inspect::inspect(&mut exported, &partial, PRISM_DIALECT)?;
        if checked.report["TokenizerMetadataSha256"] != inspection.report["TokenizerMetadataSha256"]
            || checked.report["TensorCount"] != inspection.report["TensorCount"]
        {
            return Err(invalid_data("GGUF: export metadata identity differs."));
        }
        let output_artifact = serde_json::json!({
            "role": "ptq1-export",
            "name": path_basename(output, "export.gguf"),
            "bytes": output_bytes,
            "sha256": output_hash,
        });
        report["SourceSha256"] = expected_sha256.to_ascii_lowercase().into();
        report["TokenizerMetadataSha256"] = checked.report["TokenizerMetadataSha256"].clone();
        report["OutputArtifact"] = output_artifact;
        fs::hard_link(&partial, output)?;
        drop(exported);
        if let Err(error) = fs::remove_file(&partial) {
            // Publication already succeeded. Report a retained alias instead of
            // claiming that the validated final output failed to publish.
            report["RetainedPartialName"] = path_basename(&partial, "export.partial").into();
            report["PartialCleanupError"] = error.to_string().into();
        }
        Ok(report)
    })();
    result.map_err(|error: Error| {
        invalid_data(format!(
            "{error} Partial artifact (retained if created): {}",
            path_basename(&partial, "export.partial")
        ))
    })
}
