//! Verified, bounded GGUF storage for the native Rust runtime.

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use bonsai_gguf::{
    MappedSlice, Metadata, NARIQ_DIALECT, PRISM_DIALECT, VerifiedModel, WeakMappedSlice,
};
use bonsai_prism::{Layout, Pool};

use crate::{
    Error, Result,
    graph::weight_patch::{
        CompactedFfnPlan, SelectiveFfnTensorPlan, plan_selective_ffn_tensors,
        selective_loading_identity,
    },
    invalid,
};

/// Immutable shareable byte storage for loaded model tensors.
///
/// Supports either heap-allocated `Arc<[u8]>` buffers or zero-copy slices backed
/// by a verified read-only file mapping.
#[derive(Clone, Debug)]
pub enum TensorBytes {
    /// Heap-allocated immutable bytes.
    Shared(Arc<[u8]>),
    /// Zero-copy slice into a verified read-only memory mapping.
    Mapped(MappedSlice),
}

/// Weak non-owning reference to [`TensorBytes`].
#[derive(Clone, Debug)]
pub enum WeakTensorBytes {
    /// Weak reference to heap-allocated tensor bytes.
    Shared(Weak<[u8]>),
    /// Weak reference to a mapped tensor slice.
    Mapped(WeakMappedSlice),
}

impl TensorBytes {
    /// Returns `true` when `this` and `other` point to the same underlying bytes.
    #[must_use]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        match (this, other) {
            (Self::Shared(left), Self::Shared(right)) => Arc::ptr_eq(left, right),
            (Self::Mapped(left), Self::Mapped(right)) => MappedSlice::ptr_eq(left, right),
            _ => false,
        }
    }

    /// Returns the strong reference count of `this`'s backing storage owner.
    #[must_use]
    pub fn strong_count(this: &Self) -> usize {
        match this {
            Self::Shared(arc) => Arc::strong_count(arc),
            Self::Mapped(mapped) => MappedSlice::strong_count(mapped),
        }
    }

    /// Creates a weak non-owning handle to `this`.
    #[must_use]
    pub fn downgrade(this: &Self) -> WeakTensorBytes {
        match this {
            Self::Shared(arc) => WeakTensorBytes::Shared(Arc::downgrade(arc)),
            Self::Mapped(mapped) => WeakTensorBytes::Mapped(mapped.downgrade()),
        }
    }

    /// Ensures mutable access by detaching any shared or mapped storage into a
    /// uniquely owned mutable byte slice.
    pub fn make_mut(this: &mut Self) -> &mut [u8] {
        // Polonius lends shared storage on return and releases the mapping
        // borrow before replacing it on the only other path.
        loop {
            match this {
                Self::Shared(arc) => return Arc::make_mut(arc),
                Self::Mapped(mapped) => *this = Self::Shared(Arc::from(mapped.as_slice())),
            }
        }
    }

    /// Returns `true` when these bytes are backed by a read-only file mapping.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped(_))
    }

    /// Releases file-mapped host backing bytes, replacing them with an empty slice.
    ///
    /// On Windows this advises the OS to retire complete interior pages from the
    /// process working set via `VirtualUnlock` while preserving partial boundary
    /// pages and the live file view.
    ///
    /// Returns the number of mapped bytes released (`0` for `Shared` buffers).
    pub fn release_mapped(&mut self) -> usize {
        match self {
            Self::Mapped(slice) => {
                let bytes = slice.len();
                slice.retire_working_set();
                *self = Self::default();
                bytes
            }
            Self::Shared(_) => 0,
        }
    }
}

impl WeakTensorBytes {
    /// Attempts to upgrade this weak handle back into [`TensorBytes`].
    #[must_use]
    pub fn upgrade(&self) -> Option<TensorBytes> {
        match self {
            Self::Shared(weak) => weak.upgrade().map(TensorBytes::Shared),
            Self::Mapped(weak) => weak.upgrade().map(TensorBytes::Mapped),
        }
    }
}

impl Default for TensorBytes {
    fn default() -> Self {
        Self::Shared(Arc::from([]))
    }
}

impl Deref for TensorBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Shared(arc) => arc,
            Self::Mapped(mapped) => mapped.as_slice(),
        }
    }
}

impl AsRef<[u8]> for TensorBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl Borrow<[u8]> for TensorBytes {
    fn borrow(&self) -> &[u8] {
        self
    }
}

impl PartialEq for TensorBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl Eq for TensorBytes {}

impl From<Arc<[u8]>> for TensorBytes {
    fn from(value: Arc<[u8]>) -> Self {
        Self::Shared(value)
    }
}

impl From<Vec<u8>> for TensorBytes {
    fn from(value: Vec<u8>) -> Self {
        Self::Shared(Arc::from(value))
    }
}

impl From<&[u8]> for TensorBytes {
    fn from(value: &[u8]) -> Self {
        Self::Shared(Arc::from(value))
    }
}

impl From<Box<[u8]>> for TensorBytes {
    fn from(value: Box<[u8]>) -> Self {
        Self::Shared(Arc::from(value))
    }
}

impl<const N: usize> From<[u8; N]> for TensorBytes {
    fn from(value: [u8; N]) -> Self {
        Self::Shared(Arc::from(value))
    }
}

impl From<MappedSlice> for TensorBytes {
    fn from(value: MappedSlice) -> Self {
        Self::Mapped(value)
    }
}

/// An immutable serialized tensor in GGUF/ggml dimension order.
#[derive(Clone, Debug)]
pub struct Tensor {
    /// Unique tensor name from the source descriptor.
    pub name: String,
    /// Extents with the contiguous row dimension first.
    pub dimensions: Vec<usize>,
    /// Validated GGUF encoding ID.
    pub kind: u32,
    /// Exact serialized bytes, shareable without mutable aliases.
    pub data: TensorBytes,
}

/// A verified GGUF model with exact metadata and immutable tensor storage.
#[derive(Debug)]
pub struct Model {
    /// Complete retained scalar, tokenizer, array and template metadata.
    pub metadata: Metadata,
    /// Tensors indexed by their unique GGUF names.
    pub tensors: BTreeMap<String, Tensor>,
    /// Lowercase SHA-256 of the verified file or canonical generated GGUF.
    pub identity: String,
}

/// A verified GGUF model loaded via selective W8.2 FFN group compaction.
#[derive(Debug)]
pub struct CompactedFfnModel {
    model: Model,
    plan: CompactedFfnPlan,
    omitted_payload_bytes: usize,
    retained_storage_bytes: usize,
    loading_identity: String,
}

impl CompactedFfnModel {
    /// Underlying verified [`Model`] containing selectively compacted FFN tensors.
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Normalized W8.2 FFN group compaction plan applied during loading.
    #[must_use]
    pub const fn plan(&self) -> &CompactedFfnPlan {
        &self.plan
    }

    /// Exact packed FFN payload bytes omitted by selective loading.
    #[must_use]
    pub const fn omitted_payload_bytes(&self) -> usize {
        self.omitted_payload_bytes
    }

    /// Conservative header charge plus retained serialized payload bytes.
    #[must_use]
    pub const fn retained_storage_bytes(&self) -> usize {
        self.retained_storage_bytes
    }

    /// Content-addressed selective loading identity binding `w8-selective-compacted-ffn-v1`.
    #[must_use]
    pub fn loading_identity(&self) -> &str {
        &self.loading_identity
    }

    /// Consumes this wrapper and returns the selectively compacted [`Model`].
    #[must_use]
    pub fn into_model(self) -> Model {
        self.model
    }

    pub(crate) fn into_parts(self) -> (Model, CompactedFfnPlan, usize, String) {
        (
            self.model,
            self.plan,
            self.omitted_payload_bytes,
            self.loading_identity,
        )
    }
}

/// Verified, bounded GGUF metadata for tokenization without executable weights.
///
/// The embedding descriptor supplies the vocabulary size, but no tensor payload
/// is materialized or checked for executable values. This is not graph or
/// inference validation; unsupported graph architectures and executable tensor
/// encodings can still provide a usable tokenizer.
#[derive(Debug)]
pub struct ModelMetadata {
    /// Complete retained scalar, tokenizer, array and template metadata.
    pub metadata: Metadata,
    /// Vocabulary extent from the rank-two `token_embd.weight` descriptor.
    pub vocab_size: usize,
    /// Lowercase SHA-256 identity verified before parsing the model header.
    pub identity: String,
}

impl ModelMetadata {
    /// Verifies the complete artifact and retains only its bounded GGUF header.
    ///
    /// Hashing streams through the complete file, then the same verified handle
    /// parses metadata and validates tensor descriptors. `memory_limit` bounds
    /// conservative retained-header storage, excluding bounded parser scratch
    /// and subsequent tokenizer allocations. Artifact hashing reads the whole
    /// file, and the bounded header buffer may read ahead into tensor data;
    /// neither materializes tensors, constructs a graph, nor validates inference.
    ///
    /// # Errors
    /// Rejects identity mismatches, malformed or over-budget GGUF headers,
    /// unsupported dialect encodings, a missing/rank-mismatched token embedding,
    /// a vocabulary extent outside `usize`, allocation failures and I/O errors.
    pub fn load(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
    ) -> Result<Self> {
        Self::load_with_dialect(
            path,
            PRISM_DIALECT,
            expected_bytes,
            expected_sha256,
            memory_limit,
        )
    }

    /// Reads verified GGUF header metadata under an explicit tensor dialect without decoding weights.
    ///
    /// # Errors
    /// Rejects files that fail integrity verification, dialect checks, or memory limits.
    pub fn load_with_dialect(
        path: &Path,
        dialect: &str,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
    ) -> Result<Self> {
        let reader =
            VerifiedModel::open(path, dialect, expected_bytes, expected_sha256, memory_limit)?;
        let vocab_size = reader
            .tensors()
            .iter()
            .find(|tensor| tensor.name == "token_embd.weight")
            .filter(|tensor| tensor.dimensions.len() == 2)
            .and_then(|tensor| tensor.dimensions.get(1))
            .copied()
            .or_else(|| {
                (dialect == NARIQ_DIALECT)
                    .then(|| {
                        reader
                            .tensors()
                            .iter()
                            .find(|tensor| tensor.name == "token_embd.vocab_gather")
                            .filter(|tensor| tensor.dimensions.len() == 1)
                            .and_then(|tensor| tensor.dimensions.first())
                            .copied()
                    })
                    .flatten()
            })
            .ok_or_else(|| invalid("missing token embedding vocabulary dimension"))?;
        Ok(Self {
            metadata: reader.into_metadata(),
            vocab_size: usize::try_from(vocab_size)?,
            identity: expected_sha256.to_ascii_lowercase(),
        })
    }
}

impl Model {
    /// Loads the explicitly pinned Prism GGUF dialect within a retained budget.
    ///
    /// `memory_limit` covers a conservative header charge and all serialized
    /// payloads retained by the returned model. The parser uses fixed bounded
    /// scratch, and converting vectors to shared storage can transiently copy
    /// one tensor. This is a storage budget, not a process resident-set limit.
    /// Payloads support every currently implemented production row decoder.
    /// Finite native PQ2/PTQ1 scales include both signed zeroes.
    /// Native PQ2 supports all four two-bit codes, decoding to -1, 0, 1, 2;
    /// native PTQ1 supports every fractional trit byte, including aliases.
    ///
    /// # Errors
    /// Rejects identity mismatches, malformed GGUF, unsupported encodings,
    /// nonfinite values, insufficient
    /// memory budgets, allocation failures, and I/O failures.
    pub fn load(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
    ) -> Result<Self> {
        Self::load_with_progress(
            path,
            expected_bytes,
            expected_sha256,
            memory_limit,
            &mut |_| Ok(true),
        )
    }

    /// Loads a verified model with cancellable, byte-weighted progress.
    ///
    /// The callback runs before each tensor read and once at `1.0` after all
    /// payload validation, matching the pinned file loader's ordering. Returning
    /// false or an error drops all partial storage without publishing a model.
    /// Hash verification and header parsing precede the first callback.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::load`], plus callback failure or
    /// cancellation, including cancellation at the final callback.
    pub fn load_with_progress(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<Self> {
        Self::load_with_dialect_and_progress(
            path,
            PRISM_DIALECT,
            expected_bytes,
            expected_sha256,
            memory_limit,
            progress,
        )
    }

    /// Loads an executable model under an explicit tensor dialect without progress callbacks.
    ///
    /// # Errors
    /// Rejects unreadable or tampered models, dialect violations, unsupported tensors, or memory overflow.
    pub fn load_with_dialect(
        path: &Path,
        dialect: &str,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
    ) -> Result<Self> {
        let mut ignore = |_| Ok(true);
        Self::load_with_dialect_and_progress(
            path,
            dialect,
            expected_bytes,
            expected_sha256,
            memory_limit,
            &mut ignore,
        )
    }

    /// Loads an executable model under an explicit tensor dialect with progress/cancellation callbacks.
    ///
    /// # Errors
    /// Rejects unreadable or tampered models, dialect violations, unsupported tensors, cancellation, or memory overflow.
    pub fn load_with_dialect_and_progress(
        path: &Path,
        dialect: &str,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<Self> {
        let reader =
            VerifiedModel::open(path, dialect, expected_bytes, expected_sha256, memory_limit)?;
        Self::load_verified(reader, expected_sha256, memory_limit, progress)
    }

    /// Authenticates a complete GGUF file and selectively materializes only
    /// retained 1,024-element FFN groups for layers in `plan`.
    ///
    /// `memory_limit` bounds the retained header charge plus the compacted tensor
    /// payloads rather than the full uncompacted FFN tensors.
    ///
    /// # Errors
    /// Rejects identity mismatches, malformed GGUF descriptors, missing or
    /// incompatible compacted FFN tensors, unsupported encodings, nonfinite
    /// retained payloads, insufficient compacted memory budgets, and I/O failures.
    pub fn load_verified_compacted_ffn(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
        plan: CompactedFfnPlan,
    ) -> Result<CompactedFfnModel> {
        Self::load_verified_compacted_ffn_with_progress(
            path,
            expected_bytes,
            expected_sha256,
            memory_limit,
            plan,
            &mut |_| Ok(true),
        )
    }

    /// Authenticates and selectively loads a compacted FFN model with
    /// cancellable byte-weighted progress callbacks.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::load_verified_compacted_ffn`], plus
    /// callback failures or cancellation.
    pub fn load_verified_compacted_ffn_with_progress(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
        plan: CompactedFfnPlan,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<CompactedFfnModel> {
        Self::load_verified_compacted_ffn_with_dialect_and_progress(
            path,
            PRISM_DIALECT,
            expected_bytes,
            expected_sha256,
            memory_limit,
            plan,
            progress,
        )
    }

    /// Authenticates and selectively loads a compacted FFN model under an
    /// explicit tensor dialect with progress/cancellation callbacks.
    ///
    /// # Errors
    /// Rejects unreadable or tampered models, dialect violations, invalid
    /// compaction targets, nonfinite retained payloads, cancellation, or
    /// compacted budget overflow.
    pub fn load_verified_compacted_ffn_with_dialect_and_progress(
        path: &Path,
        dialect: &str,
        expected_bytes: u64,
        expected_sha256: &str,
        memory_limit: usize,
        plan: CompactedFfnPlan,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<CompactedFfnModel> {
        let reader =
            VerifiedModel::open(path, dialect, expected_bytes, expected_sha256, memory_limit)?;
        Self::load_verified_compacted_from_reader(
            reader,
            expected_sha256,
            memory_limit,
            plan,
            progress,
        )
    }

    pub(crate) fn load_verified_compacted_from_reader(
        mut reader: VerifiedModel,
        expected_sha256: &str,
        memory_limit: usize,
        plan: CompactedFfnPlan,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<CompactedFfnModel> {
        let header_charge = reader.retained_bytes();
        let remaining = memory_limit
            .checked_sub(header_charge)
            .ok_or_else(|| invalid("model header exceeds memory budget"))?;
        let mut selective = plan_selective_ffn_tensors(reader.tensors(), &plan)?;
        let mut required = 0_usize;
        let mut omitted_payload_bytes = 0_usize;
        for (index, tensor) in reader.tensors().iter().enumerate() {
            if !owned::supported_kind(tensor.type_id) {
                return Err(invalid(format!(
                    "unsupported executable tensor encoding {} for {}",
                    tensor.type_id, tensor.name
                )));
            }
            if let Some(sel) = selective.get(&index) {
                required = required
                    .checked_add(sel.compacted_bytes)
                    .ok_or_else(|| invalid("model payload byte count overflow"))?;
                let saved = sel
                    .original_bytes
                    .checked_sub(sel.compacted_bytes)
                    .ok_or_else(|| invalid("compacted FFN saved byte underflow"))?;
                omitted_payload_bytes = omitted_payload_bytes
                    .checked_add(saved)
                    .ok_or_else(|| invalid("compacted FFN omitted byte overflow"))?;
            } else {
                required = required
                    .checked_add(usize::try_from(tensor.bytes)?)
                    .ok_or_else(|| invalid("model payload byte count overflow"))?;
            }
        }
        if required > remaining {
            return Err(invalid(
                "model tensor payloads exceed remaining memory budget",
            ));
        }

        let tensors = if reader.is_mapped() {
            Self::load_selective_mapped_tensors(
                &mut reader,
                &mut selective,
                remaining,
                required,
                progress,
            )?
        } else {
            Self::load_selective_buffered_tensors(
                &mut reader,
                &mut selective,
                remaining,
                required,
                progress,
            )?
        };
        let identity = expected_sha256.to_ascii_lowercase();
        let loading_identity = selective_loading_identity(&identity, &plan)?;
        let retained_storage_bytes = header_charge
            .checked_add(required)
            .ok_or_else(|| invalid("retained storage byte count overflow"))?;
        let model = Self {
            metadata: reader.into_metadata(),
            tensors,
            identity,
        };
        Ok(CompactedFfnModel {
            model,
            plan,
            omitted_payload_bytes,
            retained_storage_bytes,
            loading_identity,
        })
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "The pinned loader reports byte-weighted progress as binary32."
    )]
    fn load_selective_buffered_tensors(
        reader: &mut VerifiedModel,
        selective: &mut BTreeMap<usize, SelectiveFfnTensorPlan>,
        mut remaining: usize,
        required: usize,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<BTreeMap<String, Tensor>> {
        let mut tensors = BTreeMap::new();
        let mut completed = 0_usize;
        let mut staging = Vec::new();
        for index in 0..reader.tensors().len() {
            let fraction = if required == 0 {
                0.0
            } else {
                completed as f32 / required as f32
            };
            if !progress(fraction)? {
                return Err(invalid("model loading cancelled"));
            }
            let descriptor = &reader.tensors()[index];
            let name = descriptor.name.clone();
            let kind = descriptor.type_id;
            if let Some(sel) = selective.remove(&index) {
                let compacted = materialize_selective_ffn_tensor(reader, index, &sel)?;
                validate_payload(kind, &compacted)?;
                let len = compacted.len();
                remaining = remaining
                    .checked_sub(len)
                    .ok_or_else(|| invalid("compacted payload exceeds remaining memory budget"))?;
                completed += len;
                tensors.insert(
                    name.clone(),
                    Tensor {
                        name,
                        dimensions: sel.compacted_dimensions,
                        kind,
                        data: TensorBytes::from(compacted),
                    },
                );
            } else {
                let dimensions = descriptor
                    .dimensions
                    .iter()
                    .map(|value| usize::try_from(*value))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                reader.read_tensor_into(index, &mut staging, remaining)?;
                let len = staging.len();
                validate_payload(kind, &staging[..len])?;
                remaining -= len;
                completed += len;
                tensors.insert(
                    name.clone(),
                    Tensor {
                        name,
                        dimensions,
                        kind,
                        data: TensorBytes::from(&staging[..len]),
                    },
                );
            }
        }
        drop(staging);
        if !progress(1.0)? {
            return Err(invalid("model loading cancelled"));
        }
        Ok(tensors)
    }

    fn load_selective_mapped_tensors(
        reader: &mut VerifiedModel,
        selective: &mut BTreeMap<usize, SelectiveFfnTensorPlan>,
        mut remaining: usize,
        required: usize,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<BTreeMap<String, Tensor>> {
        enum SelectiveMappedEntry {
            Mapped {
                name: String,
                dimensions: Vec<usize>,
                kind: u32,
                slice: MappedSlice,
            },
            Compacted {
                name: String,
                dimensions: Vec<usize>,
                kind: u32,
                data: Vec<u8>,
            },
        }
        impl SelectiveMappedEntry {
            fn kind_and_bytes(&self) -> (u32, &[u8]) {
                match self {
                    Self::Mapped { kind, slice, .. } => (*kind, slice.as_slice()),
                    Self::Compacted { kind, data, .. } => (*kind, data.as_slice()),
                }
            }
        }

        let count = reader.tensors().len();
        let mut entries = Vec::new();
        entries.try_reserve_exact(count)?;
        for index in 0..count {
            let descriptor = &reader.tensors()[index];
            let name = descriptor.name.clone();
            let kind = descriptor.type_id;
            if let Some(sel) = selective.remove(&index) {
                let data = materialize_selective_ffn_tensor(reader, index, &sel)?;
                remaining = remaining
                    .checked_sub(data.len())
                    .ok_or_else(|| invalid("compacted payload exceeds remaining memory budget"))?;
                entries.push(SelectiveMappedEntry::Compacted {
                    name,
                    dimensions: sel.compacted_dimensions,
                    kind,
                    data,
                });
            } else {
                let dimensions = descriptor
                    .dimensions
                    .iter()
                    .map(|value| usize::try_from(*value))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let Some(slice) = reader.mapped_tensor(index, remaining)? else {
                    return Err(invalid("expected mapped tensor slice"));
                };
                remaining -= slice.len();
                entries.push(SelectiveMappedEntry::Mapped {
                    name,
                    dimensions,
                    kind,
                    slice,
                });
            }
        }

        if !progress(0.0)? {
            return Err(invalid("model loading cancelled"));
        }
        let kind_slices: Vec<(u32, &[u8])> = entries
            .iter()
            .map(SelectiveMappedEntry::kind_and_bytes)
            .collect();
        validate_mapped_entries(&kind_slices, required, progress)?;
        if !progress(1.0)? {
            return Err(invalid("model loading cancelled"));
        }

        let mut tensors = BTreeMap::new();
        for entry in entries {
            let (name, dimensions, kind, data) = match entry {
                SelectiveMappedEntry::Mapped {
                    name,
                    dimensions,
                    kind,
                    slice,
                } => (name, dimensions, kind, TensorBytes::Mapped(slice)),
                SelectiveMappedEntry::Compacted {
                    name,
                    dimensions,
                    kind,
                    data,
                } => (name, dimensions, kind, TensorBytes::from(data)),
            };
            tensors.insert(
                name.clone(),
                Tensor {
                    name,
                    dimensions,
                    kind,
                    data,
                },
            );
        }
        Ok(tensors)
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "The pinned loader reports byte-weighted progress as binary32."
    )]
    fn load_verified(
        mut reader: VerifiedModel,
        expected_sha256: &str,
        memory_limit: usize,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<Self> {
        let mut remaining = memory_limit
            .checked_sub(reader.retained_bytes())
            .ok_or_else(|| invalid("model header exceeds memory budget"))?;
        let mut required = 0_usize;
        for tensor in reader.tensors() {
            if !owned::supported_kind(tensor.type_id) {
                return Err(invalid(format!(
                    "unsupported executable tensor encoding {} for {}",
                    tensor.type_id, tensor.name
                )));
            }
            required = required
                .checked_add(usize::try_from(tensor.bytes)?)
                .ok_or_else(|| invalid("model payload byte count overflow"))?;
        }
        if required > remaining {
            return Err(invalid(
                "model tensor payloads exceed remaining memory budget",
            ));
        }
        if reader.is_mapped() {
            return Self::load_verified_mapped(
                reader,
                expected_sha256,
                remaining,
                required,
                progress,
            );
        }
        let mut tensors = BTreeMap::new();
        let mut completed = 0_usize;
        let mut staging = Vec::new();
        for index in 0..reader.tensors().len() {
            if !progress(completed as f32 / required as f32)? {
                return Err(invalid("model loading cancelled"));
            }
            let descriptor = &reader.tensors()[index];
            let name = descriptor.name.clone();
            let dimensions = descriptor
                .dimensions
                .iter()
                .map(|value| usize::try_from(*value))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let kind = descriptor.type_id;
            reader.read_tensor_into(index, &mut staging, remaining)?;
            let len = staging.len();
            validate_payload(kind, &staging[..len])?;
            remaining -= len;
            completed += len;
            let data = TensorBytes::from(&staging[..len]);
            tensors.insert(
                name.clone(),
                Tensor {
                    name,
                    dimensions,
                    kind,
                    data,
                },
            );
        }
        drop(staging);
        if !progress(1.0)? {
            return Err(invalid("model loading cancelled"));
        }
        Ok(Self {
            metadata: reader.into_metadata(),
            tensors,
            identity: expected_sha256.to_ascii_lowercase(),
        })
    }

    fn load_verified_mapped(
        reader: VerifiedModel,
        expected_sha256: &str,
        mut remaining: usize,
        required: usize,
        progress: &mut impl FnMut(f32) -> Result<bool>,
    ) -> Result<Self> {
        let count = reader.tensors().len();
        let mut entries = Vec::new();
        entries.try_reserve_exact(count)?;
        for index in 0..count {
            let descriptor = &reader.tensors()[index];
            let name = descriptor.name.clone();
            let dimensions = descriptor
                .dimensions
                .iter()
                .map(|value| usize::try_from(*value))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let kind = descriptor.type_id;
            let Some(slice) = reader.mapped_tensor(index, remaining)? else {
                return Err(invalid("expected mapped tensor slice"));
            };
            remaining -= slice.len();
            entries.push((name, dimensions, kind, slice));
        }

        if !progress(0.0)? {
            return Err(invalid("model loading cancelled"));
        }

        let kind_slices: Vec<(u32, &[u8])> = entries
            .iter()
            .map(|(_, _, kind, slice)| (*kind, slice.as_slice()))
            .collect();
        validate_mapped_entries(&kind_slices, required, progress)?;

        if !progress(1.0)? {
            return Err(invalid("model loading cancelled"));
        }

        let mut tensors = BTreeMap::new();
        for (name, dimensions, kind, slice) in entries {
            tensors.insert(
                name.clone(),
                Tensor {
                    name,
                    dimensions,
                    kind,
                    data: TensorBytes::Mapped(slice),
                },
            );
        }
        Ok(Self {
            metadata: reader.into_metadata(),
            tensors,
            identity: expected_sha256.to_ascii_lowercase(),
        })
    }

    /// Shares identical immutable F32 rank-one `LoRA` B tensors within a model.
    ///
    /// Only names ending in `.lora_b` or `.lora_b.weight` enter the existing
    /// bounded Prism pool. Layouts include all extents and strides; a successful
    /// byte-exact hit receives an `Arc` to the retained owner's storage. The
    /// pool and its bounded copied comparison keys are dropped before return.
    /// Returns the number of tensors whose payload allocation was shared.
    pub fn share_lora_b(&mut self) -> usize {
        let mut pool = Pool::new();
        let mut owners: Vec<TensorBytes> = Vec::new();
        for tensor in self.tensors.values_mut() {
            if tensor.kind != 0
                || !(tensor.name.ends_with(".lora_b") || tensor.name.ends_with(".lora_b.weight"))
            {
                continue;
            }
            let Some(layout) = lora_layout(tensor) else {
                continue;
            };
            if let Some(owner) = pool.find(&layout, &tensor.data) {
                if let Some(storage) = owners.get(owner - 1) {
                    tensor.data = TensorBytes::clone(storage);
                }
            } else if pool.remember(&layout, &tensor.data, owners.len() + 1) {
                owners.push(TensorBytes::clone(&tensor.data));
            }
        }
        pool.shared_tensors()
    }
}

fn materialize_selective_ffn_tensor(
    reader: &mut VerifiedModel,
    index: usize,
    plan: &SelectiveFfnTensorPlan,
) -> Result<Vec<u8>> {
    let mut compacted = Vec::new();
    compacted.try_reserve_exact(plan.compacted_bytes)?;
    compacted.resize(plan.compacted_bytes, 0);
    let mut dst_offset = 0_usize;
    for row in 0..plan.row_count {
        let row_base = row * plan.row_stride_bytes;
        for &(start_group, group_count) in &plan.retained_runs {
            let rel_offset = u64::try_from(row_base + start_group * plan.unit_bytes)?;
            let len = group_count * plan.unit_bytes;
            reader.read_tensor_range_into(
                index,
                rel_offset,
                &mut compacted[dst_offset..dst_offset + len],
            )?;
            dst_offset += len;
        }
    }
    Ok(compacted)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "The pinned loader reports byte-weighted progress as binary32."
)]
fn validate_mapped_entries(
    entries: &[(u32, &[u8])],
    required: usize,
    progress: &mut impl FnMut(f32) -> Result<bool>,
) -> Result<()> {
    const VALIDATION_BATCH_BYTES: usize = 64 * 1024 * 1024;
    const PARALLEL_THRESHOLD_BYTES: usize = 512 * 1024;
    const LARGE_TENSOR_SPLIT_BYTES: usize = 16 * 1024 * 1024;
    const LARGE_TENSOR_CHUNK_BYTES: usize = 4 * 1024 * 1024;

    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .max(1);

    let mut chunks = Vec::new();
    for &(kind, bytes) in entries {
        if workers > 1
            && bytes.len() >= LARGE_TENSOR_SPLIT_BYTES
            && let Ok(block_bytes) = payload_block_bytes(kind)
            && block_bytes > 0
            && bytes.len().is_multiple_of(block_bytes)
        {
            let blocks_per_chunk = (LARGE_TENSOR_CHUNK_BYTES / block_bytes).max(1);
            let chunk_bytes = blocks_per_chunk.saturating_mul(block_bytes);
            let chunk_count = bytes.len().div_ceil(chunk_bytes);
            chunks.try_reserve(chunk_count)?;
            for part in bytes.chunks(chunk_bytes) {
                chunks.push((kind, part));
            }
        } else {
            chunks.try_reserve(1)?;
            chunks.push((kind, bytes));
        }
    }

    if workers == 1 || chunks.len() <= 1 || required < PARALLEL_THRESHOLD_BYTES {
        let mut completed = 0_usize;
        let mut next_report = VALIDATION_BATCH_BYTES;
        for &(kind, bytes) in &chunks {
            validate_payload(kind, bytes)?;
            completed = completed.saturating_add(bytes.len());
            if completed >= next_report && completed < required {
                let fraction = if required == 0 {
                    0.0
                } else {
                    completed as f32 / required as f32
                };
                if !progress(fraction)? {
                    return Err(invalid("model loading cancelled"));
                }
                next_report = completed.saturating_add(VALIDATION_BATCH_BYTES);
            }
        }
    } else {
        validate_mapped_chunks_parallel(
            &chunks,
            workers,
            required,
            VALIDATION_BATCH_BYTES,
            progress,
        )?;
    }
    Ok(())
}

fn lora_layout(tensor: &Tensor) -> Option<Layout> {
    if tensor.dimensions.is_empty() || tensor.dimensions.len() > 4 {
        return None;
    }
    let mut dimensions = [1_i64; 4];
    for (destination, source) in dimensions.iter_mut().zip(&tensor.dimensions) {
        *destination = i64::try_from(*source).ok()?;
    }
    let mut strides = [4_usize; 4];
    for index in 1..4 {
        strides[index] =
            strides[index - 1].checked_mul(usize::try_from(dimensions[index - 1]).ok()?)?;
    }
    let layout = Layout {
        context: 1,
        buffer_type: 1,
        cpu: true,
        f32: true,
        contiguous: true,
        dimensions,
        strides,
        byte_len: tensor.data.len(),
    };
    (layout.eligible()
        && strides[3].checked_mul(usize::try_from(dimensions[3]).ok()?)? == tensor.data.len())
    .then_some(layout)
}

fn payload_block_bytes(kind: u32) -> Result<usize> {
    match kind {
        0 => Ok(4),
        1 | 30 => Ok(2),
        2 => Ok(18),
        8 | 142 => Ok(34),
        143 => Ok(28),
        _ if owned::supported_kind(kind) => {
            let (_, width) = gguf_context::tensor_layout(kind)
                .ok_or_else(|| invalid("unsupported executable tensor encoding"))?;
            Ok(usize::try_from(width)?)
        }
        26 => Ok(4),
        44..=49 => Ok(2 * usize::try_from(kind - 43)?),
        _ => Err(invalid("unsupported executable tensor encoding")),
    }
}

#[cfg(test)]
fn validate_payload_parallel(kind: u32, bytes: &[u8], workers: usize) -> Result<()> {
    let block_bytes = payload_block_bytes(kind)?;
    if !bytes.len().is_multiple_of(block_bytes) {
        return validate_payload(kind, bytes);
    }
    let total_blocks = bytes.len() / block_bytes;
    let active = workers.min(total_blocks);
    if active <= 1 {
        return validate_payload(kind, bytes);
    }
    let mut results: Vec<Result<()>> = std::iter::repeat_with(|| Ok(())).take(active).collect();
    std::thread::scope(|scope| {
        for (worker, slot) in results.iter_mut().enumerate() {
            let start_block = worker * total_blocks / active;
            let end_block = (worker + 1) * total_blocks / active;
            let chunk = &bytes[start_block * block_bytes..end_block * block_bytes];
            scope.spawn(move || {
                *slot = validate_payload(kind, chunk);
            });
        }
    });
    for result in results {
        result?;
    }
    Ok(())
}

fn run_validation_worker(
    chunks: &[(u32, &[u8])],
    next: &AtomicUsize,
    completed: &AtomicUsize,
    earliest_err_idx: &AtomicUsize,
    cancelled: &AtomicBool,
    mut on_completed: impl FnMut(usize) -> Result<()>,
) -> (Option<(usize, Error)>, Option<Error>) {
    let mut earliest: Option<(usize, Error)> = None;
    let mut control_error = None;
    while !cancelled.load(Ordering::Relaxed) {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= earliest_err_idx.load(Ordering::Relaxed) {
            break;
        }
        let Some(&(kind, bytes)) = chunks.get(index) else {
            break;
        };
        if let Err(err) = validate_payload(kind, bytes) {
            earliest_err_idx.fetch_min(index, Ordering::Relaxed);
            if earliest
                .as_ref()
                .is_none_or(|(best_idx, _)| index < *best_idx)
            {
                earliest = Some((index, err));
            }
        }
        let done = completed
            .fetch_add(bytes.len(), Ordering::Relaxed)
            .saturating_add(bytes.len());
        if let Err(err) = on_completed(done) {
            control_error = Some(err);
            cancelled.store(true, Ordering::Release);
            break;
        }
    }
    (earliest, control_error)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "The pinned loader reports byte-weighted progress as binary32."
)]
fn validate_mapped_chunks_parallel(
    chunks: &[(u32, &[u8])],
    workers: usize,
    required: usize,
    report_step: usize,
    progress: &mut impl FnMut(f32) -> Result<bool>,
) -> Result<()> {
    let active = workers.min(chunks.len());
    let next = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let earliest_err_idx = AtomicUsize::new(usize::MAX);
    let cancelled = AtomicBool::new(false);
    let mut failures: Vec<Option<(usize, Error)>> = Vec::new();
    failures.try_reserve_exact(active)?;
    failures.resize_with(active, || None);

    let (caller_slot, bg_slots) = failures
        .split_first_mut()
        .ok_or_else(|| invalid("missing mapped validation worker slot"))?;
    let mut caller_error: Option<Error> = None;

    std::thread::scope(|scope| {
        for slot in bg_slots {
            let next_ref = &next;
            let completed_ref = &completed;
            let earliest_ref = &earliest_err_idx;
            let cancelled_ref = &cancelled;
            scope.spawn(move || {
                *slot = run_validation_worker(
                    chunks,
                    next_ref,
                    completed_ref,
                    earliest_ref,
                    cancelled_ref,
                    |_| Ok(()),
                )
                .0;
            });
        }

        let mut next_report = report_step;
        let (earliest, control_err) = run_validation_worker(
            chunks,
            &next,
            &completed,
            &earliest_err_idx,
            &cancelled,
            |done| {
                if done >= next_report && done < required {
                    let fraction = if required == 0 {
                        0.0
                    } else {
                        done as f32 / required as f32
                    };
                    if !progress(fraction)? {
                        return Err(invalid("model loading cancelled"));
                    }
                    next_report = done.saturating_add(report_step);
                }
                Ok(())
            },
        );
        *caller_slot = earliest;
        caller_error = control_err;
    });

    if let Some(err) = caller_error {
        return Err(err);
    }
    let mut best: Option<(usize, Error)> = None;
    for candidate in failures.into_iter().flatten() {
        let replace = best
            .as_ref()
            .is_none_or(|(best_idx, _)| candidate.0 < *best_idx);
        if replace {
            best = Some(candidate);
        }
    }
    if let Some((_, err)) = best {
        return Err(err);
    }
    Ok(())
}

fn validate_block_scale<const N: usize>(bytes: &[u8], scale_offset: usize) -> Result<()> {
    let (blocks, remainder) = bytes.as_chunks::<N>();
    if !remainder.is_empty() {
        return Err(invalid("invalid executable tensor block length"));
    }
    for block in blocks {
        validate_prism_scale([block[scale_offset], block[scale_offset + 1]])?;
    }
    Ok(())
}

fn validate_payload(kind: u32, bytes: &[u8]) -> Result<()> {
    let finite = match kind {
        0 => {
            let (values, remainder) = bytes.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(invalid("invalid F32 executable tensor payload length"));
            }
            values
                .iter()
                .all(|value| f32::from_le_bytes(*value).is_finite())
        }
        1 => {
            let (values, remainder) = bytes.as_chunks::<2>();
            if !remainder.is_empty() {
                return Err(invalid("invalid F16 executable tensor payload length"));
            }
            values
                .iter()
                .all(|value| u16::from_le_bytes(*value) & 0x7c00 != 0x7c00)
        }
        30 => {
            let (values, remainder) = bytes.as_chunks::<2>();
            if !remainder.is_empty() {
                return Err(invalid("invalid BF16 executable tensor payload length"));
            }
            values
                .iter()
                .all(|value| u16::from_le_bytes(*value) & 0x7f80 != 0x7f80)
        }
        2 => {
            validate_block_scale::<18>(bytes, 0)?;
            true
        }
        8 => {
            validate_block_scale::<34>(bytes, 0)?;
            true
        }
        142 => {
            validate_block_scale::<34>(bytes, 0)?;
            // Every two-bit symbol is valid for native PQ2. The ternary
            // export codec deliberately accepts a narrower symbol set.
            true
        }
        143 => {
            validate_block_scale::<28>(bytes, 26)?;
            // Every fractional trit byte has native decoder semantics;
            // canonical conversion constraints belong to the exporter.
            true
        }
        _ if owned::supported_kind(kind) => {
            let (elements, width) = gguf_context::tensor_layout(kind)
                .ok_or_else(|| invalid("unsupported executable tensor encoding"))?;
            let blocks = bytes.chunks_exact(usize::try_from(width)?);
            if !blocks.remainder().is_empty() {
                return Err(invalid("invalid executable tensor block length"));
            }
            let mut decoded = Vec::new();
            for block in blocks {
                crate::kernels::decode_row_into(
                    kind,
                    usize::try_from(elements)?,
                    block,
                    &mut decoded,
                )?;
                if decoded.iter().any(|value| !value.is_finite()) {
                    return Err(invalid("nonfinite executable tensor payload"));
                }
            }
            true
        }
        26 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(invalid("invalid I32 executable tensor payload length"));
            }
            true
        }
        44..=49 => {
            let width = 2 * usize::try_from(kind - 43)?;
            if !bytes.len().is_multiple_of(width) {
                return Err(invalid("invalid trellis executable tensor payload length"));
            }
            true
        }
        _ => return Err(invalid("unsupported executable tensor encoding")),
    };
    if !finite {
        return Err(invalid("nonfinite executable tensor payload"));
    }
    Ok(())
}

fn validate_prism_scale(bytes: [u8; 2]) -> Result<()> {
    if u16::from_le_bytes(bytes) & 0x7c00 == 0x7c00 {
        return Err(invalid("nonfinite executable tensor payload"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;

    static NEXT_TEST_GGUF: AtomicU64 = AtomicU64::new(0);

    struct TempGguf {
        root: PathBuf,
        path: PathBuf,
        bytes: Vec<u8>,
    }

    impl TempGguf {
        fn create(tensors: &[(&str, &[u64], u32, &[u8])]) -> Result<Self> {
            let id = NEXT_TEST_GGUF.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir()
                .join(format!("SwiftBonsai-ModelUnit-{}-{id}", std::process::id()));
            fs::create_dir(&root)?;
            let path = root.join("model.gguf");
            let mut bytes = Vec::new();
            bytes.extend(b"GGUF");
            bytes.extend(3_u32.to_le_bytes());
            bytes.extend(u64::try_from(tensors.len())?.to_le_bytes());
            bytes.extend(1_u64.to_le_bytes());
            let key = "general.architecture";
            bytes.extend(u64::try_from(key.len())?.to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(8_u32.to_le_bytes());
            let arch = "synthetic";
            bytes.extend(u64::try_from(arch.len())?.to_le_bytes());
            bytes.extend(arch.as_bytes());

            let mut offsets = Vec::with_capacity(tensors.len());
            let mut end = 0_usize;
            for (name, dims, kind, data) in tensors {
                let offset = end.div_ceil(32) * 32;
                offsets.push(offset);
                end = offset + data.len();
                bytes.extend(u64::try_from(name.len())?.to_le_bytes());
                bytes.extend(name.as_bytes());
                bytes.extend(u32::try_from(dims.len())?.to_le_bytes());
                for &dim in *dims {
                    bytes.extend(dim.to_le_bytes());
                }
                bytes.extend(kind.to_le_bytes());
                bytes.extend(u64::try_from(offset)?.to_le_bytes());
            }
            let data_offset = bytes.len().div_ceil(32) * 32;
            bytes.resize(data_offset + end, 0);
            for ((_, _, _, data), offset) in tensors.iter().zip(offsets) {
                bytes[data_offset + offset..data_offset + offset + data.len()]
                    .copy_from_slice(data);
            }
            fs::write(&path, &bytes)?;
            Ok(Self { root, path, bytes })
        }

        fn sha256_hex(&self) -> Result<String> {
            let digest = bonsai_native_hash::hash_bytes(&self.bytes)?;
            Ok(const_hex::encode(digest))
        }
    }

    impl Drop for TempGguf {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
            let _ = fs::remove_dir(&self.root);
        }
    }

    #[test]
    fn validate_payload_fast_paths_q4_0_and_q8_0_scales_and_lengths() -> Result<()> {
        let mut q4_valid = [0x5a_u8; 36];
        q4_valid[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q4_valid[18..20].copy_from_slice(&0x8000_u16.to_le_bytes());
        validate_payload(2, &q4_valid)?;

        let mut q8_valid = [0x7f_u8; 68];
        q8_valid[0..2].copy_from_slice(&0x0000_u16.to_le_bytes());
        q8_valid[34..36].copy_from_slice(&0xbc00_u16.to_le_bytes());
        validate_payload(8, &q8_valid)?;

        for bad_scale in [0x7c00_u16, 0xfc00, 0x7e01, 0xfe01] {
            let mut q4_bad = q4_valid;
            q4_bad[18..20].copy_from_slice(&bad_scale.to_le_bytes());
            assert!(validate_payload(2, &q4_bad).is_err());

            let mut q8_bad = q8_valid;
            q8_bad[34..36].copy_from_slice(&bad_scale.to_le_bytes());
            assert!(validate_payload(8, &q8_bad).is_err());
        }

        for bad_len in [1, 17, 19, 35] {
            assert!(validate_payload(2, &vec![0; bad_len]).is_err());
        }
        for bad_len in [1, 33, 35, 67] {
            assert!(validate_payload(8, &vec![0; bad_len]).is_err());
        }
        Ok(())
    }

    #[test]
    fn load_verified_single_staging_handles_growing_and_shrinking_tensors() -> Result<()> {
        let mut q4 = [0x12_u8; 18];
        q4[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let mut q8_large = [0x01_u8; 68];
        q8_large[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q8_large[34..36].copy_from_slice(&0x4000_u16.to_le_bytes());
        let f32_small = 1.5_f32.to_le_bytes();

        let fixture = TempGguf::create(&[
            ("a.q4", &[32], 2, &q4),
            ("b.q8", &[64], 8, &q8_large),
            ("c.f32", &[1], 0, &f32_small),
        ])?;
        let sha = fixture.sha256_hex()?;
        let mut progress_steps = Vec::new();
        let reader = VerifiedModel::open(
            &fixture.path,
            PRISM_DIALECT,
            u64::try_from(fixture.bytes.len())?,
            &sha,
            1024 * 1024,
        )?;
        let model = Model::load_verified(reader, &sha, 1024 * 1024, &mut |fraction| {
            progress_steps.push(fraction);
            Ok(true)
        })?;
        assert_eq!(&*model.tensors["a.q4"].data, &q4);
        assert_eq!(&*model.tensors["b.q8"].data, &q8_large);
        assert_eq!(&*model.tensors["c.f32"].data, &f32_small);
        assert!(!model.tensors["a.q4"].data.is_mapped());
        assert_eq!(progress_steps.len(), 4);
        assert_eq!(progress_steps.last().copied(), Some(1.0));
        Ok(())
    }

    #[test]
    fn load_verified_mapped_model_validates_in_parallel_and_drops_lock() -> Result<()> {
        let mut pq2_block = [0x5a_u8; 34];
        pq2_block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let pq2_rows = 4_096_usize;
        let pq2_data = pq2_block.repeat((4_096 / 128) * pq2_rows);

        let mut q8_block = [0x01_u8; 34];
        q8_block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let q8_rows = 512_usize;
        let q8_data = q8_block.repeat((4_096 / 32) * q8_rows);

        let mut q4_block = [0x12_u8; 18];
        q4_block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let q4_rows = 256_usize;
        let q4_data = q4_block.repeat((4_096 / 32) * q4_rows);

        let fixture = TempGguf::create(&[
            ("a.pq2", &[4_096, u64::try_from(pq2_rows)?], 142, &pq2_data),
            ("b.q8", &[4_096, u64::try_from(q8_rows)?], 8, &q8_data),
            ("c.q4", &[4_096, u64::try_from(q4_rows)?], 2, &q4_data),
        ])?;
        assert!(fixture.bytes.len() >= 4 * 1024 * 1024);
        let sha = fixture.sha256_hex()?;
        let budget = fixture.bytes.len() + 1024 * 1024;

        let mut progress_steps = Vec::new();
        {
            let reader = VerifiedModel::open(
                &fixture.path,
                PRISM_DIALECT,
                u64::try_from(fixture.bytes.len())?,
                &sha,
                budget,
            )?;
            assert_eq!(reader.is_mapped(), cfg!(windows));
            let model = Model::load_verified(reader, &sha, budget, &mut |fraction| {
                progress_steps.push(fraction);
                Ok(true)
            })?;
            assert_eq!(model.tensors["a.pq2"].data.is_mapped(), cfg!(windows));
            assert_eq!(model.tensors["a.pq2"].data.len(), pq2_data.len());
            assert_eq!(&model.tensors["a.pq2"].data[..68], &pq2_data[..68]);
            assert_eq!(&model.tensors["b.q8"].data[..68], &q8_data[..68]);
            assert_eq!(&model.tensors["c.q4"].data[..36], &q4_data[..36]);
            assert_eq!(progress_steps.first().copied(), Some(0.0));
            assert_eq!(progress_steps.last().copied(), Some(1.0));
            drop(model);
        }

        // Cancellation returns error before completion and releases mapping handles.
        {
            let reader = VerifiedModel::open(
                &fixture.path,
                PRISM_DIALECT,
                u64::try_from(fixture.bytes.len())?,
                &sha,
                budget,
            )?;
            assert!(Model::load_verified(reader, &sha, budget, &mut |_| Ok(false)).is_err());
        }

        // Corrupt a late scale block in the mapped GGUF and verify deterministic rejection.
        let mut corrupted_q4 = q4_data;
        let last_block_start = corrupted_q4.len() - 18;
        corrupted_q4[last_block_start..last_block_start + 2]
            .copy_from_slice(&0x7c00_u16.to_le_bytes());
        let bad_fixture = TempGguf::create(&[
            ("a.pq2", &[4_096, u64::try_from(pq2_rows)?], 142, &pq2_data),
            ("c.q4", &[4_096, u64::try_from(q4_rows)?], 2, &corrupted_q4),
        ])?;
        assert!(bad_fixture.bytes.len() >= 4 * 1024 * 1024);
        let bad_sha = bad_fixture.sha256_hex()?;
        {
            let reader = VerifiedModel::open(
                &bad_fixture.path,
                PRISM_DIALECT,
                u64::try_from(bad_fixture.bytes.len())?,
                &bad_sha,
                bad_fixture.bytes.len() + 1024 * 1024,
            )?;
            assert!(
                Model::load_verified(
                    reader,
                    &bad_sha,
                    bad_fixture.bytes.len() + 1024 * 1024,
                    &mut |_| Ok(true)
                )
                .is_err()
            );
        }
        validate_payload_parallel(142, &pq2_data, 8)?;
        let mut bad_pq2 = pq2_data;
        let bad_pq2_offset = bad_pq2.len() - 34;
        bad_pq2[bad_pq2_offset..bad_pq2_offset + 2].copy_from_slice(&0x7e01_u16.to_le_bytes());
        assert!(validate_payload_parallel(142, &bad_pq2, 8).is_err());

        drop(bad_fixture);
        drop(fixture);
        Ok(())
    }

    #[test]
    fn tensor_bytes_release_mapped_drops_file_mapping_and_leaves_shared_intact() -> Result<()> {
        let mut shared = TensorBytes::from(Arc::<[u8]>::from(vec![7_u8; 64]));
        assert!(!shared.is_mapped());
        assert_eq!(shared.release_mapped(), 0);
        assert_eq!(shared.len(), 64);
        let mut copy = shared.clone();
        TensorBytes::make_mut(&mut copy)[0] = 1;
        assert_eq!(shared[0], 7);
        let allocation = copy.as_ptr();
        TensorBytes::make_mut(&mut copy)[1] = 2;
        assert_eq!(copy.as_ptr(), allocation);
        assert_eq!(&copy[..2], &[1, 2]);

        let id = NEXT_TEST_GGUF.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "SwiftBonsai-ReleaseMapped-{}-{id}.bin",
            std::process::id()
        ));
        let payload = vec![0x3c_u8; 1024];
        fs::write(&path, &payload)?;
        let file = fs::File::open(&path)?;
        let maybe_mapped = bonsai_native_hash::mmap::MappedReadOnlyFile::try_map(&file, 1024)?;
        if let Some(mapped_file) = maybe_mapped {
            let slice = mapped_file.slice(128, 256)?;
            let mut mapped = TensorBytes::from(slice);
            assert!(mapped.is_mapped());
            assert_eq!(mapped.len(), 256);
            let mut detached = mapped.clone();
            TensorBytes::make_mut(&mut detached)[0] = 1;
            assert!(!detached.is_mapped());
            assert_eq!(detached[0], 1);
            assert_eq!(&detached[1..], &mapped[1..]);
            assert_eq!(mapped[0], 0x3c);
            assert_eq!(mapped.release_mapped(), 256);
            assert!(!mapped.is_mapped());
            assert!(mapped.is_empty());
            assert_eq!(mapped.release_mapped(), 0);
        }
        drop(file);
        let _ = fs::remove_file(&path);
        Ok(())
    }

    fn build_buffered_compacted_fixture(ffn_width: usize) -> Result<(TempGguf, [u8; 4])> {
        let mut gate_raw = vec![0_u8; ffn_width * 34];
        for (idx, chunk) in gate_raw.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            chunk[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            for (b_i, byte) in chunk[2..].iter_mut().enumerate() {
                *byte = u8::try_from((idx * 13 + b_i * 7) % 256)?;
            }
        }
        let mut up_raw = vec![0_u8; ffn_width * 28];
        for (idx, chunk) in up_raw.as_chunks_mut::<28>().0.iter_mut().enumerate() {
            chunk[26..28].copy_from_slice(&0x3c00_u16.to_le_bytes());
            for (b_i, byte) in chunk[..26].iter_mut().enumerate() {
                *byte = u8::try_from((idx * 11 + b_i * 5) % 256)?;
            }
        }
        let mut down_raw = vec![0_u8; ffn_width * 2 * 4];
        for (idx, chunk) in down_raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let val = f32::from(u16::try_from((idx * 3 + 1) % 500)?) * 0.0625;
            chunk.copy_from_slice(&val.to_le_bytes());
        }
        let extra = 2.5_f32.to_le_bytes();
        let fixture = TempGguf::create(&[
            (
                "blk.0.ffn_gate.weight",
                &[128, u64::try_from(ffn_width)?],
                142,
                &gate_raw,
            ),
            (
                "blk.0.ffn_up.weight",
                &[128, u64::try_from(ffn_width)?],
                143,
                &up_raw,
            ),
            (
                "blk.0.ffn_down.weight",
                &[u64::try_from(ffn_width)?, 2],
                0,
                &down_raw,
            ),
            ("other.f32", &[1], 0, &extra),
        ])?;
        Ok((fixture, extra))
    }

    fn assert_buffered_compacted_rejections(
        fixture: &TempGguf,
        sha: &str,
        tight_budget: usize,
        plan: CompactedFfnPlan,
    ) -> Result<()> {
        use crate::graph::weight_patch::LayerFfnCompaction;

        let bytes = u64::try_from(fixture.bytes.len())?;
        assert!(Model::load(&fixture.path, bytes, sha, tight_budget).is_err());
        assert!(
            Model::load_verified_compacted_ffn(
                &fixture.path,
                bytes,
                sha,
                tight_budget - 1,
                plan.clone()
            )
            .is_err()
        );
        let bad_sha = "0".repeat(64);
        assert!(
            Model::load_verified_compacted_ffn(&fixture.path, bytes, &bad_sha, tight_budget, plan)
                .is_err()
        );
        let missing_layer_plan = CompactedFfnPlan::new(vec![LayerFfnCompaction {
            layer: 1,
            omitted_groups: vec![0],
            compensation: None,
        }])?;
        assert!(
            Model::load_verified_compacted_ffn(
                &fixture.path,
                bytes,
                sha,
                16 * 1024 * 1024,
                missing_layer_plan,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn load_verified_compacted_ffn_buffered_matches_pq2_ptq1_f32_and_enforces_budget() -> Result<()>
    {
        use crate::graph::weight_patch::{
            COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH, LayerFfnCompaction,
            SELECTIVE_COMPACTED_FFN_PROFILE, compact_down_cols, compact_gate_up_rows,
        };

        let ffn_width = COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH;
        let (fixture, extra) = build_buffered_compacted_fixture(ffn_width)?;
        assert!(fixture.bytes.len() < 4 * 1024 * 1024);
        let sha = fixture.sha256_hex()?;
        let omitted = vec![0_usize, 3, 4, 10, 16];
        let plan = CompactedFfnPlan::new(vec![LayerFfnCompaction {
            layer: 0,
            omitted_groups: omitted.clone(),
            compensation: None,
        }])?;

        let full_model = Model::load(
            &fixture.path,
            u64::try_from(fixture.bytes.len())?,
            &sha,
            16 * 1024 * 1024,
        )?;
        let expected_gate =
            compact_gate_up_rows(&full_model.tensors["blk.0.ffn_gate.weight"], &omitted)?;
        let expected_up =
            compact_gate_up_rows(&full_model.tensors["blk.0.ffn_up.weight"], &omitted)?;
        let expected_down =
            compact_down_cols(&full_model.tensors["blk.0.ffn_down.weight"], &omitted)?;
        let expected_saved = (full_model.tensors["blk.0.ffn_gate.weight"].data.len()
            - expected_gate.data.len())
            + (full_model.tensors["blk.0.ffn_up.weight"].data.len() - expected_up.data.len())
            + (full_model.tensors["blk.0.ffn_down.weight"].data.len() - expected_down.data.len());

        let initial = Model::load_verified_compacted_ffn(
            &fixture.path,
            u64::try_from(fixture.bytes.len())?,
            &sha,
            16 * 1024 * 1024,
            plan.clone(),
        )?;
        assert_eq!(initial.omitted_payload_bytes(), expected_saved);
        assert!(
            initial
                .loading_identity()
                .contains(SELECTIVE_COMPACTED_FFN_PROFILE)
        );
        let tight_budget = initial.retained_storage_bytes();
        assert_buffered_compacted_rejections(&fixture, &sha, tight_budget, plan.clone())?;

        let mut steps = Vec::new();
        let tight = Model::load_verified_compacted_ffn_with_progress(
            &fixture.path,
            u64::try_from(fixture.bytes.len())?,
            &sha,
            tight_budget,
            plan,
            &mut |p| {
                steps.push(p);
                Ok(true)
            },
        )?;
        assert_eq!(steps.last().copied(), Some(1.0));
        assert_eq!(
            &*tight.model().tensors["blk.0.ffn_gate.weight"].data,
            &*expected_gate.data
        );
        assert_eq!(
            &*tight.model().tensors["blk.0.ffn_up.weight"].data,
            &*expected_up.data
        );
        assert_eq!(
            &*tight.model().tensors["blk.0.ffn_down.weight"].data,
            &*expected_down.data
        );
        assert_eq!(&*tight.model().tensors["other.f32"].data, &extra);
        Ok(())
    }
}
pub mod batch_allocator;
pub mod gguf_context;
pub mod lora;
pub mod owned;
pub mod quantization_policy;
pub mod swift;
