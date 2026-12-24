//! Safe System32 Vulkan 1.x loader, native Qualcomm Adreno device selection, and compute runtime.
//!
//! Confines all Vulkan and Win32 loader `unsafe` operations to this module, loads ONLY
//! `%SystemRoot%\System32\vulkan-1.dll`, rejects `VK_*` driver/layer overrides and D3D12/CPU
//! layered drivers, queries full Adreno compute capabilities, inserts explicit pipeline
//! barriers, and latches unrecoverable faults with uncertain-buffer retention until teardown.

use std::cell::Cell;
#[cfg(windows)]
use std::collections::BTreeSet;
use std::collections::HashMap;
#[cfg(windows)]
use std::ffi::CStr;
use std::ops::Range;
use std::ptr::{NonNull, null_mut};
use std::slice;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;
use bonsai_native_hash::Hasher;

#[cfg(windows)]
use crate::MemoryHeapBudget;
#[cfg(any(windows, test))]
use crate::{AdrenoFamily, CoopMatShape, VulkanComputeLimits};
use crate::{Error, VulkanDeviceCapabilities, hash_bytes, hash_u32, hash_u64, hash_usize};

static QGLC_PIPELINE_COMPILE_LOCK: Mutex<()> = Mutex::new(());

const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;
#[cfg(any(windows, test))]
const QUALCOMM_VENDOR_ID: u32 = 0x5143;
const PIPELINE_CACHE_ENVELOPE_MAGIC: &[u8; 8] = b"BSVKPC01";
const PIPELINE_CACHE_HASH_DOMAIN: &[u8] = b"bonsai-vk-pipeline-cache-envelope-v1:";
const PIPELINE_CACHE_DIGEST_BYTES: usize = 32;
const MAX_SHADER_BUNDLE_DIGEST_BYTES: usize = 256;
const MAX_PIPELINE_CACHE_BLOB_BYTES: usize = 64 * 1024 * 1024;
/// Maximum storage buffer bindings supported per inline compute stage.
pub const MAX_STAGE_BINDINGS: usize = 12;
const MAX_PUSH_BYTES: usize = 128;
const MAX_TRACKED_WRITE_RANGES: usize = 16;
const MAX_BARRIER_RANGES: usize = 8;
// The host writes [position, total_seq, past_len, splits, kv_heads, head_groups]
// before queue submission. The final three words are a VkDispatchIndirectCommand.
const DECODE_GRID_OFFSET: u64 = 12;
const DECODE_PARAMETERS_BYTES: u64 = DECODE_GRID_OFFSET + 12;
const MAX_STAGE_PUSH_U32S: usize = MAX_PUSH_BYTES / 4;
const PIPELINED_COMMAND_SLOT_COUNT: usize = 16;
const PERSISTENT_MAX_SETS: u32 = 8192;
const PERSISTENT_MAX_DESCRIPTORS: u32 = 32_768;
/// Maximum descriptor sets allocated inside one synchronous Vulkan command buffer submission.
pub const MAX_DESCRIPTOR_SETS_PER_SUBMIT: usize = 4096;
/// Maximum storage buffer descriptors allocated inside one synchronous Vulkan submission.
pub const MAX_DESCRIPTORS_PER_SUBMIT: usize = 16_384;
const ARENA_CHUNK_BYTES: u64 = 256 * 1024 * 1024;
const EMPTY_BUFFER_SPAN: BufferSpan = BufferSpan {
    buffer: BufferId(0),
    offset: 0,
    range: 0,
};

const FORBIDDEN_VK_ENV_PREFIXES: [&str; 10] = [
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "VK_ADD_DRIVER_FILES",
    "VK_LAYER_PATH",
    "VK_ADD_LAYER_PATH",
    "VK_INSTANCE_LAYERS",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_LOADER_LAYERS_ENABLE",
    "VK_LOADER_LAYERS_DISABLE",
];

/// Opaque handle to a GPU buffer owned by [`AdrenoVulkanDevice`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct BufferId(pub(crate) usize);

impl BufferId {
    /// Returns the deterministic slot index for hashing or diagnostics.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Sub-allocated span within a GPU buffer bound cleanly to a descriptor slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct BufferSpan {
    /// Backing storage buffer handle.
    pub buffer: BufferId,
    /// Byte offset inside `buffer` (aligned to `minStorageBufferOffsetAlignment`).
    pub offset: u64,
    /// Valid byte extent starting at `offset` (or `vk::WHOLE_SIZE` when binding whole).
    pub range: u64,
}

impl BufferSpan {
    /// Creates a span covering the full extent of `buffer` starting at byte offset `0`.
    #[must_use]
    pub const fn whole(buffer: BufferId) -> Self {
        Self {
            buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }
    }

    /// Creates a checked sub-span inside `self` starting at relative `byte_offset`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on zero length, arithmetic overflow, or out-of-bounds sub-ranges.
    pub fn subspan(self, byte_offset: u64, byte_len: u64) -> Result<Self, Error> {
        if byte_len == 0 {
            return Err(Error::InvalidInput(
                "buffer subspan byte length must be >= 1".to_owned(),
            ));
        }
        if self.range != vk::WHOLE_SIZE {
            let rel_end = byte_offset
                .checked_add(byte_len)
                .ok_or_else(|| Error::InvalidInput("buffer subspan overflow".to_owned()))?;
            if rel_end > self.range {
                return Err(Error::InvalidInput(format!(
                    "buffer subspan ({byte_offset}..{rel_end} B) exceeds span range ({} B)",
                    self.range
                )));
            }
        }
        let abs_offset = self
            .offset
            .checked_add(byte_offset)
            .ok_or_else(|| Error::InvalidInput("buffer subspan offset overflow".to_owned()))?;
        Ok(Self {
            buffer: self.buffer,
            offset: abs_offset,
            range: byte_len,
        })
    }
}

/// Opaque handle to a persistent read-only lookup-table storage buffer owned by [`AdrenoVulkanDevice`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeviceLutBuffer {
    buffer: BufferId,
    byte_len: u64,
    element_count: usize,
}

impl DeviceLutBuffer {
    /// Returns the underlying storage [`BufferId`].
    #[must_use]
    pub const fn buffer_id(self) -> BufferId {
        self.buffer
    }

    /// Returns a [`BufferSpan`] covering the populated LUT bytes starting at offset `0`.
    #[must_use]
    pub const fn span(self) -> BufferSpan {
        BufferSpan {
            buffer: self.buffer,
            offset: 0,
            range: self.byte_len,
        }
    }

    /// Returns the populated LUT size in bytes.
    #[must_use]
    pub const fn byte_len(self) -> u64 {
        self.byte_len
    }

    /// Returns the logical element count in the LUT (`byte_len` for raw byte LUTs, `len` for `f32` LUTs).
    #[must_use]
    pub const fn element_count(self) -> usize {
        self.element_count
    }
}

/// Opaque handle to a compiled compute pipeline owned by [`AdrenoVulkanDevice`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct PipelineId(usize);

impl PipelineId {
    /// Returns the deterministic pipeline index for hashing or diagnostics.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }

    #[cfg(test)]
    pub(crate) const fn from_test_index(idx: usize) -> Self {
        Self(idx)
    }
}

/// One compute dispatch stage queued into [`AdrenoVulkanDevice::submit_compute_stages`].
#[derive(Clone, Copy, Debug)]
pub struct ComputeStage<'a> {
    /// Compiled compute pipeline handle.
    pub pipeline: PipelineId,
    /// Storage buffers bound sequentially to set `0`, bindings `0..n`.
    pub buffers: &'a [BufferId],
    /// Push constant `u32` words starting at byte offset `0`.
    pub push_u32s: &'a [u32],
    /// Workgroup grid `[x, y, z]`.
    pub workgroups: [u32; 3],
}

/// One compute dispatch stage binding explicit [`BufferSpan`] sub-ranges.
#[derive(Clone, Copy, Debug)]
pub struct ComputeSpanStage<'a> {
    /// Compiled compute pipeline handle.
    pub pipeline: PipelineId,
    /// Storage buffer spans bound sequentially to set `0`, bindings `0..n`.
    pub buffers: &'a [BufferSpan],
    /// Push constant `u32` words starting at byte offset `0`.
    pub push_u32s: &'a [u32],
    /// Workgroup grid `[x, y, z]`.
    pub workgroups: [u32; 3],
}

/// One owned compute dispatch stage queued inside [`CommandBatchRecorder`] with inline
/// fixed-capacity arrays (zero per-stage heap allocation).
#[derive(Clone, Copy, Debug)]
pub struct OwnedComputeStage {
    /// Compiled compute pipeline handle.
    pub pipeline: PipelineId,
    buffers: [BufferSpan; MAX_STAGE_BINDINGS],
    buffer_len: u8,
    push_u32s: [u32; MAX_STAGE_PUSH_U32S],
    push_len: u8,
    /// Workgroup grid `[x, y, z]`.
    pub workgroups: [u32; 3],
    /// Whether an intra-batch compute memory dependency is emitted before this
    /// stage when it is not the first dispatch in a command buffer submission.
    pub barrier_before: bool,
    // Only reusable split-K commands read their grid at execution time.
    indirect_decode: bool,
}

impl OwnedComputeStage {
    /// Constructs an inline compute dispatch stage copying up to device inline bounds and
    /// preserving excess length counts for validation-time [`Error::ResourceLimit`] rejection.
    #[must_use]
    pub fn new(
        pipeline: PipelineId,
        buffers: &[BufferSpan],
        push_u32s: &[u32],
        workgroups: [u32; 3],
        barrier_before: bool,
    ) -> Self {
        let buffer_len = u8::try_from(buffers.len()).unwrap_or(u8::MAX);
        let copy_buffers = buffers.len().min(MAX_STAGE_BINDINGS);
        let mut inline_buffers = [EMPTY_BUFFER_SPAN; MAX_STAGE_BINDINGS];
        inline_buffers[..copy_buffers].copy_from_slice(&buffers[..copy_buffers]);

        let push_len = u8::try_from(push_u32s.len()).unwrap_or(u8::MAX);
        let copy_push = push_u32s.len().min(MAX_STAGE_PUSH_U32S);
        let mut inline_push = [0_u32; MAX_STAGE_PUSH_U32S];
        inline_push[..copy_push].copy_from_slice(&push_u32s[..copy_push]);

        Self {
            pipeline,
            buffers: inline_buffers,
            buffer_len,
            push_u32s: inline_push,
            push_len,
            workgroups,
            barrier_before,
            indirect_decode: false,
        }
    }

    /// Returns the bound storage buffer spans (clamped to [`MAX_STAGE_BINDINGS`]).
    #[must_use]
    pub fn buffers(&self) -> &[BufferSpan] {
        let len = usize::from(self.buffer_len).min(MAX_STAGE_BINDINGS);
        &self.buffers[..len]
    }

    /// Returns the push constant `u32` words (clamped to inline storage capacity).
    #[must_use]
    pub fn push_u32s(&self) -> &[u32] {
        let len = usize::from(self.push_len).min(MAX_STAGE_PUSH_U32S);
        &self.push_u32s[..len]
    }

    /// Returns the original requested buffer binding count (may exceed [`MAX_STAGE_BINDINGS`]).
    #[must_use]
    pub fn binding_count(&self) -> usize {
        usize::from(self.buffer_len)
    }

    /// Returns the original requested push constant `u32` count.
    #[must_use]
    pub fn push_u32_count(&self) -> usize {
        usize::from(self.push_len)
    }
}

impl PartialEq for OwnedComputeStage {
    fn eq(&self, other: &Self) -> bool {
        self.pipeline == other.pipeline
            && self.workgroups == other.workgroups
            && self.barrier_before == other.barrier_before
            && self.indirect_decode == other.indirect_decode
            && self.buffer_len == other.buffer_len
            && self.push_len == other.push_len
            && self.buffers() == other.buffers()
            && self.push_u32s() == other.push_u32s()
    }
}

impl Eq for OwnedComputeStage {}

/// Multi-stage compute batch recorder with optional intra-batch barriers and chunk planning.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CommandBatchRecorder {
    stages: Vec<OwnedComputeStage>,
}

impl CommandBatchRecorder {
    /// Creates an empty batch recorder.
    #[must_use]
    pub const fn new() -> Self {
        Self { stages: Vec::new() }
    }

    /// Creates an empty batch recorder pre-sized for `capacity` stages.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            stages: Vec::with_capacity(capacity),
        }
    }

    /// Appends a pre-built [`OwnedComputeStage`].
    pub fn push_stage(&mut self, stage: OwnedComputeStage) {
        self.stages.push(stage);
    }

    /// Appends a compute dispatch stage with explicit `barrier_before` synchronization control.
    pub fn push(
        &mut self,
        pipeline: PipelineId,
        buffers: &[BufferSpan],
        push_u32s: &[u32],
        workgroups: [u32; 3],
        barrier_before: bool,
    ) {
        self.stages.push(OwnedComputeStage::new(
            pipeline,
            buffers,
            push_u32s,
            workgroups,
            barrier_before,
        ));
    }

    /// Appends a compute dispatch stage that waits on prior compute shader writes.
    pub fn push_barrier(
        &mut self,
        pipeline: PipelineId,
        buffers: &[BufferSpan],
        push_u32s: &[u32],
        workgroups: [u32; 3],
    ) {
        self.push(pipeline, buffers, push_u32s, workgroups, true);
    }

    // Binding 4 is the read-only host-uploaded parameter buffer. Transient
    // commands use the current direct grid even if descriptor caching fails.
    pub(crate) fn push_splitk_decode(
        &mut self,
        pipeline: PipelineId,
        buffers: &[BufferSpan; 5],
        push_u32s: &[u32; 10],
        workgroups: [u32; 3],
    ) {
        let mut stage = OwnedComputeStage::new(pipeline, buffers, push_u32s, workgroups, true);
        stage.indirect_decode = push_u32s[9] != 0;
        self.stages.push(stage);
    }

    /// Appends a compute dispatch stage that runs concurrently with immediately preceding siblings.
    pub fn push_concurrent(
        &mut self,
        pipeline: PipelineId,
        buffers: &[BufferSpan],
        push_u32s: &[u32],
        workgroups: [u32; 3],
    ) {
        self.push(pipeline, buffers, push_u32s, workgroups, false);
    }

    /// Returns all recorded stages in submission order.
    #[must_use]
    pub fn stages(&self) -> &[OwnedComputeStage] {
        &self.stages
    }

    /// Returns the number of queued compute stages.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.stages.len()
    }

    /// Returns `true` when no stages are currently queued.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Clears all queued stages while preserving allocated capacity.
    pub fn clear(&mut self) {
        self.stages.clear();
    }

    /// Returns total descriptor bindings summed across all queued stages.
    #[must_use]
    pub fn total_descriptors(&self) -> usize {
        self.stages
            .iter()
            .map(OwnedComputeStage::binding_count)
            .sum()
    }

    /// Returns the number of intra-batch barriers that will be emitted inside a single submission.
    #[must_use]
    pub fn intra_batch_barrier_count(&self) -> usize {
        self.stages
            .iter()
            .skip(1)
            .filter(|stage| stage.barrier_before)
            .count()
    }

    /// Partitions queued stages into contiguous submit ranges respecting both
    /// `max_stages_per_submit` (capped at [`MAX_DESCRIPTOR_SETS_PER_SUBMIT`]) and
    /// [`MAX_DESCRIPTORS_PER_SUBMIT`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `max_stages_per_submit == 0`, or
    /// [`Error::ResourceLimit`] if any individual stage exceeds [`MAX_STAGE_BINDINGS`] or push constant limits.
    pub fn split_chunks(&self, max_stages_per_submit: usize) -> Result<Vec<Range<usize>>, Error> {
        plan_batch_chunks(&self.stages, max_stages_per_submit)
    }

    /// Computes a deterministic SHA-256 identity covering all queued stages and barriers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if hashing or length conversion fails.
    pub fn identity_sha256(&self) -> Result<String, Error> {
        let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
        hash_bytes(&mut hasher, b"bonsai-adreno-batch-v1\0")?;
        hash_usize(&mut hasher, self.stages.len())?;
        for stage in &self.stages {
            hash_usize(&mut hasher, stage.pipeline.0)?;
            let flags = u8::from(stage.barrier_before) | (u8::from(stage.indirect_decode) << 1);
            hash_bytes(&mut hasher, &[flags])?;
            for wg in stage.workgroups {
                hash_u32(&mut hasher, wg)?;
            }
            let buffers = stage.buffers();
            hash_usize(&mut hasher, buffers.len())?;
            for span in buffers {
                hash_usize(&mut hasher, span.buffer.0)?;
                hash_u64(&mut hasher, span.offset)?;
                hash_u64(&mut hasher, span.range)?;
            }
            let push_u32s = stage.push_u32s();
            hash_usize(&mut hasher, push_u32s.len())?;
            for &word in push_u32s {
                hash_u32(&mut hasher, word)?;
            }
        }
        let digest = hasher
            .finish()
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        Ok(const_hex::encode(digest))
    }
}

/// Computes contiguous submission ranges for `stages` within `max_stages_per_submit` and
/// hardware descriptor pool ceilings.
///
/// # Errors
/// Returns [`Error::InvalidInput`] if `max_stages_per_submit == 0`, or
/// [`Error::ResourceLimit`] if any single stage binds more than [`MAX_STAGE_BINDINGS`] buffers
/// or exceeds inline push constant limits.
pub fn plan_batch_chunks(
    stages: &[OwnedComputeStage],
    max_stages_per_submit: usize,
) -> Result<Vec<Range<usize>>, Error> {
    if max_stages_per_submit == 0 {
        return Err(Error::InvalidInput(
            "max_stages_per_submit must be >= 1".to_owned(),
        ));
    }
    if stages.is_empty() {
        return Ok(Vec::new());
    }
    let stage_cap = max_stages_per_submit.min(MAX_DESCRIPTOR_SETS_PER_SUBMIT);
    let mut chunks = Vec::new();
    let mut chunk_start = 0_usize;
    let mut chunk_descriptors = 0_usize;

    for (idx, stage) in stages.iter().enumerate() {
        let bindings = stage.binding_count();
        if bindings > MAX_STAGE_BINDINGS {
            return Err(Error::ResourceLimit(format!(
                "stage binding count ({bindings}) exceeds device ceiling ({MAX_STAGE_BINDINGS})"
            )));
        }
        let push_words = stage.push_u32_count();
        if push_words > MAX_STAGE_PUSH_U32S {
            return Err(Error::ResourceLimit(format!(
                "stage push constant count ({push_words} u32s) exceeds device ceiling ({MAX_STAGE_PUSH_U32S} u32s)"
            )));
        }
        let chunk_len = idx - chunk_start;
        if chunk_len > 0
            && (chunk_len >= stage_cap || chunk_descriptors + bindings > MAX_DESCRIPTORS_PER_SUBMIT)
        {
            chunks.push(chunk_start..idx);
            chunk_start = idx;
            chunk_descriptors = 0;
        }
        chunk_descriptors += bindings;
    }
    chunks.push(chunk_start..stages.len());
    Ok(chunks)
}

#[derive(Clone, Copy)]
struct ArenaChunk {
    buffer: BufferId,
    capacity: u64,
    used: u64,
}

/// Bump-allocated GPU resident weight arena backed by `256 MiB` mapped storage buffers.
#[derive(Default)]
pub struct WeightArena {
    align: u64,
    max_range: u64,
    chunks: Vec<ArenaChunk>,
}

impl WeightArena {
    /// Constructs a weight arena aligned cleanly to `device` storage buffer offset limits.
    #[must_use]
    pub fn new(device: &AdrenoVulkanDevice) -> Self {
        let hw_align = device.min_storage_buffer_offset_alignment().max(1);
        let align = if hw_align <= 256 && 256_u64.is_multiple_of(hw_align) {
            256
        } else {
            hw_align
        };
        let max_range = u64::from(
            device
                .capabilities()
                .compute_limits
                .max_storage_buffer_range,
        );
        Self {
            align,
            max_range,
            chunks: Vec::new(),
        }
    }

    fn checked_span_sizes(&self, byte_len: u64) -> Result<(u64, u64), Error> {
        let size = byte_len.max(4);
        let step = size
            .checked_add(self.align - 1)
            .map(|v| (v / self.align) * self.align)
            .ok_or_else(|| Error::ResourceLimit("weight arena size overflow".to_owned()))?;
        if size > self.max_range || step > self.max_range {
            return Err(Error::ResourceLimit(format!(
                "weight tensor ({size} B) exceeds maxStorageBufferRange ({} B)",
                self.max_range
            )));
        }
        Ok((size, step))
    }

    /// Sub-allocates `byte_len` (`>= 4`) bytes from resident arena chunks, creating a new chunk when full.
    ///
    /// # Errors
    /// Returns [`Error::ResourceLimit`] if a single tensor exceeds `maxStorageBufferRange`, or
    /// propagates Vulkan allocation failures from `device`.
    pub fn alloc(
        &mut self,
        device: &mut AdrenoVulkanDevice,
        byte_len: u64,
    ) -> Result<BufferSpan, Error> {
        let (size, step) = self.checked_span_sizes(byte_len)?;
        if let Some(last) = self.chunks.last_mut()
            && last.capacity.saturating_sub(last.used) >= step
        {
            let span = BufferSpan {
                buffer: last.buffer,
                offset: last.used,
                range: size,
            };
            last.used += step;
            return Ok(span);
        }
        let chunk_capacity = ARENA_CHUNK_BYTES.max(step).min(self.max_range);
        let buffer = device.create_storage_buffer(chunk_capacity)?;
        let span = BufferSpan {
            buffer,
            offset: 0,
            range: size,
        };
        self.chunks.push(ArenaChunk {
            buffer,
            capacity: chunk_capacity,
            used: step,
        });
        Ok(span)
    }

    /// Sub-allocates `word_count` `u32` words from resident arena chunks and populates them in
    /// place via `writer`, rolling back the reservation (and freeing any newly created chunk) if
    /// `writer` or flushing fails.
    ///
    /// # Errors
    /// Returns [`Error::ResourceLimit`] on size overflow or `maxStorageBufferRange` exceedance, or
    /// propagates `writer` and Vulkan device errors after rolling back the arena reservation.
    pub fn alloc_u32_in_place<F>(
        &mut self,
        device: &mut AdrenoVulkanDevice,
        word_count: usize,
        writer: F,
    ) -> Result<BufferSpan, Error>
    where
        F: FnOnce(&mut [u8]) -> Result<(), Error>,
    {
        let byte_len = u64::try_from(word_count)
            .ok()
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| Error::ResourceLimit("weight arena byte count overflow".to_owned()))?;
        let (size, step) = self.checked_span_sizes(byte_len)?;
        let (span, created_new_chunk, prev_used) = if let Some(last) = self.chunks.last_mut()
            && last.capacity.saturating_sub(last.used) >= step
        {
            let prev = last.used;
            let span = BufferSpan {
                buffer: last.buffer,
                offset: prev,
                range: size,
            };
            last.used += step;
            (span, false, prev)
        } else {
            let chunk_capacity = ARENA_CHUNK_BYTES.max(step).min(self.max_range);
            let buffer = device.create_storage_buffer(chunk_capacity)?;
            let span = BufferSpan {
                buffer,
                offset: 0,
                range: size,
            };
            self.chunks.push(ArenaChunk {
                buffer,
                capacity: chunk_capacity,
                used: step,
            });
            (span, true, 0)
        };

        if let Err(err) =
            device.write_buffer_u32_in_place(span.buffer, span.offset, word_count, writer)
        {
            self.rollback_reservation(created_new_chunk, prev_used, |id| device.free_buffer(id));
            return Err(err);
        }
        Ok(span)
    }

    fn rollback_reservation(
        &mut self,
        created_new_chunk: bool,
        prev_used: u64,
        free_buf: impl FnOnce(BufferId),
    ) {
        if created_new_chunk {
            if let Some(chunk) = self.chunks.pop() {
                free_buf(chunk.buffer);
            }
        } else if let Some(last) = self.chunks.last_mut() {
            last.used = prev_used;
        }
    }

    /// Frees every backing GPU chunk owned by this arena back to `device`.
    pub fn free_all(&mut self, device: &mut AdrenoVulkanDevice) {
        for chunk in self.chunks.drain(..) {
            device.free_buffer(chunk.buffer);
        }
    }
}

#[cfg(windows)]
mod win_loader {
    use std::ffi::CStr;
    use std::ptr::null_mut;

    use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    use crate::Error;

    pub(super) struct VulkanLibrary {
        handle: HMODULE,
    }

    // SAFETY: `HMODULE` is a process-wide Win32 library handle freed once on Drop after all Vulkan handles are destroyed.
    unsafe impl Send for VulkanLibrary {}

    impl VulkanLibrary {
        pub(super) fn load_system32() -> Result<Self, Error> {
            let mut buffer = [0_u16; 300];
            let buf_cap = u32::try_from(buffer.len())
                .map_err(|_| Error::Vulkan("system directory buffer overflow".to_owned()))?;
            // SAFETY: `buffer` is writable for `buf_cap` UTF-16 code units.
            let sys_len =
                usize::try_from(unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), buf_cap) })
                    .unwrap_or(0);
            if sys_len == 0 || sys_len >= buffer.len() {
                return Err(Error::Unsupported);
            }
            let suffix: Vec<u16> = "\\vulkan-1.dll\0".encode_utf16().collect();
            if sys_len + suffix.len() > buffer.len() {
                return Err(Error::Unsupported);
            }
            buffer[sys_len..sys_len + suffix.len()].copy_from_slice(&suffix);
            let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
            // SAFETY: `buffer` is NUL-terminated UTF-16 pointing into System32.
            let handle = unsafe { LoadLibraryExW(buffer.as_ptr(), null_mut(), flags) };
            if handle.is_null() {
                return Err(Error::Unsupported);
            }
            Ok(Self { handle })
        }

        pub(super) fn symbol(
            &self,
            name: &CStr,
        ) -> Result<unsafe extern "system" fn() -> isize, Error> {
            let ptr = name.as_ptr().cast::<u8>();
            // SAFETY: `self.handle` is a live module handle and `name` is NUL-terminated ASCII.
            let sym = unsafe { GetProcAddress(self.handle, ptr) };
            sym.ok_or(Error::Unsupported)
        }
    }

    impl Drop for VulkanLibrary {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` came from `LoadLibraryExW` and is freed after Vulkan handles drop.
                let _ = unsafe { FreeLibrary(self.handle) };
                self.handle = null_mut();
            }
        }
    }
}

#[derive(Clone, Copy)]
struct MappedPtr(NonNull<u8>);

// SAFETY: Persistent host-visible mappings are synchronized exclusively under `&self`/`&mut self`
// on `AdrenoVulkanDevice` while no GPU command buffer is in flight.
unsafe impl Send for MappedPtr {}

struct OwnedBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size_bytes: u64,
    allocation_size: u64,
    host_coherent: bool,
    host_cached: bool,
    indirect: bool,
    mapped: MappedPtr,
}

#[derive(Clone, Copy)]
enum DispatchGrid {
    Direct([u32; 3]),
    Decode(BufferId),
}

fn destroy_owned_buffer(device: &ash::Device, buf: &OwnedBuffer) {
    // SAFETY: `buf.memory` remains persistently mapped until immediately before destruction.
    unsafe { device.unmap_memory(buf.memory) };
    // SAFETY: Device is idle or tearing down cleanly; destroying owned `vk::Buffer`.
    unsafe { device.destroy_buffer(buf.buffer, None) };
    // SAFETY: Freeing owned `DeviceMemory` after unmapping and destroying its buffer.
    unsafe { device.free_memory(buf.memory, None) };
}

struct OwnedPipeline {
    binding_count: usize,
    push_bytes: u32,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    writable_bindings: Option<u16>,
}

type PendingBatchHandles = (
    Vec<vk::ShaderModule>,
    Vec<vk::DescriptorSetLayout>,
    Vec<vk::PipelineLayout>,
);

#[derive(Clone, Copy)]
enum BufferMemoryPreference {
    DeviceDefault,
    HostCachedReadback,
}

pub(crate) struct CachedComputeChunk {
    command_buffer: vk::CommandBuffer,
    is_final_chunk: bool,
}

struct CommandSlot {
    command_buffer: vk::CommandBuffer,
    descriptor_pool: vk::DescriptorPool,
    needs_pool_reset: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct DescriptorCacheKey {
    pipeline: PipelineId,
    len: u8,
    spans: [BufferSpan; MAX_STAGE_BINDINGS],
}

impl DescriptorCacheKey {
    fn from_spans(pipeline: PipelineId, spans: &[BufferSpan]) -> Self {
        let len = u8::try_from(spans.len()).unwrap_or(u8::MAX);
        let copy_len = spans.len().min(MAX_STAGE_BINDINGS);
        let mut canonical = [EMPTY_BUFFER_SPAN; MAX_STAGE_BINDINGS];
        canonical[..copy_len].copy_from_slice(&spans[..copy_len]);
        Self {
            pipeline,
            len,
            spans: canonical,
        }
    }
}

#[derive(Clone, Copy)]
struct CachedDescriptorSet {
    set: vk::DescriptorSet,
    binding_count: usize,
}

#[derive(Clone, Copy)]
struct UniqueMissDescriptor {
    key: DescriptorCacheKey,
    binding_count: usize,
    first_stage_idx: usize,
}

#[derive(Clone, Copy)]
enum StageSpans<'a> {
    Ids(&'a [BufferId]),
    Spans(&'a [BufferSpan]),
}

impl StageSpans<'_> {
    fn get(self, index: usize) -> Option<BufferSpan> {
        match self {
            Self::Ids(ids) => ids.get(index).copied().map(BufferSpan::whole),
            Self::Spans(spans) => spans.get(index).copied(),
        }
    }

    const fn len(self) -> usize {
        match self {
            Self::Ids(ids) => ids.len(),
            Self::Spans(spans) => spans.len(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SmallBarrierRanges {
    spans: [BufferSpan; MAX_BARRIER_RANGES],
    len: u8,
}

impl SmallBarrierRanges {
    const fn empty() -> Self {
        Self {
            spans: [EMPTY_BUFFER_SPAN; MAX_BARRIER_RANGES],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[BufferSpan] {
        &self.spans[..usize::from(self.len)]
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push_or_merge(&mut self, span: BufferSpan) -> bool {
        let len = usize::from(self.len);
        if let Some(previous) = self.spans[..len]
            .iter_mut()
            .find(|previous| previous.buffer == span.buffer)
        {
            *previous = merge_barrier_spans(*previous, span);
            return true;
        }
        if len >= MAX_BARRIER_RANGES {
            return false;
        }
        self.spans[len] = span;
        self.len += 1;
        true
    }
}

#[derive(Clone, Copy)]
enum MappedAccess {
    Read,
    Write,
    ReadWrite,
    DisjointStagingWrite,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Tracks independent logical Vulkan device extensions and feature flags."
)]
struct EnabledDeviceFeatures {
    sdot_enabled: bool,
    coopmat_enabled: bool,
    vulkan_memory_model_enabled: bool,
    shader_float16_enabled: bool,
    storage_buffer_16bit_enabled: bool,
}

/// Host elapsed time measured in Vulkan command and mapped-memory operations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VulkanExecutionTimings {
    /// Vulkan stage command recording, including synchronization barriers.
    pub command_recording: Duration,
    /// Host time inside Vulkan queue submissions.
    pub queue_submit: Duration,
    /// Host time waiting for submitted fences, including device execution.
    pub fence_wait: Duration,
    /// Host time visiting mapped transfers and performing their cache maintenance.
    pub mapped_transfer: Duration,
}

struct VulkanTimer<'a> {
    started: Instant,
    timings: &'a Cell<Option<VulkanExecutionTimings>>,
    field: fn(&mut VulkanExecutionTimings) -> &mut Duration,
}

impl Drop for VulkanTimer<'_> {
    fn drop(&mut self) {
        if let Some(mut timings) = self.timings.get() {
            let elapsed = (self.field)(&mut timings);
            *elapsed = elapsed.saturating_add(self.started.elapsed());
            self.timings.set(Some(timings));
        }
    }
}

/// Self-contained native Qualcomm Adreno Vulkan compute device and resource owner.
pub struct AdrenoVulkanDevice {
    capabilities: VulkanDeviceCapabilities,
    min_storage_buffer_offset_alignment: u64,
    non_coherent_atom_size: u64,
    enabled_features: EnabledDeviceFeatures,
    buffers: Vec<Option<OwnedBuffer>>,
    uncertain_buffers: Vec<OwnedBuffer>,
    pipelines: Vec<OwnedPipeline>,
    persistent_desc_cache: HashMap<DescriptorCacheKey, CachedDescriptorSet>,
    persistent_sets_used: usize,
    persistent_descriptors_used: usize,
    buffer_free_generation: u64,
    scratch_sets: Vec<vk::DescriptorSet>,
    scratch_stage_miss_idx: Vec<usize>,
    scratch_miss_lookup: HashMap<DescriptorCacheKey, usize>,
    scratch_misses: Vec<UniqueMissDescriptor>,
    scratch_miss_layouts: Vec<vk::DescriptorSetLayout>,
    scratch_allocated_sets: Vec<vk::DescriptorSet>,
    scratch_allocated_persistent: Vec<bool>,
    scratch_buffer_infos: Vec<vk::DescriptorBufferInfo>,
    scratch_writes: Vec<vk::WriteDescriptorSet<'static>>,
    faulted: bool,
    fence: vk::Fence,
    fence_may_be_signaled: bool,
    readback_cmd: vk::CommandBuffer,
    readback_fence: vk::Fence,
    command_slots: Vec<CommandSlot>,
    next_slot_idx: usize,
    pending_submission_count: usize,
    execution_timings: Cell<Option<VulkanExecutionTimings>>,
    pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    pipeline_cache: vk::PipelineCache,
    persistent_descriptor_pool: vk::DescriptorPool,
    command_pool: vk::CommandPool,
    compute_queue: vk::Queue,
    mem_properties: vk::PhysicalDeviceMemoryProperties,
    device: ash::Device,
    instance: ash::Instance,
    _entry: ash::Entry,
    #[cfg(windows)]
    _library: win_loader::VulkanLibrary,
}

/// Hardware, driver, and SPIR-V shader bundle identity bound to a serialized `VkPipelineCache`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PipelineCacheBinding<'a> {
    /// PCI vendor ID (`VkPhysicalDeviceProperties::vendorID`).
    pub vendor_id: u32,
    /// PCI/adapter device ID (`VkPhysicalDeviceProperties::deviceID`).
    pub device_id: u32,
    /// Vulkan driver version (`VkPhysicalDeviceProperties::driverVersion`).
    pub driver_version: u32,
    /// Driver pipeline cache compatibility UUID (`VkPhysicalDeviceProperties::pipelineCacheUUID`).
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    /// Deterministic SHA-256 hex digest (or unique identifier) of the SPIR-V shader bundle.
    pub shader_bundle_sha256: &'a str,
}

impl<'a> PipelineCacheBinding<'a> {
    const fn for_device(
        caps: &VulkanDeviceCapabilities,
        pipeline_cache_uuid: [u8; vk::UUID_SIZE],
        shader_bundle_sha256: &'a str,
    ) -> Self {
        Self {
            vendor_id: caps.vendor_id,
            device_id: caps.device_id,
            driver_version: caps.driver_version,
            pipeline_cache_uuid,
            shader_bundle_sha256,
        }
    }
}

fn validate_shader_bundle_digest(shader_bundle_sha256: &str) -> Result<(), Error> {
    if shader_bundle_sha256.is_empty()
        || shader_bundle_sha256.len() > MAX_SHADER_BUNDLE_DIGEST_BYTES
        || shader_bundle_sha256.chars().any(char::is_control)
    {
        return Err(Error::InvalidInput(
            "invalid shader bundle digest for pipeline cache binding".to_owned(),
        ));
    }
    Ok(())
}

fn compute_pipeline_cache_envelope_digest(
    body: &[u8],
) -> Result<[u8; PIPELINE_CACHE_DIGEST_BYTES], Error> {
    let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
    hash_bytes(&mut hasher, PIPELINE_CACHE_HASH_DOMAIN)?;
    hash_bytes(&mut hasher, body)?;
    hasher
        .finish()
        .map_err(|err| Error::InvalidInput(err.to_string()))
}

/// Serializes `raw_vulkan_cache` into a digest-checked binary envelope bound to `binding`.
///
/// # Errors
/// Returns [`Error::InvalidInput`] if `binding.shader_bundle_sha256` is invalid or `raw_vulkan_cache`
/// exceeds the bounded 64 MiB limit, or [`Error::InvalidInput`] if hashing fails.
pub fn encode_pipeline_cache_envelope(
    binding: &PipelineCacheBinding<'_>,
    raw_vulkan_cache: &[u8],
) -> Result<Vec<u8>, Error> {
    validate_shader_bundle_digest(binding.shader_bundle_sha256)?;
    if raw_vulkan_cache.len() > MAX_PIPELINE_CACHE_BLOB_BYTES {
        return Err(Error::InvalidInput(
            "raw Vulkan pipeline cache exceeds 64 MiB limit".to_owned(),
        ));
    }
    let shader_bytes = binding.shader_bundle_sha256.as_bytes();
    let shader_len_u32 = u32::try_from(shader_bytes.len())
        .map_err(|_| Error::InvalidInput("shader bundle digest length exceeds u32".to_owned()))?;
    let payload_len_u64 = u64::try_from(raw_vulkan_cache.len())
        .map_err(|_| Error::InvalidInput("pipeline cache length exceeds u64".to_owned()))?;

    let header_len = 8 + 4 + 4 + 4 + vk::UUID_SIZE + 4 + shader_bytes.len() + 8;
    let total_len = header_len + raw_vulkan_cache.len() + PIPELINE_CACHE_DIGEST_BYTES;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(PIPELINE_CACHE_ENVELOPE_MAGIC);
    out.extend_from_slice(&binding.vendor_id.to_le_bytes());
    out.extend_from_slice(&binding.device_id.to_le_bytes());
    out.extend_from_slice(&binding.driver_version.to_le_bytes());
    out.extend_from_slice(&binding.pipeline_cache_uuid);
    out.extend_from_slice(&shader_len_u32.to_le_bytes());
    out.extend_from_slice(shader_bytes);
    out.extend_from_slice(&payload_len_u64.to_le_bytes());
    out.extend_from_slice(raw_vulkan_cache);
    let digest = compute_pipeline_cache_envelope_digest(&out)?;
    out.extend_from_slice(&digest);
    Ok(out)
}

/// Verifies `envelope` integrity and binding compatibility against `expected`, returning the
/// borrowed raw `VkPipelineCache` payload bytes on success.
///
/// # Errors
/// Returns [`Error::InvalidInput`] on magic mismatch, digest tamper, truncation, trailing data,
/// oversize payload, or any mismatch across `(vendor_id, device_id, driver_version,
/// pipeline_cache_uuid, shader_bundle_sha256)`.
pub fn decode_pipeline_cache_envelope<'a>(
    envelope: &'a [u8],
    expected: &PipelineCacheBinding<'_>,
) -> Result<&'a [u8], Error> {
    validate_shader_bundle_digest(expected.shader_bundle_sha256)?;
    let min_envelope_bytes = 8 + 4 + 4 + 4 + vk::UUID_SIZE + 4 + 8 + PIPELINE_CACHE_DIGEST_BYTES;
    if envelope.len() < min_envelope_bytes {
        return Err(Error::InvalidInput(
            "serialized Vulkan pipeline cache envelope is truncated".to_owned(),
        ));
    }
    let body_len = envelope.len() - PIPELINE_CACHE_DIGEST_BYTES;
    let (body, trailing_digest) = envelope.split_at(body_len);
    if body.get(..8) != Some(PIPELINE_CACHE_ENVELOPE_MAGIC.as_slice()) {
        return Err(Error::InvalidInput(
            "serialized Vulkan pipeline cache envelope magic mismatch".to_owned(),
        ));
    }
    let actual_digest = compute_pipeline_cache_envelope_digest(body)?;
    if trailing_digest != actual_digest.as_slice() {
        return Err(Error::InvalidInput(
            "serialized Vulkan pipeline cache envelope SHA-256 digest mismatch".to_owned(),
        ));
    }

    let mut pos = 8_usize;
    let take = |pos: &mut usize, n: usize| -> Result<&'a [u8], Error> {
        let end = pos.checked_add(n).ok_or_else(|| {
            Error::InvalidInput("pipeline cache envelope offset overflow".to_owned())
        })?;
        let slice = body
            .get(*pos..end)
            .ok_or_else(|| Error::InvalidInput("pipeline cache envelope truncated".to_owned()))?;
        *pos = end;
        Ok(slice)
    };
    let read_u32 = |bytes: &[u8]| -> Result<u32, Error> {
        let arr: [u8; 4] = bytes
            .try_into()
            .map_err(|_| Error::InvalidInput("pipeline cache header u32 truncated".to_owned()))?;
        Ok(u32::from_le_bytes(arr))
    };

    let vendor_id = read_u32(take(&mut pos, 4)?)?;
    let device_id = read_u32(take(&mut pos, 4)?)?;
    let driver_version = read_u32(take(&mut pos, 4)?)?;
    let uuid_slice = take(&mut pos, vk::UUID_SIZE)?;
    let pipeline_cache_uuid: [u8; vk::UUID_SIZE] = uuid_slice
        .try_into()
        .map_err(|_| Error::InvalidInput("pipeline cache UUID truncated".to_owned()))?;

    let shader_len_u32 = read_u32(take(&mut pos, 4)?)?;
    let shader_len = usize::try_from(shader_len_u32)
        .map_err(|_| Error::InvalidInput("shader bundle digest length overflow".to_owned()))?;
    if shader_len == 0 || shader_len > MAX_SHADER_BUNDLE_DIGEST_BYTES {
        return Err(Error::InvalidInput(
            "serialized shader bundle digest length out of bounds".to_owned(),
        ));
    }
    let shader_bytes = take(&mut pos, shader_len)?;
    let shader_str = std::str::from_utf8(shader_bytes).map_err(|_| {
        Error::InvalidInput("serialized shader bundle digest is non-UTF8".to_owned())
    })?;

    let payload_len_bytes = take(&mut pos, 8)?;
    let payload_len_arr: [u8; 8] = payload_len_bytes
        .try_into()
        .map_err(|_| Error::InvalidInput("pipeline cache payload length truncated".to_owned()))?;
    let payload_len_u64 = u64::from_le_bytes(payload_len_arr);
    let payload_len = usize::try_from(payload_len_u64)
        .map_err(|_| Error::InvalidInput("pipeline cache payload length overflow".to_owned()))?;
    if payload_len > MAX_PIPELINE_CACHE_BLOB_BYTES {
        return Err(Error::InvalidInput(
            "serialized pipeline cache payload exceeds 64 MiB limit".to_owned(),
        ));
    }
    let payload = take(&mut pos, payload_len)?;
    if pos != body.len() {
        return Err(Error::InvalidInput(
            "serialized Vulkan pipeline cache envelope contains unexpected trailing bytes"
                .to_owned(),
        ));
    }

    if vendor_id != expected.vendor_id
        || device_id != expected.device_id
        || driver_version != expected.driver_version
        || pipeline_cache_uuid != expected.pipeline_cache_uuid
        || shader_str != expected.shader_bundle_sha256
    {
        return Err(Error::InvalidInput(
            "serialized Vulkan pipeline cache hardware/driver/shader binding mismatch".to_owned(),
        ));
    }
    Ok(payload)
}

impl AdrenoVulkanDevice {
    /// Rejects environment overrides, loads `%SystemRoot%\System32\vulkan-1.dll`, selects the
    /// native Qualcomm Adreno integrated GPU (`0x5143`), queries capabilities, and creates a
    /// compute queue context.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if forbidden `VK_*` environment overrides are set,
    /// [`Error::Unsupported`] if no native Adreno Vulkan compute adapter exists, or
    /// [`Error::Vulkan`] if Vulkan device/pool creation fails.
    pub fn open() -> Result<Self, Error> {
        check_forbidden_env()?;
        let (device, ()) = Self::open_internal(|_, _| Ok((None, ())))?;
        Ok(device)
    }

    /// Opens the native Qualcomm Adreno Vulkan device, optionally seeding its `VkPipelineCache`
    /// from a previously exported digest-checked envelope bound to this exact adapter, driver,
    /// and `shader_bundle_sha256`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if forbidden `VK_*` environment overrides are set,
    /// `shader_bundle_sha256` is invalid, or `cache_blob` fails envelope/binding validation;
    /// [`Error::Unsupported`] if no native Adreno Vulkan compute adapter exists; or
    /// [`Error::Vulkan`] if Vulkan initialization fails.
    pub fn open_with_pipeline_cache_data(
        cache_blob: Option<&[u8]>,
        shader_bundle_sha256: &str,
    ) -> Result<Self, Error> {
        check_forbidden_env()?;
        validate_shader_bundle_digest(shader_bundle_sha256)?;
        let (device, ()) = Self::open_internal(|caps, uuid| {
            let binding = PipelineCacheBinding::for_device(caps, uuid, shader_bundle_sha256);
            let payload = cache_blob
                .map(|blob| decode_pipeline_cache_envelope(blob, &binding))
                .transpose()?;
            Ok((payload, ()))
        })?;
        Ok(device)
    }

    /// Prepares the shader bundle for the selected adapter and seeds its cache from a compatible
    /// envelope. A malformed or mismatched envelope leaves the new cache empty.
    pub(crate) fn open_with_selected_pipeline_cache<T>(
        cache_blob: Option<&[u8]>,
        prepare: impl FnOnce(&VulkanDeviceCapabilities) -> Result<(String, T), Error>,
    ) -> Result<(Self, T, bool), Error> {
        check_forbidden_env()?;
        let (device, (prepared, reused)) = Self::open_internal(|caps, uuid| {
            let (shader_bundle_sha256, prepared) = prepare(caps)?;
            let binding = PipelineCacheBinding::for_device(caps, uuid, &shader_bundle_sha256);
            let payload = match cache_blob
                .map(|blob| decode_pipeline_cache_envelope(blob, &binding))
                .transpose()
            {
                Ok(payload) => payload,
                Err(Error::InvalidInput(_)) => None,
                Err(err) => return Err(err),
            };
            Ok((payload, (prepared, payload.is_some())))
        })?;
        Ok((device, prepared, reused))
    }

    /// Returns the `VkPhysicalDeviceProperties::pipelineCacheUUID` reported by the active GPU driver.
    #[must_use]
    pub const fn pipeline_cache_uuid(&self) -> [u8; vk::UUID_SIZE] {
        self.pipeline_cache_uuid
    }

    /// Constructs the [`PipelineCacheBinding`] representing this device and `shader_bundle_sha256`.
    #[must_use]
    pub const fn pipeline_cache_binding<'a>(
        &self,
        shader_bundle_sha256: &'a str,
    ) -> PipelineCacheBinding<'a> {
        PipelineCacheBinding::for_device(
            &self.capabilities,
            self.pipeline_cache_uuid,
            shader_bundle_sha256,
        )
    }

    /// Exports the live `VkPipelineCache` serialized bytes wrapped in a digest-checked envelope
    /// bound to `(vendor_id, device_id, driver_version, pipeline_cache_uuid, shader_bundle_sha256)`.
    ///
    /// # Errors
    /// Returns [`Error::DeviceFault`] if the device is faulted, [`Error::InvalidInput`] if
    /// `shader_bundle_sha256` is invalid or serialization overflows, [`Error::Unsupported`] on
    /// non-Windows targets, or [`Error::Vulkan`] if `vkGetPipelineCacheData` fails.
    pub fn export_pipeline_cache_data(&self, shader_bundle_sha256: &str) -> Result<Vec<u8>, Error> {
        if self.faulted {
            return Err(Error::DeviceFault(
                "Adreno Vulkan device faulted and cannot export pipeline cache".to_owned(),
            ));
        }
        validate_shader_bundle_digest(shader_bundle_sha256)?;
        #[cfg(not(windows))]
        {
            Err(Error::Unsupported)
        }
        #[cfg(windows)]
        {
            let _compile_guard = QGLC_PIPELINE_COMPILE_LOCK
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            // SAFETY: `self.pipeline_cache` is live on `self.device` and serialized under `QGLC_PIPELINE_COMPILE_LOCK`.
            let raw = unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) }
                .map_err(|err| Error::Vulkan(format!("get_pipeline_cache_data: {err:?}")))?;
            let binding = self.pipeline_cache_binding(shader_bundle_sha256);
            encode_pipeline_cache_envelope(&binding, &raw)
        }
    }

    #[cfg(not(windows))]
    fn open_internal<'a, T>(
        _prepare: impl FnOnce(
            &VulkanDeviceCapabilities,
            [u8; vk::UUID_SIZE],
        ) -> Result<(Option<&'a [u8]>, T), Error>,
    ) -> Result<(Self, T), Error> {
        Err(Error::Unsupported)
    }

    #[cfg(windows)]
    fn open_internal<'a, T>(
        prepare: impl FnOnce(
            &VulkanDeviceCapabilities,
            [u8; vk::UUID_SIZE],
        ) -> Result<(Option<&'a [u8]>, T), Error>,
    ) -> Result<(Self, T), Error> {
        let library = win_loader::VulkanLibrary::load_system32()?;
        let proc_raw = library.symbol(c"vkGetInstanceProcAddr")?;
        // SAFETY: `vkGetInstanceProcAddr` matches `vk::PFN_vkGetInstanceProcAddr` ABI.
        let get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr =
            unsafe { std::mem::transmute(proc_raw) };
        // SAFETY: Null instance query for `vkCreateInstance` is valid per Vulkan spec.
        let create_fn =
            unsafe { get_instance_proc_addr(vk::Instance::null(), c"vkCreateInstance".as_ptr()) };
        if create_fn.is_none() {
            return Err(Error::Unsupported);
        }
        // SAFETY: `get_instance_proc_addr` is valid for `_library`'s lifetime and `vkCreateInstance` exists.
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr,
            })
        };

        // SAFETY: Querying instance version with no external state.
        let instance_api = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|err| Error::Vulkan(format!("vkEnumerateInstanceVersion failed: {err:?}")))?
            .unwrap_or(vk::API_VERSION_1_0);
        if instance_api < vk::API_VERSION_1_3 {
            return Err(Error::Unsupported);
        }
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"bonsai-adreno-vulkan")
            .application_version(1)
            .engine_name(c"prism")
            .engine_version(1)
            .api_version(vk::API_VERSION_1_3);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: `create_info` points to stack structs valid for this call.
        let instance =
            unsafe { entry.create_instance(&create_info, None) }.map_err(|_| Error::Unsupported)?;

        Self::init_from_instance(entry, instance, library, prepare)
    }

    #[cfg(windows)]
    fn init_from_instance<'a, T>(
        entry: ash::Entry,
        instance: ash::Instance,
        library: win_loader::VulkanLibrary,
        prepare: impl FnOnce(
            &VulkanDeviceCapabilities,
            [u8; vk::UUID_SIZE],
        ) -> Result<(Option<&'a [u8]>, T), Error>,
    ) -> Result<(Self, T), Error> {
        // SAFETY: `instance` is valid; enumerates physical devices.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(list) => list,
            Err(err) => {
                // SAFETY: Destroying partially initialized instance on error path.
                unsafe { instance.destroy_instance(None) };
                return Err(Error::Vulkan(format!(
                    "enumerate_physical_devices: {err:?}"
                )));
            }
        };

        // SAFETY: Querying initial adapter selection handles.
        let Some((
            phys,
            queue_family,
            caps,
            pipeline_cache_uuid,
            mem_properties,
            min_offset_align,
            non_coherent_atom_size,
        )) = select_native_adreno(&entry, &instance, &physical_devices)
        else {
            // SAFETY: No suitable Adreno adapter found; clean up instance.
            unsafe { instance.destroy_instance(None) };
            return Err(Error::Unsupported);
        };

        let (initial_pipeline_cache, prepared) = match prepare(&caps, pipeline_cache_uuid) {
            Ok(prepared) => prepared,
            Err(err) => {
                // SAFETY: Destroy the instance before returning a preparation error.
                unsafe { instance.destroy_instance(None) };
                return Err(err);
            }
        };

        let (device, enabled_features) =
            match create_compute_device(&instance, phys, queue_family, &caps) {
                Ok(pair) => pair,
                Err(err) => {
                    // SAFETY: Clean up instance after device creation failure.
                    unsafe { instance.destroy_instance(None) };
                    return Err(err);
                }
            };

        let device = Self::create_runtime_objects(
            entry,
            instance,
            device,
            library,
            queue_family,
            caps,
            pipeline_cache_uuid,
            initial_pipeline_cache,
            enabled_features,
            &mem_properties,
            min_offset_align,
            non_coherent_atom_size,
        )?;
        Ok((device, prepared))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Transfers ownership of already-created Ash handles cleanly into one owner."
    )]
    #[cfg(windows)]
    #[expect(
        clippy::too_many_lines,
        reason = "Creates Vulkan runtime pools, command slots, pipeline cache, and dedicated readback copy objects with rollback."
    )]
    fn create_runtime_objects(
        entry: ash::Entry,
        instance: ash::Instance,
        device: ash::Device,
        library: win_loader::VulkanLibrary,
        queue_family: u32,
        capabilities: VulkanDeviceCapabilities,
        pipeline_cache_uuid: [u8; vk::UUID_SIZE],
        initial_pipeline_cache: Option<&[u8]>,
        enabled_features: EnabledDeviceFeatures,
        mem_properties: &vk::PhysicalDeviceMemoryProperties,
        min_storage_buffer_offset_alignment: u64,
        non_coherent_atom_size: u64,
    ) -> Result<Self, Error> {
        // SAFETY: `queue_family` and queue index 0 were requested in `DeviceQueueCreateInfo`.
        let compute_queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        // SAFETY: Creating command pool on live device.
        let command_pool =
            unsafe { device.create_command_pool(&pool_info, None) }.map_err(|err| {
                destroy_device_and_instance_on_error(
                    &device,
                    &instance,
                    format!("create_command_pool: {err:?}"),
                )
            })?;

        let (command_slots, persistent_descriptor_pool) =
            match Self::create_slots_and_persistent_pool(&device, command_pool) {
                Ok(pair) => pair,
                Err(msg) => {
                    // SAFETY: Rollback command pool on slot/descriptor pool error.
                    unsafe { device.destroy_command_pool(command_pool, None) };
                    return Err(destroy_device_and_instance_on_error(
                        &device, &instance, msg,
                    ));
                }
            };

        let cache_info = initial_pipeline_cache
            .map_or_else(vk::PipelineCacheCreateInfo::default, |initial_data| {
                vk::PipelineCacheCreateInfo::default().initial_data(initial_data)
            });
        // SAFETY: Creating pipeline cache on live device.
        let pipeline_cache = match unsafe { device.create_pipeline_cache(&cache_info, None) } {
            Ok(cache) => cache,
            Err(err) => {
                Self::destroy_slots_and_pools(
                    &device,
                    command_slots,
                    persistent_descriptor_pool,
                    command_pool,
                );
                return Err(destroy_device_and_instance_on_error(
                    &device,
                    &instance,
                    format!("create_pipeline_cache: {err:?}"),
                ));
            }
        };

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: Creating fence on live device.
        let fence = match unsafe { device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(err) => {
                // SAFETY: Rollback pipeline cache.
                unsafe { device.destroy_pipeline_cache(pipeline_cache, None) };
                Self::destroy_slots_and_pools(
                    &device,
                    command_slots,
                    persistent_descriptor_pool,
                    command_pool,
                );
                return Err(destroy_device_and_instance_on_error(
                    &device,
                    &instance,
                    format!("create_fence: {err:?}"),
                ));
            }
        };

        // SAFETY: Creating dedicated fence for synchronous readback staging copies.
        let readback_fence = match unsafe { device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(err) => {
                // SAFETY: Rollback primary fence.
                unsafe { device.destroy_fence(fence, None) };
                // SAFETY: Rollback pipeline cache.
                unsafe { device.destroy_pipeline_cache(pipeline_cache, None) };
                Self::destroy_slots_and_pools(
                    &device,
                    command_slots,
                    persistent_descriptor_pool,
                    command_pool,
                );
                return Err(destroy_device_and_instance_on_error(
                    &device,
                    &instance,
                    format!("create_fence(readback): {err:?}"),
                ));
            }
        };
        let rb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: Allocating one dedicated primary CB for synchronous readback staging copies.
        let readback_cmd = match unsafe { device.allocate_command_buffers(&rb_alloc) } {
            Ok(cbs) => cbs[0],
            Err(err) => {
                // SAFETY: Rollback readback fence.
                unsafe { device.destroy_fence(readback_fence, None) };
                // SAFETY: Rollback primary fence.
                unsafe { device.destroy_fence(fence, None) };
                // SAFETY: Rollback pipeline cache.
                unsafe { device.destroy_pipeline_cache(pipeline_cache, None) };
                Self::destroy_slots_and_pools(
                    &device,
                    command_slots,
                    persistent_descriptor_pool,
                    command_pool,
                );
                return Err(destroy_device_and_instance_on_error(
                    &device,
                    &instance,
                    format!("allocate_command_buffers(readback): {err:?}"),
                ));
            }
        };

        Ok(Self {
            capabilities,
            min_storage_buffer_offset_alignment,
            non_coherent_atom_size,
            enabled_features,
            buffers: Vec::new(),
            uncertain_buffers: Vec::new(),
            pipelines: Vec::new(),
            persistent_desc_cache: HashMap::new(),
            persistent_sets_used: 0,
            persistent_descriptors_used: 0,
            buffer_free_generation: 0,
            scratch_sets: Vec::new(),
            scratch_stage_miss_idx: Vec::new(),
            scratch_miss_lookup: HashMap::new(),
            scratch_misses: Vec::new(),
            scratch_miss_layouts: Vec::new(),
            scratch_allocated_sets: Vec::new(),
            scratch_allocated_persistent: Vec::new(),
            scratch_buffer_infos: Vec::new(),
            scratch_writes: Vec::new(),
            faulted: false,
            fence,
            fence_may_be_signaled: false,
            readback_cmd,
            readback_fence,
            command_slots,
            next_slot_idx: 0,
            pending_submission_count: 0,
            execution_timings: Cell::new(None),
            pipeline_cache_uuid,
            pipeline_cache,
            persistent_descriptor_pool,
            command_pool,
            compute_queue,
            mem_properties: *mem_properties,
            device,
            instance,
            _entry: entry,
            _library: library,
        })
    }

    #[cfg(windows)]
    fn create_slots_and_persistent_pool(
        device: &ash::Device,
        command_pool: vk::CommandPool,
    ) -> Result<(Vec<CommandSlot>, vk::DescriptorPool), String> {
        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(u32::try_from(PIPELINED_COMMAND_SLOT_COUNT).unwrap_or(16));
        // SAFETY: Allocating `PIPELINED_COMMAND_SLOT_COUNT` primary command buffers from `command_pool`.
        let cmd_bufs = unsafe { device.allocate_command_buffers(&cmd_alloc) }
            .map_err(|err| format!("allocate_command_buffers: {err:?}"))?;

        let desc_count_u32 = u32::try_from(MAX_DESCRIPTORS_PER_SUBMIT).unwrap_or(16_384);
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: desc_count_u32,
        }];
        let max_sets_u32 = u32::try_from(MAX_DESCRIPTOR_SETS_PER_SUBMIT).unwrap_or(4096);
        let desc_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::empty())
            .max_sets(max_sets_u32)
            .pool_sizes(&pool_sizes);
        let mut command_slots = Vec::<CommandSlot>::with_capacity(PIPELINED_COMMAND_SLOT_COUNT);
        for command_buffer in cmd_bufs {
            // SAFETY: Creating per-slot resettable transient descriptor pool on live device.
            let descriptor_pool = match unsafe { device.create_descriptor_pool(&desc_info, None) } {
                Ok(pool) => pool,
                Err(err) => {
                    for slot in command_slots {
                        // SAFETY: Rollback transient descriptor pool on creation error.
                        unsafe { device.destroy_descriptor_pool(slot.descriptor_pool, None) };
                    }
                    return Err(format!("create_descriptor_pool: {err:?}"));
                }
            };
            command_slots.push(CommandSlot {
                command_buffer,
                descriptor_pool,
                needs_pool_reset: false,
            });
        }

        let persistent_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: PERSISTENT_MAX_DESCRIPTORS,
        }];
        let persistent_desc_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(PERSISTENT_MAX_SETS)
            .pool_sizes(&persistent_pool_sizes);
        // SAFETY: Creating persistent descriptor pool supporting individual `free_descriptor_sets`.
        let persistent_descriptor_pool =
            match unsafe { device.create_descriptor_pool(&persistent_desc_info, None) } {
                Ok(pool) => pool,
                Err(err) => {
                    for slot in command_slots {
                        // SAFETY: Rollback per-slot transient descriptor pools.
                        unsafe { device.destroy_descriptor_pool(slot.descriptor_pool, None) };
                    }
                    return Err(format!("create_descriptor_pool (persistent): {err:?}"));
                }
            };

        Ok((command_slots, persistent_descriptor_pool))
    }

    #[cfg(windows)]
    fn destroy_slots_and_pools(
        device: &ash::Device,
        command_slots: Vec<CommandSlot>,
        persistent_descriptor_pool: vk::DescriptorPool,
        command_pool: vk::CommandPool,
    ) {
        // SAFETY: Rollback persistent descriptor pool.
        unsafe { device.destroy_descriptor_pool(persistent_descriptor_pool, None) };
        for slot in command_slots {
            // SAFETY: Rollback per-slot transient descriptor pools.
            unsafe { device.destroy_descriptor_pool(slot.descriptor_pool, None) };
        }
        // SAFETY: Rollback command pool.
        unsafe { device.destroy_command_pool(command_pool, None) };
    }

    /// Returns the discovered Qualcomm Adreno capability snapshot.
    #[must_use]
    pub const fn capabilities(&self) -> &VulkanDeviceCapabilities {
        &self.capabilities
    }

    /// Returns the hardware `minStorageBufferOffsetAlignment` in bytes.
    #[must_use]
    pub const fn min_storage_buffer_offset_alignment(&self) -> u64 {
        self.min_storage_buffer_offset_alignment
    }

    /// Returns `true` if `VK_KHR_shader_integer_dot_product` was enabled on the logical device.
    #[must_use]
    pub const fn integer_dot_product_enabled(&self) -> bool {
        self.enabled_features.sdot_enabled
    }

    /// Returns `true` if a timeout or device loss latched a terminal fault state.
    #[must_use]
    pub const fn is_faulted(&self) -> bool {
        self.faulted
    }

    fn ensure_healthy(&self) -> Result<(), Error> {
        if self.faulted {
            Err(Error::DeviceFault(
                "Vulkan device is in faulted state and requires teardown".to_owned(),
            ))
        } else {
            Ok(())
        }
    }

    /// Allocates a storage buffer large enough for `size_bytes` (`>= 4`).
    ///
    /// # Errors
    /// Returns [`Error::DeviceFault`] if faulted or [`Error::Vulkan`] if buffer/memory allocation fails.
    pub fn create_storage_buffer(&mut self, size_bytes: u64) -> Result<BufferId, Error> {
        self.create_storage_buffer_with_preference(
            size_bytes,
            BufferMemoryPreference::DeviceDefault,
            false,
        )
    }

    pub(crate) fn create_decode_parameters(&mut self, size_bytes: u64) -> Result<BufferId, Error> {
        self.create_storage_buffer_with_preference(
            size_bytes.max(DECODE_PARAMETERS_BYTES),
            BufferMemoryPreference::DeviceDefault,
            true,
        )
    }

    /// Allocates and populates a persistent read-only lookup-table storage buffer from raw bytes.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on empty input or [`Error::DeviceFault`] / [`Error::Vulkan`]
    /// on allocation/upload failure (freeing the buffer on upload error).
    pub fn create_lut_buffer_bytes(&mut self, bytes: &[u8]) -> Result<DeviceLutBuffer, Error> {
        if bytes.is_empty() {
            return Err(Error::InvalidInput(
                "LUT buffer byte slice must not be empty".to_owned(),
            ));
        }
        let byte_len = u64::try_from(bytes.len())
            .map_err(|_| Error::InvalidInput("LUT byte length overflow".to_owned()))?;
        let buffer = self.create_storage_buffer(byte_len)?;
        if let Err(err) = self.write_buffer_bytes(buffer, bytes) {
            self.free_buffer(buffer);
            return Err(err);
        }
        Ok(DeviceLutBuffer {
            buffer,
            byte_len,
            element_count: bytes.len(),
        })
    }

    /// Allocates and populates a persistent read-only lookup-table storage buffer from `f32` values.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on empty input or [`Error::DeviceFault`] / [`Error::Vulkan`]
    /// on allocation/upload failure (freeing the buffer on upload error).
    pub fn create_lut_buffer_f32(&mut self, values: &[f32]) -> Result<DeviceLutBuffer, Error> {
        if values.is_empty() {
            return Err(Error::InvalidInput(
                "LUT buffer f32 slice must not be empty".to_owned(),
            ));
        }
        let byte_len_usize = values
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::InvalidInput("LUT f32 byte length overflow".to_owned()))?;
        let byte_len = u64::try_from(byte_len_usize)
            .map_err(|_| Error::InvalidInput("LUT f32 byte length overflow".to_owned()))?;
        let buffer = self.create_storage_buffer(byte_len)?;
        let write_result =
            self.with_mapped_slice_mut(buffer, 0, byte_len_usize, MappedAccess::Write, |dst| {
                for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                    chunk.copy_from_slice(&val.to_le_bytes());
                }
            });
        if let Err(err) = write_result {
            self.free_buffer(buffer);
            return Err(err);
        }
        Ok(DeviceLutBuffer {
            buffer,
            byte_len,
            element_count: values.len(),
        })
    }

    /// Releases a [`DeviceLutBuffer`] allocated via [`Self::create_lut_buffer_bytes`] or
    /// [`Self::create_lut_buffer_f32`].
    pub fn destroy_lut_buffer(&mut self, lut: DeviceLutBuffer) {
        self.free_buffer(lut.buffer);
    }

    /// Allocates a storage buffer tuned for CPU readback, preferring `HOST_CACHED` memory
    /// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` -> `HOST_VISIBLE | HOST_CACHED`
    /// with explicit invalidation -> `HOST_VISIBLE | HOST_COHERENT`).
    ///
    /// # Errors
    /// Returns [`Error::DeviceFault`] if faulted or [`Error::Vulkan`] if buffer/memory allocation fails.
    pub fn create_readback_storage_buffer(&mut self, size_bytes: u64) -> Result<BufferId, Error> {
        self.create_storage_buffer_with_preference(
            size_bytes,
            BufferMemoryPreference::HostCachedReadback,
            false,
        )
    }

    fn create_storage_buffer_with_preference(
        &mut self,
        size_bytes: u64,
        preference: BufferMemoryPreference,
        indirect: bool,
    ) -> Result<BufferId, Error> {
        self.ensure_healthy()?;
        let size = size_bytes.max(4);
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if indirect {
            usage |= vk::BufferUsageFlags::INDIRECT_BUFFER;
        }
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Creating `vk::Buffer` on live device.
        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|err| Error::Vulkan(format!("create_buffer: {err:?}")))?;
        // SAFETY: Querying memory requirements for `buffer`.
        let reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let Some((mem_type_idx, host_coherent)) =
            find_memory_type(&self.mem_properties, reqs.memory_type_bits, preference)
        else {
            // SAFETY: Cleaning up unused `buffer` handle.
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(Error::ResourceLimit(
                "no host-visible Vulkan memory type satisfies buffer requirements".to_owned(),
            ));
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type_idx);
        // SAFETY: Allocating `reqs.size` bytes on selected `mem_type_idx`.
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                // SAFETY: Destroy unbacked `buffer`.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(Error::Vulkan(format!("allocate_memory: {err:?}")));
            }
        };
        // SAFETY: Binding `memory` at offset 0 to `buffer`.
        if let Err(err) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Free `memory` on bind failure.
            unsafe { self.device.free_memory(memory, None) };
            // SAFETY: Destroy `buffer` on bind failure.
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err(Error::Vulkan(format!("bind_buffer_memory: {err:?}")));
        }
        // SAFETY: `memory` is host-visible and at least `size` bytes; keep persistently mapped until teardown.
        let mapped_raw = unsafe {
            self.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        };
        let mapped = match mapped_raw {
            Ok(ptr) => {
                let Some(nn) = NonNull::new(ptr.cast::<u8>()) else {
                    // SAFETY: Unmapping unexpected null mapping before freeing resources.
                    unsafe { self.device.unmap_memory(memory) };
                    // SAFETY: Free `memory` on null map failure.
                    unsafe { self.device.free_memory(memory, None) };
                    // SAFETY: Destroy `buffer` on null map failure.
                    unsafe { self.device.destroy_buffer(buffer, None) };
                    return Err(Error::Vulkan("map_memory returned null pointer".to_owned()));
                };
                MappedPtr(nn)
            }
            Err(err) => {
                // SAFETY: Free `memory` on map failure.
                unsafe { self.device.free_memory(memory, None) };
                // SAFETY: Destroy `buffer` on map failure.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(Error::Vulkan(format!("map_memory: {err:?}")));
            }
        };

        let host_cached = self
            .mem_properties
            .memory_types
            .get(usize::try_from(mem_type_idx).unwrap_or(usize::MAX))
            .is_some_and(|mt| {
                mt.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_CACHED)
            });
        let slot = OwnedBuffer {
            buffer,
            memory,
            size_bytes: size,
            allocation_size: reqs.size,
            host_coherent,
            host_cached,
            indirect,
            mapped,
        };
        if let Some((empty_idx, empty_slot)) = self
            .buffers
            .iter_mut()
            .enumerate()
            .find(|(_, entry)| entry.is_none())
        {
            *empty_slot = Some(slot);
            Ok(BufferId(empty_idx))
        } else {
            let idx = self.buffers.len();
            self.buffers.push(Some(slot));
            Ok(BufferId(idx))
        }
    }

    // The caller checked a nonempty transfer against the logical buffer.
    // Round only to the cache atoms it touches, including allocation padding.
    fn mapped_transfer_range(
        &self,
        entry: &OwnedBuffer,
        byte_offset: u64,
        byte_len: u64,
    ) -> vk::MappedMemoryRange<'static> {
        let (offset, size) = compute_non_coherent_range(
            byte_offset,
            byte_len,
            entry.allocation_size,
            self.non_coherent_atom_size,
        );
        vk::MappedMemoryRange::default()
            .memory(entry.memory)
            .offset(offset)
            .size(size)
    }

    fn invalidate_memory_range(
        &self,
        entry: &OwnedBuffer,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<(), Error> {
        let range = [self.mapped_transfer_range(entry, byte_offset, byte_len)];
        // SAFETY: Invalidating persistently mapped non-coherent range before host readback.
        unsafe { self.device.invalidate_mapped_memory_ranges(&range) }
            .map_err(|err| Error::Vulkan(format!("invalidate_mapped_memory_ranges: {err:?}")))
    }

    fn flush_memory_range(
        &self,
        entry: &OwnedBuffer,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<(), Error> {
        let range = [self.mapped_transfer_range(entry, byte_offset, byte_len)];
        // SAFETY: Flushing persistently mapped non-coherent range after host write.
        unsafe { self.device.flush_mapped_memory_ranges(&range) }
            .map_err(|err| Error::Vulkan(format!("flush_mapped_memory_ranges: {err:?}")))
    }

    fn with_mapped_slice_mut<F>(
        &self,
        id: BufferId,
        byte_offset: u64,
        byte_len: usize,
        access: MappedAccess,
        visit: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut [u8]),
    {
        match access {
            MappedAccess::DisjointStagingWrite => self.ensure_healthy()?,
            _ => self.ensure_pipelined_idle()?,
        }
        let entry = self
            .buffers
            .get(id.0)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::InvalidInput("invalid buffer handle".to_owned()))?;
        let byte_len_u64 = u64::try_from(byte_len)
            .map_err(|_| Error::InvalidInput("byte length overflow".to_owned()))?;
        let end = byte_offset
            .checked_add(byte_len_u64)
            .ok_or_else(|| Error::InvalidInput("buffer byte range overflow".to_owned()))?;
        if end > entry.size_bytes {
            return Err(Error::InvalidInput(format!(
                "transfer range ({byte_offset}..{end} B) exceeds buffer size ({} B)",
                entry.size_bytes
            )));
        }
        if byte_len == 0 {
            return Ok(());
        }
        let off_usize = usize::try_from(byte_offset)
            .map_err(|_| Error::InvalidInput("buffer offset overflow".to_owned()))?;
        let total_usize = usize::try_from(entry.size_bytes)
            .map_err(|_| Error::InvalidInput("buffer size overflow".to_owned()))?;
        let _timer = self.time_operation(|timings| &mut timings.mapped_transfer);
        if matches!(access, MappedAccess::Read | MappedAccess::ReadWrite) && !entry.host_coherent {
            self.invalidate_memory_range(entry, byte_offset, byte_len_u64)?;
        }
        // SAFETY: The mapping is valid for `total_usize` bytes. Either the queue
        // is idle or the staging owner has excluded all pending uses of this allocation.
        let whole = unsafe { slice::from_raw_parts_mut(entry.mapped.0.as_ptr(), total_usize) };
        visit(&mut whole[off_usize..off_usize + byte_len]);
        if !matches!(access, MappedAccess::Read) && !entry.host_coherent {
            self.flush_memory_range(entry, byte_offset, byte_len_u64)?;
        }
        Ok(())
    }

    /// Writes raw bytes into a persistently mapped storage buffer starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `byte_offset + data.len()` exceeds buffer size.
    pub fn write_buffer_bytes_at(
        &self,
        id: BufferId,
        byte_offset: u64,
        data: &[u8],
    ) -> Result<(), Error> {
        self.with_mapped_slice_mut(id, byte_offset, data.len(), MappedAccess::Write, |dst| {
            dst.copy_from_slice(data);
        })
    }

    /// Uploads raw bytes into a host-visible storage buffer starting at byte offset `0`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `data.len()` exceeds buffer size or [`Error::Vulkan`] if faulted.
    pub fn write_buffer_bytes(&self, id: BufferId, data: &[u8]) -> Result<(), Error> {
        self.write_buffer_bytes_at(id, 0, data)
    }

    /// Exposes a mutable byte slice for `word_count` `u32` words inside a persistently mapped
    /// storage buffer starting at `byte_offset`, flushing only `[byte_offset..byte_offset+byte_len]`
    /// aligned to `nonCoherentAtomSize` if `!host_coherent` and `writer` returns `Ok(())`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on invalid handle, misaligned offset, overflow, or out-of-bounds
    /// range, [`Error::DeviceFault`] if faulted, or propagates `writer` / Vulkan flush errors.
    pub fn write_buffer_u32_in_place<F>(
        &self,
        id: BufferId,
        byte_offset: u64,
        word_count: usize,
        writer: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut [u8]) -> Result<(), Error>,
    {
        self.ensure_pipelined_idle()?;
        let entry = self
            .buffers
            .get(id.0)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::InvalidInput("invalid buffer handle".to_owned()))?;
        if !byte_offset.is_multiple_of(4) {
            return Err(Error::InvalidInput(format!(
                "in-place u32 write offset ({byte_offset}) must be 4-byte aligned"
            )));
        }
        let byte_len = word_count
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidInput("u32 byte count overflow".to_owned()))?;
        let byte_len_u64 = u64::try_from(byte_len)
            .map_err(|_| Error::InvalidInput("byte length overflow".to_owned()))?;
        let end = byte_offset
            .checked_add(byte_len_u64)
            .ok_or_else(|| Error::InvalidInput("buffer byte range overflow".to_owned()))?;
        if end > entry.size_bytes {
            return Err(Error::InvalidInput(format!(
                "transfer range ({byte_offset}..{end} B) exceeds buffer size ({} B)",
                entry.size_bytes
            )));
        }
        if byte_len == 0 {
            return writer(&mut []);
        }
        let off_usize = usize::try_from(byte_offset)
            .map_err(|_| Error::InvalidInput("buffer offset overflow".to_owned()))?;
        let total_usize = usize::try_from(entry.size_bytes)
            .map_err(|_| Error::InvalidInput("buffer size overflow".to_owned()))?;
        let _timer = self.time_operation(|timings| &mut timings.mapped_transfer);
        // SAFETY: `entry.mapped` stays persistently valid for `total_usize` bytes while no GPU queue uses `self`.
        let whole = unsafe { slice::from_raw_parts_mut(entry.mapped.0.as_ptr(), total_usize) };
        writer(&mut whole[off_usize..off_usize + byte_len])?;
        if !entry.host_coherent {
            self.flush_memory_range(entry, byte_offset, byte_len_u64)?;
        }
        Ok(())
    }

    /// Writes `words` into a persistently mapped storage buffer starting at `byte_offset`.
    ///
    /// # Errors
    /// Propagates [`Self::write_buffer_bytes_at`] bounds and overflow errors.
    pub fn write_buffer_u32_at(
        &self,
        id: BufferId,
        byte_offset: u64,
        words: &[u32],
    ) -> Result<(), Error> {
        self.write_mapped_u32(id, byte_offset, words, MappedAccess::Write)
    }

    /// Uploads a slice of `u32` words into a storage buffer starting at byte offset `0`.
    ///
    /// # Errors
    /// Propagates [`Self::write_buffer_u32_at`] errors.
    pub fn write_buffer_u32(&self, id: BufferId, words: &[u32]) -> Result<(), Error> {
        self.write_buffer_u32_at(id, 0, words)
    }

    /// Uploads `u32` words to a graph staging allocation whose last submission has completed.
    pub(crate) fn write_disjoint_staging_u32(
        &self,
        staging: crate::graph::IdleStagingBuffer,
        words: &[u32],
    ) -> Result<(), Error> {
        self.write_mapped_u32(staging.id(), 0, words, MappedAccess::DisjointStagingWrite)
    }

    fn write_mapped_u32(
        &self,
        id: BufferId,
        byte_offset: u64,
        words: &[u32],
        access: MappedAccess,
    ) -> Result<(), Error> {
        let byte_len = words
            .len()
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidInput("u32 byte count overflow".to_owned()))?;
        self.with_mapped_slice_mut(id, byte_offset, byte_len, access, |dst| {
            #[cfg(target_endian = "little")]
            // SAFETY: `words` is a valid initialized `u32` slice of `byte_len` bytes, non-overlapping with `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    byte_len,
                );
            }
            #[cfg(not(target_endian = "little"))]
            for (slot, &word) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *slot = word.to_le_bytes();
            }
        })
    }

    /// Writes `values` into a persistently mapped storage buffer starting at `byte_offset`.
    ///
    /// # Errors
    /// Propagates [`Self::write_buffer_bytes_at`] bounds and overflow errors.
    pub fn write_buffer_f32_at(
        &self,
        id: BufferId,
        byte_offset: u64,
        values: &[f32],
    ) -> Result<(), Error> {
        self.write_mapped_f32(id, byte_offset, values, MappedAccess::Write)
    }

    /// Uploads to a graph staging allocation whose last submission has completed.
    pub(crate) fn write_disjoint_staging_f32(
        &self,
        staging: crate::graph::IdleStagingBuffer,
        values: &[f32],
    ) -> Result<(), Error> {
        self.write_mapped_f32(staging.id(), 0, values, MappedAccess::DisjointStagingWrite)
    }

    fn write_mapped_f32(
        &self,
        id: BufferId,
        byte_offset: u64,
        values: &[f32],
        access: MappedAccess,
    ) -> Result<(), Error> {
        let byte_len = values
            .len()
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidInput("f32 byte count overflow".to_owned()))?;
        self.with_mapped_slice_mut(id, byte_offset, byte_len, access, |dst| {
            #[cfg(target_endian = "little")]
            // SAFETY: `values` is a valid initialized `f32` slice of `byte_len` bytes, non-overlapping with `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    byte_len,
                );
            }
            #[cfg(not(target_endian = "little"))]
            for (slot, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *slot = val.to_le_bytes();
            }
        })
    }

    /// Uploads a slice of `f32` scalars into a storage buffer starting at byte offset `0`.
    ///
    /// # Errors
    /// Propagates [`Self::write_buffer_f32_at`] errors.
    pub fn write_buffer_f32(&self, id: BufferId, values: &[f32]) -> Result<(), Error> {
        self.write_buffer_f32_at(id, 0, values)
    }

    /// Downloads `dst.len()` `f32` values from a persistently mapped buffer starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `dst` exceeds buffer bounds or [`Error::DeviceFault`] if faulted.
    pub fn read_buffer_f32_at(
        &self,
        id: BufferId,
        byte_offset: u64,
        dst: &mut [f32],
    ) -> Result<(), Error> {
        let byte_len = dst
            .len()
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidInput("download byte length overflow".to_owned()))?;
        self.with_mapped_slice_mut(id, byte_offset, byte_len, MappedAccess::Read, |src| {
            #[cfg(target_endian = "little")]
            // SAFETY: `src` and `dst` are non-overlapping for `byte_len` bytes and aligned for byte copy.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>(),
                    byte_len,
                );
            }
            #[cfg(not(target_endian = "little"))]
            for (out_slot, chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *out_slot = f32::from_le_bytes(*chunk);
            }
        })
    }

    /// Downloads `dst.len()` `f32` values from a storage buffer starting at byte offset `0`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `dst` exceeds buffer bounds or [`Error::DeviceFault`] if faulted.
    pub fn read_buffer_f32(&self, id: BufferId, dst: &mut [f32]) -> Result<(), Error> {
        self.read_buffer_f32_at(id, 0, dst)
    }

    /// Replaces `dst` with `len` downloaded floats without first filling their storage.
    /// Leaves the vector empty on error and retains its allocation for the next read.
    pub(crate) fn read_buffer_f32_into(
        &self,
        id: BufferId,
        len: usize,
        dst: &mut Vec<f32>,
    ) -> Result<(), Error> {
        dst.clear();
        let byte_len = len
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::InvalidInput("download byte length overflow".to_owned()))?;
        dst.try_reserve_exact(len)
            .map_err(|_| Error::ResourceLimit("download float allocation failed".to_owned()))?;
        self.with_mapped_slice_mut(id, 0, byte_len, MappedAccess::Read, |src| {
            append_mapped_f32(dst, src.as_chunks::<4>().0);
        })
    }

    /// Read token-major logit rows through one mapped range and preserve each row's allocation.
    pub(crate) fn read_buffer_f32_rows_into(
        &self,
        id: BufferId,
        width: usize,
        rows: &mut [Vec<f32>],
    ) -> Result<(), Error> {
        let row_bytes = width
            .checked_mul(size_of::<f32>())
            .filter(|&bytes| bytes != 0)
            .ok_or_else(|| Error::InvalidInput("invalid float row width".to_owned()))?;
        let byte_len = row_bytes
            .checked_mul(rows.len())
            .ok_or_else(|| Error::InvalidInput("download float rows overflow".to_owned()))?;
        for row in &mut *rows {
            row.clear();
            row.try_reserve_exact(width)
                .map_err(|_| Error::ResourceLimit("download float allocation failed".to_owned()))?;
        }
        self.with_mapped_slice_mut(id, 0, byte_len, MappedAccess::Read, |src| {
            for (row, bytes) in rows.iter_mut().zip(src.chunks_exact(row_bytes)) {
                append_mapped_f32(row, bytes.as_chunks::<4>().0);
            }
        })
    }

    /// Returns the allocated byte capacity of `id`.
    ///
    /// # Errors
    /// Returns [`Error::DeviceFault`] if faulted or [`Error::InvalidInput`] for an invalid handle.
    pub fn buffer_size_bytes(&self, id: BufferId) -> Result<u64, Error> {
        self.ensure_healthy()?;
        self.buffers
            .get(id.0)
            .and_then(Option::as_ref)
            .map(|entry| entry.size_bytes)
            .ok_or_else(|| Error::InvalidInput("invalid buffer handle".to_owned()))
    }

    /// Returns whether `id` resides in `HOST_CACHED` Vulkan memory.
    #[must_use]
    pub(crate) fn is_buffer_host_cached(&self, id: BufferId) -> bool {
        self.buffers
            .get(id.0)
            .and_then(Option::as_ref)
            .is_some_and(|entry| entry.host_cached)
    }

    /// Copies `[src_offset .. src_offset + byte_len]` from `src` into `staging` via GPU
    /// `vkCmdCopyBuffer` with a `TRANSFER_WRITE -> HOST_READ` barrier and waits for completion.
    ///
    /// Caller must ensure pipelined compute work is idle (`ensure_pipelined_idle`).
    pub(crate) fn copy_buffer_to_staging_sync(
        &self,
        src: BufferId,
        src_offset: u64,
        staging: BufferId,
        dst_offset: u64,
        byte_len: u64,
    ) -> Result<(), Error> {
        if byte_len == 0 {
            return Ok(());
        }
        self.ensure_healthy()?;
        self.ensure_pipelined_idle()?;
        let src_entry = self
            .buffers
            .get(src.0)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::InvalidInput("invalid source buffer handle".to_owned()))?;
        let dst_entry = self
            .buffers
            .get(staging.0)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::InvalidInput("invalid staging buffer handle".to_owned()))?;
        let src_end = src_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::InvalidInput("staged copy source offset overflow".to_owned()))?;
        let dst_end = dst_offset.checked_add(byte_len).ok_or_else(|| {
            Error::InvalidInput("staged copy destination offset overflow".to_owned())
        })?;
        if src_end > src_entry.size_bytes || dst_end > dst_entry.size_bytes {
            return Err(Error::InvalidInput(
                "staged copy range exceeds buffer bounds".to_owned(),
            ));
        }

        let cmd_buf = self.readback_cmd;
        // SAFETY: `readback_cmd` is idle before every call (synchronous wait at exit).
        unsafe {
            self.device
                .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|err| Error::Vulkan(format!("reset_command_buffer(readback): {err:?}")))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: Recording one-time transfer command buffer into `readback_cmd`.
        unsafe { self.device.begin_command_buffer(cmd_buf, &begin) }
            .map_err(|err| Error::Vulkan(format!("begin_command_buffer(readback): {err:?}")))?;
        let regions = [vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(byte_len)];
        // SAFETY: Both buffers carry TRANSFER_SRC | TRANSFER_DST and validated disjoint ranges.
        unsafe {
            self.device
                .cmd_copy_buffer(cmd_buf, src_entry.buffer, dst_entry.buffer, &regions);
        }
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst_entry.buffer)
            .offset(dst_offset)
            .size(byte_len)];
        // SAFETY: Making GPU copy visible to subsequent host read (and invalidation if non-coherent).
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
        // SAFETY: Ending recorded transfer command buffer prior to submit.
        unsafe { self.device.end_command_buffer(cmd_buf) }
            .map_err(|err| Error::Vulkan(format!("end_command_buffer(readback): {err:?}")))?;

        let fences = [self.readback_fence];
        let cmd_bufs = [cmd_buf];
        let submits = [vk::SubmitInfo::default().command_buffers(&cmd_bufs)];
        // SAFETY: Single-threaded synchronous submit of `readback_cmd` using dedicated fence.
        unsafe {
            self.device
                .queue_submit(self.compute_queue, &submits, self.readback_fence)
        }
        .map_err(|err| {
            if err == vk::Result::ERROR_DEVICE_LOST {
                Error::DeviceFault("queue_submit(readback) returned ERROR_DEVICE_LOST".to_owned())
            } else {
                Error::Vulkan(format!("queue_submit(readback): {err:?}"))
            }
        })?;
        // SAFETY: Waiting for transfer fence with bounded timeout.
        let wait = unsafe { self.device.wait_for_fences(&fences, true, FENCE_TIMEOUT_NS) };
        if let Err(err) = wait {
            return Err(match err {
                vk::Result::TIMEOUT => {
                    Error::DeviceFault("readback copy fence timed out".to_owned())
                }
                vk::Result::ERROR_DEVICE_LOST => {
                    Error::DeviceFault("readback copy fence lost device".to_owned())
                }
                other => Error::Vulkan(format!("wait_for_fences(readback): {other:?}")),
            });
        }
        // SAFETY: Fence is signaled and idle; reset for next readback copy.
        unsafe { self.device.reset_fences(&fences) }
            .map_err(|err| Error::Vulkan(format!("reset_fences(readback): {err:?}")))?;
        Ok(())
    }

    /// Reads `dst.len()` `f32` values via a reusable `HostCachedReadback` staging buffer when
    /// `id` is not already `HOST_CACHED`, avoiding uncached WC/PCIe CPU stalls.
    pub(crate) fn read_buffer_f32_staged(
        &self,
        id: BufferId,
        staging: BufferId,
        dst: &mut [f32],
    ) -> Result<(), Error> {
        if dst.is_empty() || id == staging || self.is_buffer_host_cached(id) {
            return self.read_buffer_f32(id, dst);
        }
        let staging_elems = usize::try_from(self.buffer_size_bytes(staging)? / 4)
            .unwrap_or(usize::MAX)
            .max(1);
        let mut cursor = 0_usize;
        while cursor < dst.len() {
            let chunk = (dst.len() - cursor).min(staging_elems);
            let src_offset = u64::try_from(cursor)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| Error::InvalidInput("staged read offset overflow".to_owned()))?;
            let chunk_bytes = u64::try_from(chunk)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| Error::InvalidInput("staged read length overflow".to_owned()))?;
            self.copy_buffer_to_staging_sync(id, src_offset, staging, 0, chunk_bytes)?;
            self.read_buffer_f32_at(staging, 0, &mut dst[cursor..cursor + chunk])?;
            cursor += chunk;
        }
        Ok(())
    }

    /// Replaces `dst` with `len` floats read via `HostCachedReadback` staging when needed.
    pub(crate) fn read_buffer_f32_into_staged(
        &self,
        id: BufferId,
        staging: BufferId,
        len: usize,
        dst: &mut Vec<f32>,
    ) -> Result<(), Error> {
        if len == 0 || id == staging || self.is_buffer_host_cached(id) {
            return self.read_buffer_f32_into(id, len, dst);
        }
        dst.clear();
        dst.try_reserve_exact(len)
            .map_err(|_| Error::ResourceLimit("download float allocation failed".to_owned()))?;
        let staging_elems = usize::try_from(self.buffer_size_bytes(staging)? / 4)
            .unwrap_or(usize::MAX)
            .max(1);
        let mut cursor = 0_usize;
        while cursor < len {
            let chunk = (len - cursor).min(staging_elems);
            let src_offset = u64::try_from(cursor)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| Error::InvalidInput("staged read offset overflow".to_owned()))?;
            let chunk_bytes = chunk
                .checked_mul(size_of::<f32>())
                .ok_or_else(|| Error::InvalidInput("download byte length overflow".to_owned()))?;
            let chunk_bytes_u64 = u64::try_from(chunk_bytes)
                .map_err(|_| Error::InvalidInput("staged read length overflow".to_owned()))?;
            self.copy_buffer_to_staging_sync(id, src_offset, staging, 0, chunk_bytes_u64)?;
            self.with_mapped_slice_mut(staging, 0, chunk_bytes, MappedAccess::Read, |src| {
                append_mapped_f32(dst, src.as_chunks::<4>().0);
            })?;
            cursor += chunk;
        }
        Ok(())
    }

    /// Appends `count` `u32` words read via `HostCachedReadback` staging when needed.
    pub(crate) fn append_buffer_words_staged(
        &self,
        id: BufferId,
        staging: BufferId,
        byte_offset: u64,
        count: usize,
        dst: &mut Vec<u32>,
    ) -> Result<(), Error> {
        if count == 0 || id == staging || self.is_buffer_host_cached(id) {
            return self.append_buffer_words(id, byte_offset, count, dst);
        }
        dst.try_reserve(count)
            .map_err(|_| Error::ResourceLimit("download word allocation failed".to_owned()))?;
        let staging_words = usize::try_from(self.buffer_size_bytes(staging)? / 4)
            .unwrap_or(usize::MAX)
            .max(1);
        let mut cursor = 0_usize;
        while cursor < count {
            let chunk = (count - cursor).min(staging_words);
            let cur_offset = u64::try_from(cursor)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| byte_offset.checked_add(v))
                .ok_or_else(|| Error::InvalidInput("staged read offset overflow".to_owned()))?;
            let chunk_bytes_u64 = u64::try_from(chunk)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| Error::InvalidInput("staged read length overflow".to_owned()))?;
            self.copy_buffer_to_staging_sync(id, cur_offset, staging, 0, chunk_bytes_u64)?;
            self.append_buffer_words(staging, 0, chunk, dst)?;
            cursor += chunk;
        }
        Ok(())
    }

    /// Downloads raw bytes from a persistently mapped storage buffer starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `byte_offset + dst.len()` exceeds buffer bounds or
    /// [`Error::DeviceFault`] if faulted.
    pub fn read_buffer_bytes_at(
        &self,
        id: BufferId,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        self.with_mapped_slice_mut(id, byte_offset, dst.len(), MappedAccess::Read, |src| {
            dst.copy_from_slice(src);
        })
    }

    /// Downloads raw bytes from a persistently mapped storage buffer starting at byte offset `0`.
    ///
    /// # Errors
    /// Propagates [`Self::read_buffer_bytes_at`] bounds or fault errors.
    pub fn read_buffer_bytes(&self, id: BufferId, dst: &mut [u8]) -> Result<(), Error> {
        self.read_buffer_bytes_at(id, 0, dst)
    }

    /// Appends the requested mapped words, preserving the destination prefix.
    pub(crate) fn append_buffer_words(
        &self,
        id: BufferId,
        byte_offset: u64,
        count: usize,
        dst: &mut Vec<u32>,
    ) -> Result<(), Error> {
        if count == 0 {
            return Ok(());
        }
        let byte_len = count
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::InvalidInput("download word length overflow".to_owned()))?;
        dst.try_reserve(count)
            .map_err(|_| Error::ResourceLimit("download word allocation failed".to_owned()))?;
        self.with_mapped_slice_mut(id, byte_offset, byte_len, MappedAccess::Read, |src| {
            dst.extend(
                src.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes),
            );
        })
    }

    /// Zero-fills `byte_len` bytes in a persistently mapped storage buffer starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `byte_offset + byte_len` overflows or exceeds buffer size,
    /// or [`Error::DeviceFault`] if faulted.
    pub fn fill_buffer_zero(
        &self,
        id: BufferId,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<(), Error> {
        let len_usize = usize::try_from(byte_len)
            .map_err(|_| Error::InvalidInput("zero-fill byte length overflow".to_owned()))?;
        self.with_mapped_slice_mut(id, byte_offset, len_usize, MappedAccess::Write, |dst| {
            dst.fill(0);
        })
    }

    /// Copies `byte_len` bytes between persistently mapped storage buffers (or within one buffer).
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on invalid handles or out-of-bounds ranges, or
    /// [`Error::DeviceFault`] if the device is faulted.
    pub fn copy_buffer_bytes(
        &self,
        src: BufferId,
        src_offset: u64,
        dst: BufferId,
        dst_offset: u64,
        byte_len: u64,
    ) -> Result<(), Error> {
        self.ensure_pipelined_idle()?;
        let src_entry = self
            .buffers
            .get(src.0)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::InvalidInput("invalid source buffer handle".to_owned()))?;
        let dst_entry = self
            .buffers
            .get(dst.0)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::InvalidInput("invalid destination buffer handle".to_owned()))?;
        let src_end = src_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::InvalidInput("source buffer range overflow".to_owned()))?;
        let dst_end = dst_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::InvalidInput("destination buffer range overflow".to_owned()))?;
        if src_end > src_entry.size_bytes {
            return Err(Error::InvalidInput(format!(
                "source copy range ({src_offset}..{src_end} B) exceeds buffer size ({} B)",
                src_entry.size_bytes
            )));
        }
        if dst_end > dst_entry.size_bytes {
            return Err(Error::InvalidInput(format!(
                "destination copy range ({dst_offset}..{dst_end} B) exceeds buffer size ({} B)",
                dst_entry.size_bytes
            )));
        }
        if byte_len == 0 {
            return Ok(());
        }
        let len_u = usize::try_from(byte_len)
            .map_err(|_| Error::InvalidInput("copy byte length overflow".to_owned()))?;
        let src_off_u = usize::try_from(src_offset)
            .map_err(|_| Error::InvalidInput("source offset overflow".to_owned()))?;
        let dst_off_u = usize::try_from(dst_offset)
            .map_err(|_| Error::InvalidInput("destination offset overflow".to_owned()))?;
        if src == dst {
            let first = src_offset.min(dst_offset);
            let span = usize::try_from(src_end.max(dst_end) - first)
                .map_err(|_| Error::InvalidInput("copy span overflow".to_owned()))?;
            let from = src_off_u.saturating_sub(dst_off_u);
            let to = dst_off_u.saturating_sub(src_off_u);
            return self.with_mapped_slice_mut(
                src,
                first,
                span,
                MappedAccess::ReadWrite,
                |region| {
                    region.copy_within(from..from + len_u, to);
                },
            );
        }
        let src_total_u = usize::try_from(src_entry.size_bytes)
            .map_err(|_| Error::InvalidInput("source buffer size overflow".to_owned()))?;
        let dst_total_u = usize::try_from(dst_entry.size_bytes)
            .map_err(|_| Error::InvalidInput("destination buffer size overflow".to_owned()))?;
        let _timer = self.time_operation(|timings| &mut timings.mapped_transfer);
        if !src_entry.host_coherent {
            self.invalidate_memory_range(src_entry, src_offset, byte_len)?;
        }
        // SAFETY: `src_entry.mapped` is persistently mapped for `src_total_u` bytes while queue is idle.
        let src_whole = unsafe { slice::from_raw_parts(src_entry.mapped.0.as_ptr(), src_total_u) };
        // SAFETY: `dst_entry.mapped` belongs to a distinct `OwnedBuffer` (`src != dst`) for `dst_total_u` bytes.
        let dst_whole =
            unsafe { slice::from_raw_parts_mut(dst_entry.mapped.0.as_ptr(), dst_total_u) };
        dst_whole[dst_off_u..dst_off_u + len_u]
            .copy_from_slice(&src_whole[src_off_u..src_off_u + len_u]);
        if !dst_entry.host_coherent {
            self.flush_memory_range(dst_entry, dst_offset, byte_len)?;
        }
        Ok(())
    }

    pub(crate) const fn buffer_free_generation(&self) -> u64 {
        self.buffer_free_generation
    }

    /// Drains pending work before releasing a buffer. Retains the allocation
    /// through teardown if queue completion is uncertain.
    ///
    /// Also invalidates and frees any persistently cached descriptor sets referencing `id` so
    /// subsequent allocations reusing `BufferId` never observe stale bindings.
    pub fn free_buffer(&mut self, id: BufferId) {
        let Some(buf) = self.buffers.get_mut(id.0).and_then(Option::take) else {
            return;
        };
        self.abort_pipelined_session();
        self.invalidate_persistent_descriptors_for_buffer(id);
        self.buffer_free_generation = self.buffer_free_generation.wrapping_add(1);
        if self.faulted {
            self.uncertain_buffers.push(buf);
        } else {
            destroy_owned_buffer(&self.device, &buf);
        }
    }

    fn invalidate_persistent_descriptors_for_buffer(&mut self, id: BufferId) {
        if self.persistent_desc_cache.is_empty() {
            return;
        }
        let mut stale_keys = Vec::new();
        let mut stale_sets = Vec::new();
        for (&key, &entry) in &self.persistent_desc_cache {
            let len = usize::from(key.len).min(MAX_STAGE_BINDINGS);
            if key.spans[..len].iter().any(|span| span.buffer == id) {
                stale_keys.push(key);
                stale_sets.push(entry.set);
            }
        }
        if stale_keys.is_empty() {
            return;
        }
        for key in &stale_keys {
            if let Some(removed) = self.persistent_desc_cache.remove(key) {
                self.persistent_descriptors_used = self
                    .persistent_descriptors_used
                    .saturating_sub(removed.binding_count);
            }
        }
        self.persistent_sets_used = self.persistent_sets_used.saturating_sub(stale_sets.len());
        if !self.faulted {
            // SAFETY: Buffers are only freed while GPU queue is idle; releasing invalidated sets.
            let _ = unsafe {
                self.device
                    .free_descriptor_sets(self.persistent_descriptor_pool, &stale_sets)
            };
        }
    }

    fn validate_pipeline_spec(
        &self,
        spirv_words: &[u32],
        binding_count: usize,
        push_u32_count: usize,
    ) -> Result<(u32, bool), Error> {
        if spirv_words.len() < 5 {
            return Err(Error::InvalidInput("empty SPIR-V shader module".to_owned()));
        }
        if binding_count > MAX_STAGE_BINDINGS {
            return Err(Error::ResourceLimit(format!(
                "binding count ({binding_count}) exceeds device fast-path ceiling ({MAX_STAGE_BINDINGS})"
            )));
        }
        let push_bytes = u32::try_from(push_u32_count)
            .ok()
            .and_then(|c| c.checked_mul(4))
            .ok_or_else(|| Error::InvalidInput("push constant size overflow".to_owned()))?;
        let max_push = self
            .capabilities
            .compute_limits
            .max_push_constants_size
            .min(u32::try_from(MAX_PUSH_BYTES).unwrap_or(128));
        if push_bytes > max_push {
            return Err(Error::ResourceLimit(format!(
                "push constants ({push_bytes} B) exceed limit ({max_push} B)"
            )));
        }
        let uses_subgroup_size_64 = validate_spirv_device_capabilities(
            spirv_words,
            self.enabled_features,
            self.capabilities.wave64_subgroup_shuffle,
        )?;
        Ok((push_bytes, uses_subgroup_size_64))
    }

    fn destroy_pending_pipeline_batch(
        &self,
        shader_modules: Vec<vk::ShaderModule>,
        layouts: Vec<vk::PipelineLayout>,
        set_layouts: Vec<vk::DescriptorSetLayout>,
    ) {
        for layout in layouts.into_iter().rev() {
            // SAFETY: Cleaning up unused `vk::PipelineLayout` after batch failure.
            unsafe { self.device.destroy_pipeline_layout(layout, None) };
        }
        for set_layout in set_layouts.into_iter().rev() {
            // SAFETY: Cleaning up unused `vk::DescriptorSetLayout` after batch failure.
            unsafe { self.device.destroy_descriptor_set_layout(set_layout, None) };
        }
        for shader_module in shader_modules.into_iter().rev() {
            // SAFETY: Cleaning up temporary `vk::ShaderModule` after batch failure.
            unsafe { self.device.destroy_shader_module(shader_module, None) };
        }
    }

    fn create_pending_pipeline_handles(
        &self,
        specs: &[(&[u32], usize, usize)],
        meta: &[(usize, u32, bool)],
    ) -> Result<PendingBatchHandles, Error> {
        let mut shader_modules = Vec::with_capacity(specs.len());
        let mut set_layouts = Vec::with_capacity(specs.len());
        let mut layouts = Vec::with_capacity(specs.len());

        for (&(spirv_words, binding_count, _), &(_, push_bytes, _)) in specs.iter().zip(meta) {
            let shader_info = vk::ShaderModuleCreateInfo::default().code(spirv_words);
            // SAFETY: `spirv_words` slice is valid for `shader_info` duration.
            let shader_module =
                match unsafe { self.device.create_shader_module(&shader_info, None) } {
                    Ok(sm) => sm,
                    Err(err) => {
                        self.destroy_pending_pipeline_batch(shader_modules, layouts, set_layouts);
                        return Err(Error::Vulkan(format!("create_shader_module: {err:?}")));
                    }
                };
            shader_modules.push(shader_module);

            let mut bindings = [vk::DescriptorSetLayoutBinding::default(); MAX_STAGE_BINDINGS];
            for (idx, dst) in bindings.iter_mut().take(binding_count).enumerate() {
                *dst = vk::DescriptorSetLayoutBinding {
                    binding: u32::try_from(idx).unwrap_or(0),
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    p_immutable_samplers: null_mut(),
                    _marker: std::marker::PhantomData,
                };
            }
            let set_layout_info =
                vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings[..binding_count]);
            // SAFETY: Creating descriptor set layout on live device.
            let set_layout = match unsafe {
                self.device
                    .create_descriptor_set_layout(&set_layout_info, None)
            } {
                Ok(sl) => sl,
                Err(err) => {
                    self.destroy_pending_pipeline_batch(shader_modules, layouts, set_layouts);
                    return Err(Error::Vulkan(format!(
                        "create_descriptor_set_layout: {err:?}"
                    )));
                }
            };
            set_layouts.push(set_layout);

            let push_range = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: push_bytes,
            }];
            let push_slice = if push_bytes > 0 { &push_range[..] } else { &[] };
            let sl_arr = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sl_arr)
                .push_constant_ranges(push_slice);
            // SAFETY: Creating pipeline layout on live device.
            let layout = match unsafe { self.device.create_pipeline_layout(&layout_info, None) } {
                Ok(pl) => pl,
                Err(err) => {
                    self.destroy_pending_pipeline_batch(shader_modules, layouts, set_layouts);
                    return Err(Error::Vulkan(format!("create_pipeline_layout: {err:?}")));
                }
            };
            layouts.push(layout);
        }

        Ok((shader_modules, set_layouts, layouts))
    }

    /// Compiles a batch of SPIR-V 1.6 compute shader modules in a single `vkCreateComputePipelines`
    /// call under `QGLC_PIPELINE_COMPILE_LOCK`, destroying all temporary `ShaderModule`s and
    /// cleaning up layouts and partial pipelines on failure.
    ///
    /// Each entry in `specs` is `(spirv_words, binding_count, push_u32_count)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on empty SPIR-V or invalid descriptor/push counts,
    /// [`Error::ResourceLimit`] if bindings or push bytes exceed device limits,
    /// [`Error::Unsupported`] if subgroup shuffle is unsupported, [`Error::DeviceFault`] if faulted,
    /// or [`Error::Vulkan`] if Vulkan module/layout/pipeline creation fails.
    pub fn create_compute_pipelines_batch(
        &mut self,
        specs: &[(&[u32], usize, usize)],
    ) -> Result<Vec<PipelineId>, Error> {
        self.ensure_healthy()?;
        if specs.is_empty() {
            return Ok(Vec::new());
        }

        let mut meta = Vec::with_capacity(specs.len());
        for &(spirv_words, binding_count, push_u32_count) in specs {
            let (push_bytes, uses_subgroup_shuffle) =
                self.validate_pipeline_spec(spirv_words, binding_count, push_u32_count)?;
            meta.push((binding_count, push_bytes, uses_subgroup_shuffle));
        }

        // Adreno QGLC shader compiler uses shared in-process state during concurrent compiles.
        let compile_guard = QGLC_PIPELINE_COMPILE_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        let (shader_modules, set_layouts, layouts) =
            self.create_pending_pipeline_handles(specs, &meta)?;

        let mut req_subgroup_sizes = vec![
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(64);
            specs.len()
        ];
        let mut cp_infos = Vec::with_capacity(specs.len());
        for (((&shader_module, &layout), &(_, _, uses_subgroup_shuffle)), req_sub) in shader_modules
            .iter()
            .zip(&layouts)
            .zip(&meta)
            .zip(req_subgroup_sizes.iter_mut())
        {
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader_module)
                .name(c"main");
            if uses_subgroup_shuffle
                && self
                    .capabilities
                    .compute_limits
                    .max_compute_work_group_invocations
                    >= 64
                && self.capabilities.wave64_subgroup_shuffle
            {
                stage = stage.push_next(req_sub);
            }
            cp_infos.push(
                vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout),
            );
        }

        // SAFETY: Creating compute pipeline batch with persistent `pipeline_cache` under `QGLC_PIPELINE_COMPILE_LOCK`.
        let pipelines = unsafe {
            self.device
                .create_compute_pipelines(self.pipeline_cache, &cp_infos, None)
        };
        for shader_module in shader_modules {
            // SAFETY: Shader module is no longer needed once `create_compute_pipelines` returns.
            unsafe { self.device.destroy_shader_module(shader_module, None) };
        }

        let compiled = match pipelines {
            Ok(list) if list.len() == specs.len() => list,
            Ok(list) => {
                for p in list {
                    if p != vk::Pipeline::null() {
                        // SAFETY: Destroy returned pipelines on unexpected length mismatch.
                        unsafe { self.device.destroy_pipeline(p, None) };
                    }
                }
                self.destroy_pending_pipeline_batch(Vec::new(), layouts, set_layouts);
                return Err(Error::Vulkan(
                    "create_compute_pipelines returned mismatched pipeline count".to_owned(),
                ));
            }
            Err((partial, err)) => {
                for p in partial {
                    if p != vk::Pipeline::null() {
                        // SAFETY: Destroy any partial pipeline.
                        unsafe { self.device.destroy_pipeline(p, None) };
                    }
                }
                self.destroy_pending_pipeline_batch(Vec::new(), layouts, set_layouts);
                return Err(Error::Vulkan(format!("create_compute_pipelines: {err:?}")));
            }
        };

        drop(compile_guard);
        let mut ids = Vec::with_capacity(specs.len());
        for (((((binding_count, push_bytes, _), set_layout), layout), pipeline), &(words, ..)) in
            meta.into_iter()
                .zip(set_layouts)
                .zip(layouts)
                .zip(compiled)
                .zip(specs)
        {
            let id = PipelineId(self.pipelines.len());
            self.pipelines.push(OwnedPipeline {
                binding_count,
                push_bytes,
                set_layout,
                layout,
                pipeline,
                writable_bindings: shader_writable_bindings(words, binding_count),
            });
            ids.push(id);
        }
        Ok(ids)
    }

    /// Compiles one SPIR-V 1.6 compute shader module into a reusable pipeline handle.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on empty SPIR-V or invalid descriptor/push counts,
    /// [`Error::DeviceFault`] if faulted, or [`Error::Vulkan`] if pipeline compilation fails.
    pub fn create_compute_pipeline(
        &mut self,
        spirv_words: &[u32],
        binding_count: usize,
        push_u32_count: usize,
    ) -> Result<PipelineId, Error> {
        let mut ids =
            self.create_compute_pipelines_batch(&[(spirv_words, binding_count, push_u32_count)])?;
        ids.pop().ok_or_else(|| {
            Error::Vulkan("create_compute_pipelines_batch returned empty id list".to_owned())
        })
    }

    /// Executes one compute pipeline dispatch synchronously with bounded fence wait (`5s`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on invalid handles/extents, [`Error::DeviceFault`] if
    /// fence wait times out or reports device loss, or [`Error::Vulkan`] on driver failure.
    pub fn submit_compute(
        &mut self,
        pipeline: PipelineId,
        buffers: &[BufferId],
        push_u32s: &[u32],
        workgroups: [u32; 3],
    ) -> Result<(), Error> {
        let stage = ComputeStage {
            pipeline,
            buffers,
            push_u32s,
            workgroups,
        };
        self.submit_compute_stages(&[stage])
    }

    fn validate_span_stage(
        &self,
        pipeline: PipelineId,
        buffer_count: usize,
        push_len: usize,
        workgroups: [u32; 3],
    ) -> Result<(), Error> {
        let pipe = self
            .pipelines
            .get(pipeline.0)
            .ok_or_else(|| Error::InvalidInput("invalid pipeline handle".to_owned()))?;
        if buffer_count != pipe.binding_count {
            return Err(Error::InvalidInput(format!(
                "pipeline expects {} buffers, got {buffer_count}",
                pipe.binding_count
            )));
        }
        let push_bytes = u32::try_from(push_len)
            .ok()
            .and_then(|c| c.checked_mul(4))
            .ok_or_else(|| Error::InvalidInput("push constants overflow".to_owned()))?;
        if push_bytes != pipe.push_bytes {
            return Err(Error::InvalidInput(format!(
                "pipeline expects {} push constant bytes, got {push_bytes}",
                pipe.push_bytes
            )));
        }
        if workgroups.contains(&0) {
            return Err(Error::InvalidInput(
                "workgroup dispatch extents must be >= 1".to_owned(),
            ));
        }
        let limits = &self
            .capabilities
            .compute_limits
            .max_compute_work_group_count;
        if workgroups[0] > limits[0] || workgroups[1] > limits[1] || workgroups[2] > limits[2] {
            return Err(Error::ResourceLimit(
                "workgroup count exceeds maxComputeWorkGroupCount".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_whole_stages(&self, stages: &[ComputeStage<'_>]) -> Result<(), Error> {
        if stages.is_empty() {
            return Err(Error::InvalidInput(
                "at least one compute stage is required".to_owned(),
            ));
        }
        if stages.len() > MAX_DESCRIPTOR_SETS_PER_SUBMIT {
            return Err(Error::ResourceLimit(
                "stage count exceeds descriptor pool capacity".to_owned(),
            ));
        }
        let max_range = u64::from(self.capabilities.compute_limits.max_storage_buffer_range);
        let mut total_descriptors = 0_usize;
        for stage in stages {
            self.validate_span_stage(
                stage.pipeline,
                stage.buffers.len(),
                stage.push_u32s.len(),
                stage.workgroups,
            )?;
            total_descriptors += stage.buffers.len();
            for &buf_id in stage.buffers {
                let entry = self
                    .buffers
                    .get(buf_id.0)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        Error::InvalidInput("invalid buffer handle in stage".to_owned())
                    })?;
                if entry.size_bytes > max_range {
                    return Err(Error::ResourceLimit(format!(
                        "buffer size ({} B) exceeds maxStorageBufferRange ({max_range} B)",
                        entry.size_bytes
                    )));
                }
            }
        }
        if total_descriptors > MAX_DESCRIPTORS_PER_SUBMIT {
            return Err(Error::ResourceLimit(format!(
                "descriptor binding count ({total_descriptors}) exceeds pool capacity ({MAX_DESCRIPTORS_PER_SUBMIT})"
            )));
        }
        Ok(())
    }

    pub(crate) fn validate_buffer_spans(&self, buffers: &[BufferSpan]) -> Result<(), Error> {
        let align = self.min_storage_buffer_offset_alignment.max(1);
        let max_range = u64::from(self.capabilities.compute_limits.max_storage_buffer_range);
        for &span in buffers {
            let entry = self
                .buffers
                .get(span.buffer.0)
                .and_then(Option::as_ref)
                .ok_or_else(|| Error::InvalidInput("invalid buffer span handle".to_owned()))?;
            validate_buffer_span_limits(span, entry.size_bytes, align, max_range)?;
        }
        Ok(())
    }

    fn validate_span_stages(&self, stages: &[ComputeSpanStage<'_>]) -> Result<(), Error> {
        if stages.is_empty() {
            return Err(Error::InvalidInput(
                "at least one compute stage is required".to_owned(),
            ));
        }
        if stages.len() > MAX_DESCRIPTOR_SETS_PER_SUBMIT {
            return Err(Error::ResourceLimit(
                "stage count exceeds descriptor pool capacity".to_owned(),
            ));
        }
        let mut total_descriptors = 0_usize;
        for stage in stages {
            self.validate_span_stage(
                stage.pipeline,
                stage.buffers.len(),
                stage.push_u32s.len(),
                stage.workgroups,
            )?;
            total_descriptors += stage.buffers.len();
            self.validate_buffer_spans(stage.buffers)?;
        }
        if total_descriptors > MAX_DESCRIPTORS_PER_SUBMIT {
            return Err(Error::ResourceLimit(format!(
                "descriptor binding count ({total_descriptors}) exceeds pool capacity ({MAX_DESCRIPTORS_PER_SUBMIT})"
            )));
        }
        Ok(())
    }

    fn validate_owned_stages(
        &self,
        stages: &[OwnedComputeStage],
        enforce_single_submit_bounds: bool,
    ) -> Result<(), Error> {
        if stages.is_empty() {
            return Err(Error::InvalidInput(
                "at least one compute stage is required".to_owned(),
            ));
        }
        if enforce_single_submit_bounds && stages.len() > MAX_DESCRIPTOR_SETS_PER_SUBMIT {
            return Err(Error::ResourceLimit(
                "stage count exceeds descriptor pool capacity".to_owned(),
            ));
        }
        let mut total_descriptors = 0_usize;
        for stage in stages {
            self.validate_span_stage(
                stage.pipeline,
                stage.binding_count(),
                stage.push_u32_count(),
                stage.workgroups,
            )?;
            total_descriptors += stage.binding_count();
            self.validate_buffer_spans(stage.buffers())?;
            if stage.indirect_decode {
                let span = stage.buffers[4];
                if span != BufferSpan::whole(span.buffer)
                    || !self.buffers[span.buffer.0].as_ref().is_some_and(|buffer| {
                        buffer.indirect && buffer.size_bytes >= DECODE_PARAMETERS_BYTES
                    })
                {
                    return Err(Error::InvalidInput(
                        "invalid indirect decode buffer".to_owned(),
                    ));
                }
            }
        }
        if enforce_single_submit_bounds && total_descriptors > MAX_DESCRIPTORS_PER_SUBMIT {
            return Err(Error::ResourceLimit(format!(
                "descriptor binding count ({total_descriptors}) exceeds pool capacity ({MAX_DESCRIPTORS_PER_SUBMIT})"
            )));
        }
        Ok(())
    }

    /// Records and executes one or more whole-buffer compute stages inside one command buffer.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on malformed stages, [`Error::DeviceFault`] on timeout or
    /// `ERROR_DEVICE_LOST`, or [`Error::Vulkan`] on driver errors.
    pub fn submit_compute_stages(&mut self, stages: &[ComputeStage<'_>]) -> Result<(), Error> {
        self.ensure_healthy()?;
        self.ensure_pipelined_idle()?;
        self.validate_whole_stages(stages)?;
        self.prepare_and_submit_whole(stages)
    }

    /// Records and executes one or more span-bound compute stages inside one command buffer.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on malformed spans/stages, [`Error::DeviceFault`] on
    /// timeout or `ERROR_DEVICE_LOST`, or [`Error::Vulkan`] on driver errors.
    pub fn submit_compute_span_stages(
        &mut self,
        stages: &[ComputeSpanStage<'_>],
    ) -> Result<(), Error> {
        self.ensure_healthy()?;
        self.ensure_pipelined_idle()?;
        self.validate_span_stages(stages)?;
        self.prepare_and_submit_spans(stages)
    }

    /// Records and executes an entire [`CommandBatchRecorder`] in a single command buffer submit.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] on empty or malformed batches, [`Error::ResourceLimit`] if
    /// stage or descriptor counts exceed single-submit limits, [`Error::DeviceFault`] on timeout or
    /// `ERROR_DEVICE_LOST`, or [`Error::Vulkan`] on driver errors.
    pub fn submit_compute_batch(&mut self, batch: &CommandBatchRecorder) -> Result<(), Error> {
        self.ensure_healthy()?;
        self.ensure_pipelined_idle()?;
        self.validate_owned_stages(batch.stages(), true)?;
        self.prepare_and_submit_owned(batch.stages(), true)
    }

    /// Records and executes a [`CommandBatchRecorder`] split into chunks of at most
    /// `max_stages_per_submit` dispatches (bounded by device descriptor limits), pipelining up to
    /// `16` command buffers back-to-back on the compute queue and waiting once on the final chunk
    /// (or at pipeline window boundaries), returning the number of Vulkan queue submits executed.
    ///
    /// Validates every stage before submitting the first chunk.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if `max_stages_per_submit == 0` or any stage is malformed,
    /// [`Error::ResourceLimit`] if a stage exceeds device limits, [`Error::DeviceFault`] on timeout
    /// or `ERROR_DEVICE_LOST`, or [`Error::Vulkan`] on driver errors.
    pub fn submit_compute_batches_with_max_stages(
        &mut self,
        batch: &CommandBatchRecorder,
        max_stages_per_submit: usize,
    ) -> Result<u64, Error> {
        self.ensure_healthy()?;
        self.ensure_pipelined_idle()?;
        let res = self.submit_pipelined_batches_with_max_stages(batch, max_stages_per_submit, true);
        if res.is_err() {
            self.abort_pipelined_session();
        }
        res
    }

    pub(crate) const fn has_pending_submissions(&self) -> bool {
        self.pending_submission_count > 0
    }

    pub(crate) fn start_execution_timing(&mut self) {
        *self.execution_timings.get_mut() = Some(VulkanExecutionTimings::default());
    }

    pub(crate) const fn finish_execution_timing(&mut self) -> Option<VulkanExecutionTimings> {
        self.execution_timings.get_mut().take()
    }

    fn time_operation(
        &self,
        field: fn(&mut VulkanExecutionTimings) -> &mut Duration,
    ) -> Option<VulkanTimer<'_>> {
        self.execution_timings.get().map(|_| VulkanTimer {
            started: Instant::now(),
            timings: &self.execution_timings,
            field,
        })
    }

    pub(crate) fn ensure_pipelined_idle(&self) -> Result<(), Error> {
        self.ensure_healthy()?;
        if self.pending_submission_count > 0 {
            return Err(Error::InvalidInput(
                "previous pipelined submission session did not drain before reuse".to_owned(),
            ));
        }
        Ok(())
    }

    pub(crate) fn submit_pipelined_batches_with_max_stages(
        &mut self,
        batch: &CommandBatchRecorder,
        max_stages_per_submit: usize,
        is_final_batch: bool,
    ) -> Result<u64, Error> {
        self.ensure_healthy()?;
        let chunks = batch.split_chunks(max_stages_per_submit)?;
        if chunks.is_empty() {
            return Ok(0);
        }
        self.validate_owned_stages(batch.stages(), false)?;
        let mut submits = 0_u64;
        let last_idx = chunks.len() - 1;
        for (chunk_idx, range) in chunks.into_iter().enumerate() {
            let chunk_is_final = is_final_batch && chunk_idx == last_idx;
            self.prepare_and_submit_owned(&batch.stages()[range], chunk_is_final)?;
            submits += 1;
        }
        Ok(submits)
    }

    pub(crate) fn submit_and_record_cached_batches(
        &mut self,
        batch: &CommandBatchRecorder,
        max_stages_per_submit: usize,
        is_final_batch: bool,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Option<Vec<CachedComputeChunk>>, Error> {
        self.ensure_healthy()?;
        let chunks = batch.split_chunks(max_stages_per_submit)?;
        if chunks.is_empty() {
            return Ok(Some(Vec::new()));
        }
        self.validate_owned_stages(batch.stages(), false)?;
        // Admit the entire batch before queueing any work so callers can fall back
        // to transient descriptors without replaying an already submitted prefix.
        if !self.prepare_persistent_descriptor_sets_for_chunk(
            batch
                .stages()
                .iter()
                .map(|stage| (stage.pipeline, StageSpans::Spans(stage.buffers()))),
        )? {
            return Ok(None);
        }
        let last_idx = chunks.len() - 1;
        let mut recorded = Vec::with_capacity(chunks.len());
        let result = (|| {
            for (chunk_idx, range) in chunks.into_iter().enumerate() {
                if chunk_idx > 0 {
                    check()?;
                }
                let chunk = self.record_reusable_chunk(
                    &batch.stages()[range.clone()],
                    &self.scratch_sets[range],
                    is_final_batch && chunk_idx == last_idx,
                )?;
                let submitted = self.submit_cached_chunk(&chunk);
                recorded.push(chunk);
                submitted?;
            }
            Ok(())
        })();
        if let Err(err) = result {
            self.free_cached_chunks(recorded);
            return Err(err);
        }
        Ok(Some(recorded))
    }

    pub(crate) fn submit_cached_chunk(&mut self, chunk: &CachedComputeChunk) -> Result<(), Error> {
        self.ensure_healthy()?;
        let window_full = self.pending_submission_count + 1 >= PIPELINED_COMMAND_SLOT_COUNT;
        let attach_fence = chunk.is_final_chunk || window_full;
        self.submit_raw_command_buffer(chunk.command_buffer, attach_fence)?;
        if attach_fence {
            self.wait_for_submission_fence()?;
        }
        Ok(())
    }

    pub(crate) fn free_cached_chunks(&mut self, chunks: Vec<CachedComputeChunk>) {
        if chunks.is_empty() {
            return;
        }
        if !self.faulted && self.pending_submission_count > 0 {
            self.abort_pipelined_session();
        }
        if !self.faulted {
            let raw: Vec<vk::CommandBuffer> =
                chunks.into_iter().map(|c| c.command_buffer).collect();
            // SAFETY: Prior GPU queue submissions completed or drained above before freeing CBs.
            unsafe {
                self.device.free_command_buffers(self.command_pool, &raw);
            }
        }
    }

    pub(crate) fn finish_pipelined_session(&mut self) -> Result<(), Error> {
        if self.pending_submission_count == 0 {
            return Ok(());
        }
        self.ensure_healthy()?;
        let drain_result = (|| -> Result<(), Error> {
            let slot_idx = self.next_slot_idx;
            let cmd_buf = self.command_slots[slot_idx].command_buffer;
            // SAFETY: Command slot `slot_idx` is outside the window of pending submissions.
            if let Err(err) = unsafe {
                self.device
                    .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())
            } {
                return Err(Error::Vulkan(format!("reset_command_buffer: {err:?}")));
            }
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: Beginning drain command buffer recording.
            if let Err(err) = unsafe { self.device.begin_command_buffer(cmd_buf, &begin) } {
                return Err(Error::Vulkan(format!("begin_command_buffer: {err:?}")));
            }
            let host_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ)];
            // SAFETY: Synchronizing all prior queued compute writes for host readback before fence signal.
            unsafe {
                self.device.cmd_pipeline_barrier(
                    cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &host_barrier,
                    &[],
                    &[],
                );
            }
            // SAFETY: Ending drain command buffer before fenced queue submit.
            if let Err(err) = unsafe { self.device.end_command_buffer(cmd_buf) } {
                return Err(Error::Vulkan(format!("end_command_buffer: {err:?}")));
            }
            self.submit_command_slot(slot_idx, cmd_buf, true)?;
            self.wait_for_submission_fence()
        })();
        if drain_result.is_err() {
            fallback_wait_idle_on_drain_error(
                &mut self.faulted,
                &mut self.pending_submission_count,
                || {
                    // SAFETY: Fallback drain when fenced barrier submission failed; latch fault if wait fails.
                    unsafe { self.device.device_wait_idle() }
                },
            );
        }
        drain_result
    }

    pub(crate) fn abort_pipelined_session(&mut self) {
        if self.faulted || self.pending_submission_count == 0 {
            self.pending_submission_count = 0;
            return;
        }
        if self.finish_pipelined_session().is_err() {
            fallback_wait_idle_on_drain_error(
                &mut self.faulted,
                &mut self.pending_submission_count,
                || {
                    // SAFETY: Fallback drain when fenced barrier submission failed; latch fault if wait fails.
                    unsafe { self.device.device_wait_idle() }
                },
            );
        }
    }

    fn prepare_descriptor_sets_for_chunk<'a>(
        &mut self,
        slot_idx: usize,
        stages: impl Iterator<Item = (PipelineId, StageSpans<'a>)>,
    ) -> Result<(), Error> {
        self.collect_chunk_descriptor_misses(stages);
        if self.scratch_misses.is_empty() {
            return Ok(());
        }
        self.allocate_chunk_miss_sets(slot_idx)?;
        self.commit_allocated_miss_descriptors()
    }

    fn prepare_persistent_descriptor_sets_for_chunk<'a>(
        &mut self,
        stages: impl Iterator<Item = (PipelineId, StageSpans<'a>)>,
    ) -> Result<bool, Error> {
        self.collect_chunk_descriptor_misses(stages);
        if self.scratch_misses.is_empty() {
            return Ok(true);
        }
        let max_pers_sets = usize::try_from(PERSISTENT_MAX_SETS).unwrap_or(8192);
        let max_pers_descs = usize::try_from(PERSISTENT_MAX_DESCRIPTORS).unwrap_or(32_768);
        let avail_pers_sets = max_pers_sets.saturating_sub(self.persistent_sets_used);
        let avail_pers_descs = max_pers_descs.saturating_sub(self.persistent_descriptors_used);
        let needed_descs: usize = self.scratch_misses.iter().map(|m| m.binding_count).sum();
        if self.scratch_misses.len() > avail_pers_sets || needed_descs > avail_pers_descs {
            return Ok(false);
        }
        for miss in &self.scratch_misses {
            self.scratch_miss_layouts
                .push(self.pipelines[miss.key.pipeline.0].set_layout);
        }
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.persistent_descriptor_pool)
            .set_layouts(&self.scratch_miss_layouts);
        // SAFETY: Allocating persistent descriptor sets for reusable cached command buffers.
        let Ok(sets) = (unsafe { self.device.allocate_descriptor_sets(&alloc) }) else {
            return Ok(false);
        };
        self.scratch_allocated_sets.extend_from_slice(&sets);
        self.scratch_allocated_persistent.resize(sets.len(), true);
        self.commit_allocated_miss_descriptors()?;
        Ok(true)
    }

    fn rollback_pending_persistent_sets(&mut self) {
        let persistent_sets = select_pending_persistent_sets(
            self.faulted,
            &self.scratch_allocated_sets,
            &self.scratch_allocated_persistent,
        );
        if !persistent_sets.is_empty() {
            // SAFETY: Freeing uncommitted persistent descriptor sets allocated during a failed prep.
            let _ = unsafe {
                self.device
                    .free_descriptor_sets(self.persistent_descriptor_pool, &persistent_sets)
            };
        }
        self.scratch_allocated_sets.clear();
        self.scratch_allocated_persistent.clear();
        self.scratch_writes.clear();
        self.scratch_buffer_infos.clear();
    }

    fn commit_allocated_miss_descriptors(&mut self) -> Result<(), Error> {
        if let Err(err) = self.write_chunk_miss_descriptors() {
            self.rollback_pending_persistent_sets();
            return Err(err);
        }
        for (stage_set, &miss_idx) in self
            .scratch_sets
            .iter_mut()
            .zip(&self.scratch_stage_miss_idx)
        {
            if miss_idx != usize::MAX {
                *stage_set = self.scratch_allocated_sets[miss_idx];
            }
        }
        for (miss_idx, miss) in self.scratch_misses.iter().enumerate() {
            if self.scratch_allocated_persistent[miss_idx] {
                self.persistent_desc_cache.insert(
                    miss.key,
                    CachedDescriptorSet {
                        set: self.scratch_allocated_sets[miss_idx],
                        binding_count: miss.binding_count,
                    },
                );
                self.persistent_sets_used += 1;
                self.persistent_descriptors_used += miss.binding_count;
            }
        }
        Ok(())
    }

    fn collect_chunk_descriptor_misses<'a>(
        &mut self,
        stages: impl Iterator<Item = (PipelineId, StageSpans<'a>)>,
    ) {
        self.scratch_sets.clear();
        self.scratch_stage_miss_idx.clear();
        self.scratch_miss_lookup.clear();
        self.scratch_misses.clear();
        self.scratch_miss_layouts.clear();
        self.scratch_allocated_sets.clear();
        self.scratch_allocated_persistent.clear();
        self.scratch_buffer_infos.clear();
        self.scratch_writes.clear();

        for (pipe_id, stage_spans) in stages {
            let mut local_spans = [EMPTY_BUFFER_SPAN; MAX_STAGE_BINDINGS];
            let binding_count = match stage_spans {
                StageSpans::Ids(ids) => {
                    let count = ids.len().min(MAX_STAGE_BINDINGS);
                    for (dst, &id) in local_spans[..count].iter_mut().zip(&ids[..count]) {
                        *dst = BufferSpan::whole(id);
                    }
                    count
                }
                StageSpans::Spans(spans) => {
                    let count = spans.len().min(MAX_STAGE_BINDINGS);
                    local_spans[..count].copy_from_slice(&spans[..count]);
                    count
                }
            };
            let key = DescriptorCacheKey::from_spans(pipe_id, &local_spans[..binding_count]);
            if let Some(&cached) = self.persistent_desc_cache.get(&key) {
                self.scratch_sets.push(cached.set);
                self.scratch_stage_miss_idx.push(usize::MAX);
            } else {
                let stage_idx = self.scratch_sets.len();
                let miss_idx = *self.scratch_miss_lookup.entry(key).or_insert_with(|| {
                    let next_idx = self.scratch_misses.len();
                    self.scratch_misses.push(UniqueMissDescriptor {
                        key,
                        binding_count,
                        first_stage_idx: stage_idx,
                    });
                    next_idx
                });
                self.scratch_sets.push(vk::DescriptorSet::null());
                self.scratch_stage_miss_idx.push(miss_idx);
            }
        }
    }

    fn allocate_chunk_miss_sets(&mut self, slot_idx: usize) -> Result<(), Error> {
        let max_pers_sets = usize::try_from(PERSISTENT_MAX_SETS).unwrap_or(8192);
        let max_pers_descs = usize::try_from(PERSISTENT_MAX_DESCRIPTORS).unwrap_or(32_768);
        let avail_pers_sets = max_pers_sets.saturating_sub(self.persistent_sets_used);
        let avail_pers_descs = max_pers_descs.saturating_sub(self.persistent_descriptors_used);
        let mut pers_miss_count = 0_usize;
        let mut pers_desc_acc = 0_usize;
        for miss in &self.scratch_misses {
            if pers_miss_count + 1 > avail_pers_sets
                || pers_desc_acc + miss.binding_count > avail_pers_descs
            {
                break;
            }
            pers_miss_count += 1;
            pers_desc_acc += miss.binding_count;
        }

        if pers_miss_count > 0 {
            self.scratch_miss_layouts.clear();
            for miss in &self.scratch_misses[..pers_miss_count] {
                self.scratch_miss_layouts
                    .push(self.pipelines[miss.key.pipeline.0].set_layout);
            }
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.persistent_descriptor_pool)
                .set_layouts(&self.scratch_miss_layouts);
            // SAFETY: Allocating persistent cache miss sets from `persistent_descriptor_pool`.
            match unsafe { self.device.allocate_descriptor_sets(&alloc) } {
                Ok(sets) => {
                    self.scratch_allocated_sets.extend_from_slice(&sets);
                    self.scratch_allocated_persistent.resize(sets.len(), true);
                }
                Err(_) => {
                    pers_miss_count = 0;
                }
            }
        }

        if pers_miss_count < self.scratch_misses.len() {
            let slot = &mut self.command_slots[slot_idx];
            if slot.needs_pool_reset {
                // SAFETY: Slot pool `slot_idx` is idle after window wait; resetting all transient sets.
                if let Err(err) = unsafe {
                    self.device.reset_descriptor_pool(
                        slot.descriptor_pool,
                        vk::DescriptorPoolResetFlags::empty(),
                    )
                } {
                    self.rollback_pending_persistent_sets();
                    return Err(Error::Vulkan(format!("reset_descriptor_pool: {err:?}")));
                }
                slot.needs_pool_reset = false;
            }
            self.scratch_miss_layouts.clear();
            for miss in &self.scratch_misses[pers_miss_count..] {
                self.scratch_miss_layouts
                    .push(self.pipelines[miss.key.pipeline.0].set_layout);
            }
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(slot.descriptor_pool)
                .set_layouts(&self.scratch_miss_layouts);
            // SAFETY: Allocating remaining transient sets from slot `slot_idx`'s descriptor pool.
            let sets = match unsafe { self.device.allocate_descriptor_sets(&alloc) } {
                Ok(s) => s,
                Err(err) => {
                    self.rollback_pending_persistent_sets();
                    return Err(Error::Vulkan(format!("allocate_descriptor_sets: {err:?}")));
                }
            };
            slot.needs_pool_reset = true;
            self.scratch_allocated_sets.extend_from_slice(&sets);
            self.scratch_allocated_persistent
                .resize(self.scratch_allocated_sets.len(), false);
        }
        Ok(())
    }

    fn write_chunk_miss_descriptors(&mut self) -> Result<(), Error> {
        let total_write_infos: usize = self
            .scratch_misses
            .iter()
            .map(|miss| miss.binding_count)
            .sum();
        self.scratch_buffer_infos.reserve(total_write_infos);
        for miss in &self.scratch_misses {
            let len = miss.binding_count;
            let _ = miss.first_stage_idx;
            for span in &miss.key.spans[..len] {
                let buf = self
                    .buffers
                    .get(span.buffer.0)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| Error::InvalidInput("invalid buffer span handle".to_owned()))?;
                self.scratch_buffer_infos.push(vk::DescriptorBufferInfo {
                    buffer: buf.buffer,
                    offset: span.offset,
                    range: span.range,
                });
            }
        }

        self.scratch_writes.reserve(total_write_infos);
        let mut info_cursor = 0_usize;
        for (miss_idx, miss) in self.scratch_misses.iter().enumerate() {
            let dst_set = self.scratch_allocated_sets[miss_idx];
            for binding in 0..miss.binding_count {
                let info_ptr: *const vk::DescriptorBufferInfo =
                    &raw const self.scratch_buffer_infos[info_cursor];
                info_cursor += 1;
                self.scratch_writes.push(vk::WriteDescriptorSet {
                    dst_set,
                    dst_binding: u32::try_from(binding).unwrap_or(0),
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    p_buffer_info: info_ptr,
                    ..Default::default()
                });
            }
        }
        if !self.scratch_writes.is_empty() {
            // SAFETY: `self.scratch_buffer_infos` has already reached its final capacity and stays
            // immutable while `update_descriptor_sets` reads all batched `WriteDescriptorSet`s.
            unsafe {
                self.device
                    .update_descriptor_sets(&self.scratch_writes, &[]);
            }
        }
        self.scratch_writes.clear();
        Ok(())
    }

    fn prepare_and_submit_whole(&mut self, stages: &[ComputeStage<'_>]) -> Result<(), Error> {
        let slot_idx = self.next_slot_idx;
        self.prepare_descriptor_sets_for_chunk(
            slot_idx,
            stages
                .iter()
                .map(|s| (s.pipeline, StageSpans::Ids(s.buffers))),
        )?;
        let barrier_ranges = plan_stage_barrier_ranges(
            stages.len(),
            |idx| {
                let s = &stages[idx];
                (s.pipeline, StageSpans::Ids(s.buffers), true)
            },
            |pipeline| self.pipelines.get(pipeline.0)?.writable_bindings,
            |span| {
                let size = self.buffers.get(span.buffer.0)?.as_ref()?.size_bytes;
                resolve_barrier_span(span, size)
            },
        );
        self.record_and_submit_slot(
            slot_idx,
            stages.iter().map(|s| {
                (
                    s.pipeline,
                    s.push_u32s,
                    DispatchGrid::Direct(s.workgroups),
                    true,
                )
            }),
            &barrier_ranges,
            true,
        )
    }

    fn prepare_and_submit_spans(&mut self, stages: &[ComputeSpanStage<'_>]) -> Result<(), Error> {
        let slot_idx = self.next_slot_idx;
        self.prepare_descriptor_sets_for_chunk(
            slot_idx,
            stages
                .iter()
                .map(|s| (s.pipeline, StageSpans::Spans(s.buffers))),
        )?;
        let barrier_ranges = plan_stage_barrier_ranges(
            stages.len(),
            |idx| {
                let s = &stages[idx];
                (s.pipeline, StageSpans::Spans(s.buffers), true)
            },
            |pipeline| self.pipelines.get(pipeline.0)?.writable_bindings,
            |span| {
                let size = self.buffers.get(span.buffer.0)?.as_ref()?.size_bytes;
                resolve_barrier_span(span, size)
            },
        );
        self.record_and_submit_slot(
            slot_idx,
            stages.iter().map(|s| {
                (
                    s.pipeline,
                    s.push_u32s,
                    DispatchGrid::Direct(s.workgroups),
                    true,
                )
            }),
            &barrier_ranges,
            true,
        )
    }

    fn prepare_and_submit_owned(
        &mut self,
        stages: &[OwnedComputeStage],
        is_final_chunk: bool,
    ) -> Result<(), Error> {
        let slot_idx = self.next_slot_idx;
        self.prepare_descriptor_sets_for_chunk(
            slot_idx,
            stages
                .iter()
                .map(|s| (s.pipeline, StageSpans::Spans(s.buffers()))),
        )?;
        let barrier_ranges = plan_cached_barrier_ranges(
            stages,
            |pipeline| self.pipelines.get(pipeline.0)?.writable_bindings,
            |span| {
                let size = self.buffers.get(span.buffer.0)?.as_ref()?.size_bytes;
                resolve_barrier_span(span, size)
            },
        );
        self.record_and_submit_slot(
            slot_idx,
            stages.iter().map(|s| {
                (
                    s.pipeline,
                    s.push_u32s(),
                    DispatchGrid::Direct(s.workgroups),
                    s.barrier_before,
                )
            }),
            &barrier_ranges,
            is_final_chunk,
        )
    }

    fn record_command_buffer_stages<'a>(
        &self,
        cmd_buf: vk::CommandBuffer,
        stages: impl Iterator<Item = (PipelineId, &'a [u32], DispatchGrid, bool)>,
        descriptor_sets: &[vk::DescriptorSet],
        is_final_chunk: bool,
        usage_flags: vk::CommandBufferUsageFlags,
        barrier_ranges: &[Option<SmallBarrierRanges>],
    ) -> Result<(), Error> {
        let _timer = self.time_operation(|timings| &mut timings.command_recording);
        let begin = vk::CommandBufferBeginInfo::default().flags(usage_flags);
        // SAFETY: Beginning primary command buffer recording into `cmd_buf`.
        if let Err(err) = unsafe { self.device.begin_command_buffer(cmd_buf, &begin) } {
            return Err(Error::Vulkan(format!("begin_command_buffer: {err:?}")));
        }

        let dst_access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        let mut last_pipeline: Option<PipelineId> = None;
        for (stage_idx, ((pipe_id, push_u32s, workgroups, barrier_before), &set)) in
            stages.zip(descriptor_sets).enumerate()
        {
            if stage_idx > 0 && barrier_before {
                let memory_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(dst_access);
                let mut buffer_barriers = [vk::BufferMemoryBarrier::default(); MAX_BARRIER_RANGES];
                let mut barrier_count = 0_usize;
                if let Some(ranges) = barrier_ranges.get(stage_idx).and_then(Option::as_ref)
                    && !ranges.is_empty()
                {
                    let mut all_resolved = true;
                    for &span in ranges.as_slice() {
                        if let Some(buffer) = self
                            .buffers
                            .get(span.buffer.0)
                            .and_then(Option::as_ref)
                            .map(|entry| entry.buffer)
                        {
                            buffer_barriers[barrier_count] = vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(dst_access)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(buffer)
                                .offset(span.offset)
                                .size(span.range);
                            barrier_count += 1;
                        } else {
                            all_resolved = false;
                            break;
                        }
                    }
                    if !all_resolved {
                        barrier_count = 0;
                    }
                }
                let global = (barrier_count == 0).then_some(memory_barrier);
                // SAFETY: Inserting explicit compute-to-compute memory barrier before dependent stage.
                unsafe {
                    self.device.cmd_pipeline_barrier(
                        cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        global.as_slice(),
                        &buffer_barriers[..barrier_count],
                        &[],
                    );
                }
            }
            let bind_pipeline = last_pipeline != Some(pipe_id);
            last_pipeline = Some(pipe_id);
            self.record_stage_dispatch(
                cmd_buf,
                pipe_id,
                set,
                push_u32s,
                workgroups,
                bind_pipeline,
            )?;
        }

        let (dst_stage, dst_access) = if is_final_chunk {
            (
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ,
            )
        } else {
            (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            )
        };
        let tail_barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(dst_access)];
        // SAFETY: Synchronizing trailing shader writes for subsequent queued CB or host readback.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                dst_stage,
                vk::DependencyFlags::empty(),
                &tail_barrier,
                &[],
                &[],
            );
        }

        // SAFETY: Ending command buffer recording prior to queue submit.
        if let Err(err) = unsafe { self.device.end_command_buffer(cmd_buf) } {
            return Err(Error::Vulkan(format!("end_command_buffer: {err:?}")));
        }
        Ok(())
    }

    fn record_reusable_chunk(
        &self,
        stages: &[OwnedComputeStage],
        descriptor_sets: &[vk::DescriptorSet],
        is_final_chunk: bool,
    ) -> Result<CachedComputeChunk, Error> {
        let barrier_ranges = plan_cached_barrier_ranges(
            stages,
            |pipeline| self.pipelines.get(pipeline.0)?.writable_bindings,
            |span| {
                let size = self.buffers.get(span.buffer.0)?.as_ref()?.size_bytes;
                resolve_barrier_span(span, size)
            },
        );
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: Allocating dedicated reusable primary command buffer from `self.command_pool`.
        let cmd_buf = unsafe { self.device.allocate_command_buffers(&alloc) }
            .map_err(|err| Error::Vulkan(format!("allocate_command_buffers: {err:?}")))?[0];
        if let Err(err) = self.record_command_buffer_stages(
            cmd_buf,
            stages.iter().map(|s| {
                let grid = if s.indirect_decode {
                    DispatchGrid::Decode(s.buffers[4].buffer)
                } else {
                    DispatchGrid::Direct(s.workgroups)
                };
                (s.pipeline, s.push_u32s(), grid, s.barrier_before)
            }),
            descriptor_sets,
            is_final_chunk,
            vk::CommandBufferUsageFlags::empty(),
            &barrier_ranges,
        ) {
            let cbs = [cmd_buf];
            // SAFETY: Releasing freshly allocated command buffer after recording error.
            unsafe {
                self.device.free_command_buffers(self.command_pool, &cbs);
            }
            return Err(err);
        }
        Ok(CachedComputeChunk {
            command_buffer: cmd_buf,
            is_final_chunk,
        })
    }

    fn record_and_submit_slot<'a>(
        &mut self,
        slot_idx: usize,
        stages: impl Iterator<Item = (PipelineId, &'a [u32], DispatchGrid, bool)>,
        barrier_ranges: &[Option<SmallBarrierRanges>],
        is_final_chunk: bool,
    ) -> Result<(), Error> {
        let cmd_buf = self.command_slots[slot_idx].command_buffer;
        // SAFETY: Command slot `slot_idx` is guaranteed idle before recording.
        if let Err(err) = unsafe {
            self.device
                .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())
        } {
            return Err(Error::Vulkan(format!("reset_command_buffer: {err:?}")));
        }
        self.record_command_buffer_stages(
            cmd_buf,
            stages,
            &self.scratch_sets,
            is_final_chunk,
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            barrier_ranges,
        )?;

        let window_full = self.pending_submission_count + 1 >= PIPELINED_COMMAND_SLOT_COUNT;
        let attach_fence = is_final_chunk || window_full;
        self.submit_command_slot(slot_idx, cmd_buf, attach_fence)?;
        if attach_fence {
            self.wait_for_submission_fence()?;
        }
        Ok(())
    }

    fn record_stage_dispatch(
        &self,
        cmd_buf: vk::CommandBuffer,
        pipe_id: PipelineId,
        set: vk::DescriptorSet,
        push_u32s: &[u32],
        grid: DispatchGrid,
        bind_pipeline: bool,
    ) -> Result<(), Error> {
        let pipe = &self.pipelines[pipe_id.0];
        if bind_pipeline {
            // SAFETY: Binding compute pipeline when changed from preceding dispatch in this CB.
            unsafe {
                self.device.cmd_bind_pipeline(
                    cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipeline,
                );
            }
        }
        let bind_sets = [set];
        // SAFETY: Binding updated descriptor set to pipeline layout set 0.
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &bind_sets,
                &[],
            );
        }
        if !push_u32s.is_empty() {
            let mut push_buf = [0_u8; MAX_PUSH_BYTES];
            let byte_len = push_u32s.len() * 4;
            for (dst, &word) in push_buf[..byte_len]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(push_u32s)
            {
                *dst = word.to_le_bytes();
            }
            // SAFETY: Pushing validated push constants matching pipeline layout.
            unsafe {
                self.device.cmd_push_constants(
                    cmd_buf,
                    pipe.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push_buf[..byte_len],
                );
            }
        }
        match grid {
            DispatchGrid::Direct([x, y, z]) => {
                // SAFETY: Dispatching bounded workgroups.
                unsafe { self.device.cmd_dispatch(cmd_buf, x, y, z) };
            }
            DispatchGrid::Decode(id) => {
                let params = self.buffers[id.0].as_ref().ok_or_else(|| {
                    Error::InvalidInput("missing indirect decode buffer".to_owned())
                })?;
                // SAFETY: Owned-stage validation checks indirect usage and extent.
                // The graph validates all three counts on every upload, flushes
                // before submission, and waits for a drain before reuse. No shader
                // writes these arguments. Buffer release invalidates cached CBs.
                unsafe {
                    self.device
                        .cmd_dispatch_indirect(cmd_buf, params.buffer, DECODE_GRID_OFFSET);
                }
            }
        }
        Ok(())
    }

    fn submit_raw_command_buffer(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        attach_fence: bool,
    ) -> Result<(), Error> {
        let fence = if attach_fence {
            if self.fence_may_be_signaled {
                let fences = [self.fence];
                // SAFETY: Resetting previously signaled fence prior to attaching to queue submit.
                if let Err(err) = unsafe { self.device.reset_fences(&fences) } {
                    return Err(Error::Vulkan(format!("reset_fences: {err:?}")));
                }
                self.fence_may_be_signaled = false;
            }
            self.fence_may_be_signaled = true;
            self.fence
        } else {
            vk::Fence::null()
        };

        let cmd_bufs = [cmd_buf];
        let submits = [vk::SubmitInfo::default().command_buffers(&cmd_bufs)];
        let submitted = {
            let _timer = self.time_operation(|timings| &mut timings.queue_submit);
            // SAFETY: Submitting recorded command buffer to `compute_queue` (FIFO).
            unsafe {
                self.device
                    .queue_submit(self.compute_queue, &submits, fence)
            }
        };
        if let Err(err) = submitted {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.faulted = true;
                return Err(Error::DeviceFault(
                    "queue_submit returned ERROR_DEVICE_LOST".to_owned(),
                ));
            }
            return Err(Error::Vulkan(format!("queue_submit: {err:?}")));
        }

        self.pending_submission_count += 1;
        Ok(())
    }

    fn submit_command_slot(
        &mut self,
        slot_idx: usize,
        cmd_buf: vk::CommandBuffer,
        attach_fence: bool,
    ) -> Result<(), Error> {
        self.submit_raw_command_buffer(cmd_buf, attach_fence)?;
        self.next_slot_idx = (slot_idx + 1) % PIPELINED_COMMAND_SLOT_COUNT;
        Ok(())
    }

    fn wait_for_submission_fence(&mut self) -> Result<(), Error> {
        let fences = [self.fence];
        let wait = {
            let _timer = self.time_operation(|timings| &mut timings.fence_wait);
            // SAFETY: Waiting up to `FENCE_TIMEOUT_NS` for submitted compute work.
            unsafe { self.device.wait_for_fences(&fences, true, FENCE_TIMEOUT_NS) }
        };
        match wait {
            Ok(()) => {
                self.pending_submission_count = 0;
                // SAFETY: Fence is now signaled and no command buffer wait remains; reset cleanly.
                if let Err(err) = unsafe { self.device.reset_fences(&fences) } {
                    return Err(Error::Vulkan(format!("reset_fences: {err:?}")));
                }
                self.fence_may_be_signaled = false;
                Ok(())
            }
            Err(vk::Result::TIMEOUT) => {
                self.faulted = true;
                self.pending_submission_count = 0;
                Err(Error::DeviceFault(
                    "GPU compute submission timed out after 5s; retaining buffers until teardown"
                        .to_owned(),
                ))
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.faulted = true;
                self.pending_submission_count = 0;
                Err(Error::DeviceFault(
                    "GPU device lost while waiting on compute fence".to_owned(),
                ))
            }
            Err(err) => {
                self.faulted = true;
                self.pending_submission_count = 0;
                Err(Error::DeviceFault(format!(
                    "wait_for_fences failed ({err:?}); latching terminal fault"
                )))
            }
        }
    }
}

impl Drop for AdrenoVulkanDevice {
    fn drop(&mut self) {
        // SAFETY: Draining all GPU work before releasing pools, buffers, pipelines, and device.
        let _ = unsafe { self.device.device_wait_idle() };

        self.persistent_desc_cache.clear();
        for slot in &mut self.buffers {
            if let Some(buf) = slot.take() {
                destroy_owned_buffer(&self.device, &buf);
            }
        }
        for buf in self.uncertain_buffers.drain(..) {
            destroy_owned_buffer(&self.device, &buf);
        }
        for pipe in self.pipelines.drain(..) {
            // SAFETY: Destroying owned `vk::Pipeline`.
            unsafe { self.device.destroy_pipeline(pipe.pipeline, None) };
            // SAFETY: Destroying owned `vk::PipelineLayout`.
            unsafe { self.device.destroy_pipeline_layout(pipe.layout, None) };
            // SAFETY: Destroying owned `vk::DescriptorSetLayout`.
            unsafe {
                self.device
                    .destroy_descriptor_set_layout(pipe.set_layout, None);
            }
        }
        // SAFETY: Destroying owned pipeline cache.
        unsafe {
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
        }
        // SAFETY: Destroying owned readback fence.
        unsafe { self.device.destroy_fence(self.readback_fence, None) };
        // SAFETY: Destroying owned primary fence.
        unsafe { self.device.destroy_fence(self.fence, None) };
        // SAFETY: Destroying persistent descriptor pool.
        unsafe {
            self.device
                .destroy_descriptor_pool(self.persistent_descriptor_pool, None);
        }
        for slot in self.command_slots.drain(..) {
            // SAFETY: Destroying per-slot transient descriptor pool.
            unsafe {
                self.device
                    .destroy_descriptor_pool(slot.descriptor_pool, None);
            }
        }
        // SAFETY: Destroying owned command pool.
        unsafe { self.device.destroy_command_pool(self.command_pool, None) };
        // SAFETY: Destroying logical Vulkan device.
        unsafe { self.device.destroy_device(None) };
        // SAFETY: Destroying Vulkan instance prior to `_library` drop.
        unsafe { self.instance.destroy_instance(None) };
    }
}

fn check_forbidden_env() -> Result<(), Error> {
    for (name, _) in std::env::vars_os() {
        if let Some(name_str) = name.to_str()
            && is_forbidden_vk_env(name_str)
        {
            return Err(Error::InvalidInput(format!(
                "forbidden Vulkan loader/layer override in environment: {name_str}"
            )));
        }
    }
    Ok(())
}

fn is_forbidden_vk_env(name: &str) -> bool {
    FORBIDDEN_VK_ENV_PREFIXES
        .iter()
        .any(|forbidden| name.eq_ignore_ascii_case(forbidden))
}

#[cfg(windows)]
fn destroy_device_and_instance_on_error(
    device: &ash::Device,
    instance: &ash::Instance,
    msg: String,
) -> Error {
    // SAFETY: Rollback cleanup on partially initialized device.
    unsafe { device.destroy_device(None) };
    // SAFETY: Rollback cleanup on instance.
    unsafe { instance.destroy_instance(None) };
    Error::Vulkan(msg)
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    preference: BufferMemoryPreference,
) -> Option<(u32, bool)> {
    let dev_cached = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::HOST_CACHED;
    let host_coh_cached = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::HOST_CACHED;
    let dev_host_cached = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_CACHED;
    let host_cached = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED;
    let preferred = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let fallback = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let host_any = vk::MemoryPropertyFlags::HOST_VISIBLE;

    let targets: &[vk::MemoryPropertyFlags] = match preference {
        BufferMemoryPreference::DeviceDefault => &[preferred, fallback, host_any],
        BufferMemoryPreference::HostCachedReadback => &[
            dev_cached,
            host_coh_cached,
            dev_host_cached,
            host_cached,
            preferred,
            fallback,
            host_any,
        ],
    };

    let mem_type_count = usize::try_from(props.memory_type_count).unwrap_or(0);
    for &target in targets {
        for (idx, mem_type) in props.memory_types.iter().enumerate().take(mem_type_count) {
            let idx_u32 = u32::try_from(idx).unwrap_or(0);
            let type_bit = 1_u32.checked_shl(idx_u32)?;
            let flags = mem_type.property_flags;
            if (type_filter & type_bit) != 0 && flags.contains(target) {
                return Some((
                    idx_u32,
                    flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                ));
            }
        }
    }
    None
}

#[cfg(windows)]
fn cstr_to_string_lossy(raw: &[std::ffi::c_char]) -> Result<String, Error> {
    // SAFETY: Physical device fixed-size char arrays are NUL-terminated ASCII/UTF-8 by spec; slice bounds match `raw`.
    let bytes: &[u8] = unsafe { slice::from_raw_parts(raw.as_ptr().cast::<u8>(), raw.len()) };
    let text = CStr::from_bytes_until_nul(bytes)
        .map_err(|_| Error::Vulkan("unterminated Vulkan string".to_owned()))?
        .to_str()
        .map_err(|_| Error::Vulkan("non-UTF8 Vulkan string".to_owned()))?;
    if text.chars().any(char::is_control) {
        return Err(Error::Vulkan(
            "Vulkan string contained control characters".to_owned(),
        ));
    }
    Ok(text.to_owned())
}

const fn compute_non_coherent_range(
    byte_offset: u64,
    byte_len: u64,
    allocation_size: u64,
    atom_size: u64,
) -> (u64, u64) {
    let atom = if atom_size > 1 { atom_size } else { 1 };
    let aligned_start = (byte_offset / atom) * atom;
    let raw_end = byte_offset.saturating_add(byte_len);
    let aligned_end = match raw_end.checked_add(atom - 1) {
        Some(v) => (v / atom) * atom,
        None => allocation_size,
    };
    let size = if aligned_end >= allocation_size {
        vk::WHOLE_SIZE
    } else {
        aligned_end - aligned_start
    };
    (aligned_start, size)
}

#[cfg(windows)]
type SelectedAdapter = (
    vk::PhysicalDevice,
    u32,
    VulkanDeviceCapabilities,
    [u8; vk::UUID_SIZE],
    vk::PhysicalDeviceMemoryProperties,
    u64,
    u64,
);

#[cfg(any(windows, test))]
fn is_adreno_6xx_device_name(name: &str) -> bool {
    name.contains("Adreno (TM) 6") || name.contains("Adreno(TM) 6") || name.contains("Adreno 6")
}

#[cfg(any(windows, test))]
const fn effective_integer_dot_product(is_adreno_6xx: bool, reported: bool) -> bool {
    reported && !is_adreno_6xx
}

#[cfg(windows)]
fn select_native_adreno(
    entry: &ash::Entry,
    instance: &ash::Instance,
    devices: &[vk::PhysicalDevice],
) -> Option<SelectedAdapter> {
    for &phys in devices {
        if let Some(selected) = inspect_adreno_candidate(entry, instance, phys) {
            return Some(selected);
        }
    }
    None
}

#[cfg(windows)]
#[expect(
    clippy::too_many_lines,
    reason = "Queries Vulkan 1.3 core properties, subgroup size control, dot-product acceleration, cooperative matrices, and memory heaps."
)]
fn inspect_adreno_candidate(
    entry: &ash::Entry,
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
) -> Option<SelectedAdapter> {
    // SAFETY: Querying physical device extensions on enumerated handle.
    let exts = (unsafe { instance.enumerate_device_extension_properties(phys) }).ok()?;
    let mut ext_set = BTreeSet::new();
    for ext in exts {
        if let Ok(name) = cstr_to_string_lossy(&ext.extension_name) {
            ext_set.insert(name);
        }
    }
    if ext_set.contains("VK_MSFT_layered_driver") {
        return None;
    }

    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut subgroup_size_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut sdot_props = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let mut coop_props = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut subgroup)
        .push_next(&mut subgroup_size_ctrl_props)
        .push_next(&mut sdot_props);
    if ext_set.contains("VK_KHR_cooperative_matrix") {
        props2 = props2.push_next(&mut coop_props);
    }
    // SAFETY: Querying physical device properties2 chain.
    unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
    let props = props2.properties;

    if props.vendor_id != QUALCOMM_VENDOR_ID
        || props.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU
        || props.api_version < vk::API_VERSION_1_3
    {
        return None;
    }
    let device_name = cstr_to_string_lossy(&props.device_name).ok()?;
    if device_name.contains("Microsoft") || device_name.contains("Direct3D12") {
        return None;
    }

    // SAFETY: Querying queue families on selected physical device.
    let queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };
    let compute_family = queues
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.queue_count > 0)
        .and_then(|idx| u32::try_from(idx).ok())?;

    let mut f16_feats = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut sdot_feats = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    let mut subgroup_size_ctrl_feats = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut vmm_feats = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
    let mut storage16_feats = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut coop_feats = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut feats2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f16_feats)
        .push_next(&mut sdot_feats)
        .push_next(&mut subgroup_size_ctrl_feats)
        .push_next(&mut vmm_feats)
        .push_next(&mut storage16_feats);
    if ext_set.contains("VK_KHR_cooperative_matrix") {
        feats2 = feats2.push_next(&mut coop_feats);
    }
    // SAFETY: Querying physical device features2 chain.
    unsafe { instance.get_physical_device_features2(phys, &mut feats2) };

    let wave64_subgroup_shuffle = subgroup
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::SHUFFLE)
        && subgroup_size_ctrl_feats.subgroup_size_control == vk::TRUE
        && subgroup_size_ctrl_props
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup_size_ctrl_props.min_subgroup_size <= 64
        && subgroup_size_ctrl_props.max_subgroup_size >= 64;

    let coop_shapes = if ext_set.contains("VK_KHR_cooperative_matrix")
        && coop_feats.cooperative_matrix == vk::TRUE
        && coop_props
            .cooperative_matrix_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && vmm_feats.vulkan_memory_model == vk::TRUE
        && storage16_feats.storage_buffer16_bit_access == vk::TRUE
        && f16_feats.shader_float16 == vk::TRUE
    {
        query_coop_mat_shapes(entry, instance, phys)
    } else {
        Vec::new()
    };

    let (mem_properties, memory_heaps) = query_memory_heaps(instance, phys, &ext_set);
    let is_adreno_6xx = is_adreno_6xx_device_name(&device_name);
    let integer_dot_product = effective_integer_dot_product(
        is_adreno_6xx,
        sdot_feats.shader_integer_dot_product == vk::TRUE,
    );
    let integer_dot_4x8_packed_signed_accelerated = effective_integer_dot_product(
        is_adreno_6xx,
        sdot_props.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE,
    );
    let family = AdrenoFamily::from_device_name(&device_name);
    let mut caps = VulkanDeviceCapabilities {
        device_name,
        family,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        driver_version: props.driver_version,
        api_version: props.api_version,
        subgroup_size: subgroup.subgroup_size,
        wave64_subgroup_shuffle,
        shader_float16: f16_feats.shader_float16 == vk::TRUE,
        shader_integer_dot_product: integer_dot_product,
        integer_dot_4x8_packed_signed_accelerated,
        cooperative_matrix_shapes: coop_shapes,
        qcom_cooperative_matrix_conversion: ext_set
            .contains("VK_QCOM_cooperative_matrix_conversion"),
        compute_limits: VulkanComputeLimits {
            max_compute_shared_memory_size: props.limits.max_compute_shared_memory_size,
            max_compute_work_group_count: props.limits.max_compute_work_group_count,
            max_compute_work_group_invocations: props.limits.max_compute_work_group_invocations,
            max_compute_work_group_size: props.limits.max_compute_work_group_size,
            max_storage_buffer_range: props.limits.max_storage_buffer_range,
            max_push_constants_size: props.limits.max_push_constants_size,
        },
        memory_heaps,
        identity_sha256: String::new(),
    };
    caps.recompute_identity_sha256().ok()?;
    Some((
        phys,
        compute_family,
        caps,
        props.pipeline_cache_uuid,
        mem_properties,
        props.limits.min_storage_buffer_offset_alignment.max(1),
        props.limits.non_coherent_atom_size.max(1),
    ))
}

#[cfg(windows)]
fn query_memory_heaps(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    ext_set: &BTreeSet<String>,
) -> (vk::PhysicalDeviceMemoryProperties, Vec<MemoryHeapBudget>) {
    let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let has_budget = ext_set.contains("VK_EXT_memory_budget");
    let mut mem_props2 = vk::PhysicalDeviceMemoryProperties2::default();
    if has_budget {
        mem_props2 = mem_props2.push_next(&mut budget_props);
    }
    // SAFETY: Querying memory properties2 chain.
    unsafe { instance.get_physical_device_memory_properties2(phys, &mut mem_props2) };
    let mem_properties = mem_props2.memory_properties;

    let heap_count = usize::try_from(mem_properties.memory_heap_count).unwrap_or(0);
    let mut memory_heaps = Vec::with_capacity(heap_count);
    for (heap_index, heap) in mem_properties
        .memory_heaps
        .iter()
        .enumerate()
        .take(heap_count)
    {
        let (budget_bytes, usage_bytes) = if has_budget {
            (
                budget_props.heap_budget[heap_index],
                budget_props.heap_usage[heap_index],
            )
        } else {
            (heap.size, 0)
        };
        memory_heaps.push(MemoryHeapBudget {
            heap_index,
            size_bytes: heap.size,
            budget_bytes,
            usage_bytes,
            device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
        });
    }
    (mem_properties, memory_heaps)
}

#[cfg(windows)]
fn component_type_name(ty: vk::ComponentTypeKHR) -> String {
    match ty {
        vk::ComponentTypeKHR::FLOAT16 => "f16".to_owned(),
        vk::ComponentTypeKHR::FLOAT32 => "f32".to_owned(),
        vk::ComponentTypeKHR::FLOAT64 => "f64".to_owned(),
        vk::ComponentTypeKHR::SINT8 => "i8".to_owned(),
        vk::ComponentTypeKHR::SINT16 => "i16".to_owned(),
        vk::ComponentTypeKHR::SINT32 => "i32".to_owned(),
        vk::ComponentTypeKHR::UINT8 => "u8".to_owned(),
        vk::ComponentTypeKHR::UINT16 => "u16".to_owned(),
        vk::ComponentTypeKHR::UINT32 => "u32".to_owned(),
        other => format!("raw({})", other.as_raw()),
    }
}

#[cfg(windows)]
fn query_coop_mat_shapes(
    entry: &ash::Entry,
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
) -> Vec<CoopMatShape> {
    let loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: Querying supported `VK_KHR_cooperative_matrix` properties on physical device.
    let Ok(list) = (unsafe { loader.get_physical_device_cooperative_matrix_properties(phys) })
    else {
        return Vec::new();
    };
    list.into_iter()
        .take(64)
        .map(|item| CoopMatShape {
            m_size: item.m_size,
            n_size: item.n_size,
            k_size: item.k_size,
            a_type: component_type_name(item.a_type),
            b_type: component_type_name(item.b_type),
            c_type: component_type_name(item.c_type),
            result_type: component_type_name(item.result_type),
            scope: u32::try_from(item.scope.as_raw()).unwrap_or(0),
            saturating_accumulation: item.saturating_accumulation == vk::TRUE,
        })
        .collect()
}

#[cfg(windows)]
fn create_compute_device(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    queue_family: u32,
    caps: &VulkanDeviceCapabilities,
) -> Result<(ash::Device, EnabledDeviceFeatures), Error> {
    let priorities = [1.0_f32];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&priorities)];

    let enable_sdot = caps.shader_integer_dot_product;
    let enable_subgroup_ctrl = caps.wave64_subgroup_shuffle;
    let enable_coopmat = caps.preferred_fp16_coopmat_shape().is_some()
        && caps.shader_float16
        && caps.wave64_subgroup_shuffle;
    let coopmat_ext_name = ash::khr::cooperative_matrix::NAME.as_ptr();
    let enabled_extensions = [coopmat_ext_name];
    let mut sdot_feats = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
        .shader_integer_dot_product(enable_sdot);
    let mut subgroup_ctrl_feats =
        vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
    let mut coop_feats =
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let mut vmm_feats =
        vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true);
    let mut f16_feats = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
    let mut storage16_feats =
        vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);

    let mut create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
    if enable_sdot {
        create_info = create_info.push_next(&mut sdot_feats);
    }
    if enable_subgroup_ctrl {
        create_info = create_info.push_next(&mut subgroup_ctrl_feats);
    }
    if enable_coopmat {
        create_info = create_info
            .enabled_extension_names(&enabled_extensions)
            .push_next(&mut coop_feats)
            .push_next(&mut vmm_feats)
            .push_next(&mut f16_feats)
            .push_next(&mut storage16_feats);
    }

    // SAFETY: `create_info`, extension name slices, and enabled feature structs remain live across `create_device`.
    let device = unsafe { instance.create_device(phys, &create_info, None) }
        .map_err(|err| Error::Vulkan(format!("vkCreateDevice failed: {err:?}")))?;
    Ok((
        device,
        EnabledDeviceFeatures {
            sdot_enabled: enable_sdot,
            coopmat_enabled: enable_coopmat,
            vulkan_memory_model_enabled: enable_coopmat,
            shader_float16_enabled: enable_coopmat,
            storage_buffer_16bit_enabled: enable_coopmat,
        },
    ))
}

fn spirv_has_capability(words: &[u32], target_cap: spirv::Capability) -> bool {
    let mut offset = 5_usize;
    while offset < words.len() {
        let header = words[offset];
        let wc = usize::try_from(header >> 16).unwrap_or(0);
        let op = spirv::Op::from_u32(header & 0xFFFF);
        if wc == 0 || offset + wc > words.len() || op != Some(spirv::Op::Capability) {
            break;
        }
        if words
            .get(offset + 1)
            .copied()
            .and_then(spirv::Capability::from_u32)
            == Some(target_cap)
        {
            return true;
        }
        offset += wc;
    }
    false
}

fn spirv_requires_subgroup_size_64(words: &[u32]) -> bool {
    spirv_has_capability(words, spirv::Capability::GroupNonUniformShuffle)
        || spirv_has_capability(words, spirv::Capability::CooperativeMatrixKHR)
}

#[derive(Default)]
struct ShaderDeclaration {
    set: Option<u32>,
    binding: Option<u32>,
    pointee: Option<u32>,
    block: bool,
    sole_member: bool,
    nonwritable_member: bool,
}

/// Recognize the simple logical storage-buffer interface emitted by Prism.
/// An unfamiliar interface retains the global barrier. A missing `NonWritable`
/// declaration is conservatively treated as a possible write.
fn shader_writable_bindings(words: &[u32], binding_count: usize) -> Option<u16> {
    use spirv::{AddressingModel, Decoration, Op, StorageClass};

    if !(1..=MAX_STAGE_BINDINGS).contains(&binding_count) {
        return None;
    }
    let mut declarations = HashMap::<u32, ShaderDeclaration>::new();
    let mut instructions = words.get(5..)?;
    let mut logical_addressing = false;
    let mut seen_bindings = 0_u16;
    let mut writable_bindings = 0_u16;
    while let Some(&header) = instructions.first() {
        let width = usize::try_from(header >> 16).ok()?.checked_sub(1)?;
        let (args, rest) = instructions.get(1..)?.split_at_checked(width)?;
        instructions = rest;
        match (Op::from_u32(header & 0xffff)?, args) {
            (Op::MemoryModel, [addressing, _]) => {
                if logical_addressing
                    || AddressingModel::from_u32(*addressing) != Some(AddressingModel::Logical)
                {
                    return None;
                }
                logical_addressing = true;
            }
            (Op::Decorate, [id, decoration, value]) => {
                let slot = match Decoration::from_u32(*decoration) {
                    Some(Decoration::Binding) => &mut declarations.entry(*id).or_default().binding,
                    Some(Decoration::DescriptorSet) => {
                        &mut declarations.entry(*id).or_default().set
                    }
                    _ => continue,
                };
                if slot.replace(*value).is_some() {
                    return None;
                }
            }
            (Op::Decorate, [id, decoration])
                if Decoration::from_u32(*decoration) == Some(Decoration::Block) =>
            {
                declarations.entry(*id).or_default().block = true;
            }
            (Op::MemberDecorate, [id, 0, decoration])
                if Decoration::from_u32(*decoration) == Some(Decoration::NonWritable) =>
            {
                declarations.entry(*id).or_default().nonwritable_member = true;
            }
            (Op::TypeStruct, [id, _]) => declarations.entry(*id).or_default().sole_member = true,
            (Op::TypePointer, [id, storage, pointee])
                if StorageClass::from_u32(*storage) == Some(StorageClass::StorageBuffer) =>
            {
                declarations.entry(*id).or_default().pointee = Some(*pointee);
            }
            (Op::Variable, [pointer, id, storage])
                if StorageClass::from_u32(*storage) == Some(StorageClass::StorageBuffer) =>
            {
                let decl = declarations.get(id)?;
                let index = usize::try_from(decl.binding?).ok()?;
                let block = declarations.get(&declarations.get(pointer)?.pointee?)?;
                if decl.set != Some(0)
                    || index >= binding_count
                    || !block.block
                    || !block.sole_member
                {
                    return None;
                }
                let bit = 1_u16 << index;
                if seen_bindings & bit != 0 {
                    return None;
                }
                seen_bindings |= bit;
                if !block.nonwritable_member {
                    writable_bindings |= bit;
                }
            }
            (Op::Variable, [_, _, storage, ..])
                if matches!(
                    StorageClass::from_u32(*storage)?,
                    StorageClass::Input
                        | StorageClass::Workgroup
                        | StorageClass::Private
                        | StorageClass::PushConstant
                ) => {}
            (
                Op::Variable | Op::DecorationGroup | Op::GroupDecorate | Op::GroupMemberDecorate,
                _,
            ) => return None,
            (Op::Function, _) => {
                return (logical_addressing && seen_bindings == (1_u16 << binding_count) - 1)
                    .then_some(writable_bindings);
            }
            _ => {}
        }
    }
    None
}

fn resolve_barrier_span(span: BufferSpan, backing_size: u64) -> Option<BufferSpan> {
    let available = backing_size.checked_sub(span.offset)?;
    let range = if span.range == vk::WHOLE_SIZE {
        available
    } else {
        span.range
    };
    (range > 0 && range <= available).then_some(BufferSpan { range, ..span })
}

fn merge_barrier_spans(left: BufferSpan, right: BufferSpan) -> BufferSpan {
    debug_assert_eq!(left.buffer, right.buffer);
    let offset = left.offset.min(right.offset);
    let end = (left.offset + left.range).max(right.offset + right.range);
    BufferSpan {
        offset,
        range: end - offset,
        ..left
    }
}

fn intersect_barrier_spans(left: BufferSpan, right: BufferSpan) -> Option<BufferSpan> {
    let offset = left.offset.max(right.offset);
    let end = (left.offset + left.range).min(right.offset + right.range);
    (left.buffer == right.buffer && offset < end).then(|| BufferSpan {
        offset,
        range: end - offset,
        ..left
    })
}

fn group_barrier_ranges<'a>(
    start_idx: usize,
    end_idx: usize,
    stage_at: &impl Fn(usize) -> (PipelineId, StageSpans<'a>, bool),
    pending_writes: &[BufferSpan],
    writes_mask: &impl Fn(PipelineId) -> Option<u16>,
    resolve: &impl Fn(BufferSpan) -> Option<BufferSpan>,
) -> Option<SmallBarrierRanges> {
    let mut result = SmallBarrierRanges::empty();
    for idx in start_idx..end_idx {
        let (pipeline, bindings, _) = stage_at(idx);
        writes_mask(pipeline)?;
        for binding_idx in 0..bindings.len() {
            let binding = resolve(bindings.get(binding_idx)?)?;
            for &write in pending_writes {
                if let Some(overlap) = intersect_barrier_spans(write, binding)
                    && !result.push_or_merge(overlap)
                {
                    // Exceeded multi-buffer barrier cap; fall back to global barrier.
                    return None;
                }
            }
        }
    }
    (!result.is_empty()).then_some(result)
}

fn track_stage_writes(
    pipeline: PipelineId,
    bindings: StageSpans<'_>,
    pending: &mut Vec<BufferSpan>,
    writes_mask: &impl Fn(PipelineId) -> Option<u16>,
    resolve: &impl Fn(BufferSpan) -> Option<BufferSpan>,
) -> Option<()> {
    let mask = writes_mask(pipeline)?;
    for index in 0..bindings.len() {
        if mask & (1_u16 << index) == 0 {
            continue;
        }
        let span = resolve(bindings.get(index)?)?;
        if let Some(previous) = pending
            .iter_mut()
            .find(|previous| previous.buffer == span.buffer)
        {
            *previous = merge_barrier_spans(*previous, span);
        } else if pending.len() == MAX_TRACKED_WRITE_RANGES {
            return None;
        } else {
            pending.push(span);
        }
    }
    Some(())
}

fn plan_stage_barrier_ranges<'a>(
    stage_count: usize,
    stage_at: impl Fn(usize) -> (PipelineId, StageSpans<'a>, bool),
    writes_mask: impl Fn(PipelineId) -> Option<u16>,
    resolve: impl Fn(BufferSpan) -> Option<BufferSpan>,
) -> Vec<Option<SmallBarrierRanges>> {
    let mut barriers = vec![None; stage_count];
    let mut pending = Vec::with_capacity(MAX_TRACKED_WRITE_RANGES);
    let mut complete = true;
    for (index, slot) in barriers.iter_mut().enumerate().take(stage_count) {
        let (pipeline, bindings, barrier_before) = stage_at(index);
        if index > 0 && barrier_before {
            if complete && !pending.is_empty() {
                // A barrier also orders subsequent siblings without their own barrier.
                let mut end_idx = index + 1;
                while end_idx < stage_count && !stage_at(end_idx).2 {
                    end_idx += 1;
                }
                *slot = group_barrier_ranges(
                    index,
                    end_idx,
                    &stage_at,
                    &pending,
                    &writes_mask,
                    &resolve,
                );
            }
            if slot.is_none() {
                // A global compute barrier provides visibility to every later shader
                // read or write. A scoped barrier does not clear the rest of the prefix.
                pending.clear();
                complete = true;
            }
        }
        if complete {
            complete = track_stage_writes(pipeline, bindings, &mut pending, &writes_mask, &resolve)
                .is_some();
        }
    }
    barriers
}

fn plan_cached_barrier_ranges(
    stages: &[OwnedComputeStage],
    writes_mask: impl Fn(PipelineId) -> Option<u16>,
    resolve: impl Fn(BufferSpan) -> Option<BufferSpan>,
) -> Vec<Option<SmallBarrierRanges>> {
    plan_stage_barrier_ranges(
        stages.len(),
        |index| {
            let stage = &stages[index];
            (
                stage.pipeline,
                StageSpans::Spans(stage.buffers()),
                stage.barrier_before,
            )
        },
        writes_mask,
        resolve,
    )
}

fn validate_spirv_device_capabilities(
    spirv_words: &[u32],
    enabled: EnabledDeviceFeatures,
    wave64_subgroup_shuffle: bool,
) -> Result<bool, Error> {
    if (spirv_has_capability(spirv_words, spirv::Capability::CooperativeMatrixKHR)
        && !enabled.coopmat_enabled)
        || (spirv_has_capability(spirv_words, spirv::Capability::VulkanMemoryModel)
            && !enabled.vulkan_memory_model_enabled)
        || (spirv_has_capability(spirv_words, spirv::Capability::Float16)
            && !enabled.shader_float16_enabled)
        || (spirv_has_capability(spirv_words, spirv::Capability::StorageBuffer16BitAccess)
            && !enabled.storage_buffer_16bit_enabled)
    {
        return Err(Error::Unsupported);
    }

    let uses_subgroup_size_64 = spirv_requires_subgroup_size_64(spirv_words);
    if uses_subgroup_size_64 && !wave64_subgroup_shuffle {
        return Err(Error::Unsupported);
    }
    Ok(uses_subgroup_size_64)
}

fn validate_buffer_span_limits(
    span: BufferSpan,
    backing_size: u64,
    align: u64,
    max_storage_buffer_range: u64,
) -> Result<(), Error> {
    if !span.offset.is_multiple_of(align) {
        return Err(Error::InvalidInput(
            "unaligned buffer span offset".to_owned(),
        ));
    }
    let bound_range = if span.range == vk::WHOLE_SIZE {
        if span.offset >= backing_size {
            return Err(Error::InvalidInput(
                "buffer span offset exceeds backing buffer size".to_owned(),
            ));
        }
        backing_size - span.offset
    } else {
        let end = span
            .offset
            .checked_add(span.range)
            .ok_or_else(|| Error::InvalidInput("buffer span overflow".to_owned()))?;
        if span.range == 0 || end > backing_size {
            return Err(Error::InvalidInput(
                "buffer span exceeds backing buffer size".to_owned(),
            ));
        }
        span.range
    };
    if bound_range > max_storage_buffer_range {
        return Err(Error::ResourceLimit(format!(
            "buffer span range ({bound_range} B) exceeds maxStorageBufferRange ({max_storage_buffer_range} B)"
        )));
    }
    Ok(())
}

fn select_pending_persistent_sets(
    faulted: bool,
    allocated_sets: &[vk::DescriptorSet],
    persistent_flags: &[bool],
) -> Vec<vk::DescriptorSet> {
    if faulted {
        return Vec::new();
    }
    allocated_sets
        .iter()
        .zip(persistent_flags)
        .filter_map(|(&set, &is_persistent)| is_persistent.then_some(set))
        .collect()
}

fn fallback_wait_idle_on_drain_error(
    faulted: &mut bool,
    pending_submission_count: &mut usize,
    wait_idle: impl FnOnce() -> Result<(), vk::Result>,
) {
    if !*faulted && *pending_submission_count > 0 {
        if wait_idle().is_err() {
            *faulted = true;
        }
        *pending_submission_count = 0;
    }
}

fn append_mapped_f32(dst: &mut Vec<f32>, src: &[[u8; 4]]) {
    let len = dst.len() + src.len();
    let spare = &mut dst.spare_capacity_mut()[..src.len()];
    #[cfg(target_endian = "little")]
    // SAFETY: Both slices cover exactly the same byte count. The source is
    // mapped GPU memory and the destination is independent vector storage.
    // All four-byte bit patterns represent valid f32 values.
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.as_ptr().cast::<u8>(),
            spare.as_mut_ptr().cast::<u8>(),
            size_of_val(src),
        );
    }
    #[cfg(not(target_endian = "little"))]
    for (slot, &bytes) in spare.iter_mut().zip(src) {
        slot.write(f32::from_le_bytes(bytes));
    }
    // SAFETY: The copy or conversion initialized the entire appended range.
    unsafe { dst.set_len(len) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_barrier_binding_access_requires_a_complete_storage_interface() {
        let words = crate::spirv::dot_f32_scalar();
        assert_eq!(shader_writable_bindings(&words, 3), Some(0b100));
        assert_eq!(shader_writable_bindings(&words, 4), None);
        let mut foreign_set = words;
        let mut cursor = 5;
        while cursor < foreign_set.len() {
            let header = foreign_set[cursor];
            let width = usize::try_from(header >> 16).unwrap_or(0);
            assert!(width > 0);
            if spirv::Op::from_u32(header & 0xffff) == Some(spirv::Op::Decorate)
                && width == 4
                && spirv::Decoration::from_u32(foreign_set[cursor + 2])
                    == Some(spirv::Decoration::DescriptorSet)
            {
                foreign_set[cursor + 3] = 1;
                break;
            }
            cursor += width;
        }
        assert_eq!(shader_writable_bindings(&foreign_set, 3), None);
    }

    fn spans_of(r: Option<&SmallBarrierRanges>) -> Option<&[BufferSpan]> {
        r.map(SmallBarrierRanges::as_slice)
    }

    #[test]
    fn cached_barrier_ranges_include_siblings_and_keep_earlier_writes() {
        let span = |id, offset, range| BufferSpan {
            buffer: BufferId(id),
            offset,
            range,
        };
        let stage = |pipeline, spans: &[BufferSpan], barrier| {
            OwnedComputeStage::new(PipelineId(pipeline), spans, &[], [1, 1, 1], barrier)
        };
        let plan = |stages: &[OwnedComputeStage]| {
            plan_cached_barrier_ranges(
                stages,
                |p| [Some(0b11), Some(0), Some(1), None][p.0],
                |s| resolve_barrier_span(s, 128),
            )
        };
        let producer = stage(0, &[span(0, 16, 48), span(1, 32, vk::WHOLE_SIZE)], true);
        let first_reader = stage(1, &[span(0, 32, 16)], true);
        let same_buffer_sibling = stage(1, &[span(0, 56, 16)], false);
        let later_writer = stage(2, &[span(1, 48, 32)], true);
        let planned = plan(&[producer, first_reader, same_buffer_sibling, later_writer]);
        assert_eq!(spans_of(planned[0].as_ref()), None);
        assert_eq!(spans_of(planned[1].as_ref()), Some(&[span(0, 32, 32)][..]));
        assert_eq!(spans_of(planned[2].as_ref()), None);
        assert_eq!(spans_of(planned[3].as_ref()), Some(&[span(1, 48, 32)][..]));

        // Two distinct overlapping buffers now emit a scoped multi-buffer barrier instead of
        // collapsing to a global memory barrier.
        let other_buffer_sibling = stage(1, &[span(1, 56, 16)], false);
        let multi = plan(&[producer, first_reader, other_buffer_sibling, later_writer]);
        assert_eq!(spans_of(multi[0].as_ref()), None);
        assert_eq!(
            spans_of(multi[1].as_ref()),
            Some(&[span(0, 32, 16), span(1, 56, 16)][..])
        );
        assert_eq!(spans_of(multi[2].as_ref()), None);
        assert_eq!(spans_of(multi[3].as_ref()), Some(&[span(1, 48, 32)][..]));

        // An unknown pipeline sibling still conservatively falls back to a global barrier.
        let unknown_sibling = stage(3, &[span(0, 48, 16)], false);
        let unknown_plan = plan(&[producer, first_reader, unknown_sibling, later_writer]);
        assert_eq!(unknown_plan, [None; 4]);

        // Disjoint adjacent spans do not overlap and collapse pending writes cleanly.
        let touching = stage(1, &[span(0, 64, 64)], true);
        assert_eq!(plan(&[producer, touching]), [None; 2]);
    }

    #[test]
    fn multi_buffer_barriers_scope_add_rms_norm_gdn_step_and_attn_flash() {
        let span = |id, offset, range| BufferSpan {
            buffer: BufferId(id),
            offset,
            range,
        };
        let stage = |pipeline, spans: &[BufferSpan], barrier| {
            OwnedComputeStage::new(PipelineId(pipeline), spans, &[], [1, 1, 1], barrier)
        };

        // Pipelines:
        // 0: add_rms_norm -> writes bindings 0 (residual) and 2 (norm_out)
        // 1: consumer reading bindings 0 and 1 (read-only)
        // 2: gdn_step -> writes bindings 0 (conv_state), 1 (matrix_state), 2 (out)
        // 3: consumer reading 3 bindings (read-only)
        // 4: attn_flash split-K -> writes bindings 0 (k_cache), 1 (v_cache), 2 (partial_out), 3 (partial_lse)
        // 5: consumer reading 4 bindings (read-only)
        // 6: producer writing 9 buffers -> overflows MAX_BARRIER_RANGES (8) -> global barrier
        // 7: reader of 9 buffers
        let writes = |p: PipelineId| match p.0 {
            0 => Some(0b101),
            1 | 3 | 5 | 7 => Some(0),
            2 => Some(0b111),
            4 => Some(0b1111),
            6 => Some((1_u16 << 9) - 1),
            _ => None,
        };
        let resolve = |s: BufferSpan| resolve_barrier_span(s, 4096);

        // 1. add_rms_norm -> consumer reads residual (0) and norm_out (2)
        let rms_seq = [
            stage(
                0,
                &[span(0, 0, 512), span(1, 0, 512), span(2, 0, 512)],
                false,
            ),
            stage(1, &[span(0, 0, 512), span(2, 0, 512)], true),
        ];
        let rms_plan = plan_cached_barrier_ranges(&rms_seq, writes, resolve);
        assert_eq!(spans_of(rms_plan[0].as_ref()), None);
        assert_eq!(
            spans_of(rms_plan[1].as_ref()),
            Some(&[span(0, 0, 512), span(2, 0, 512)][..])
        );

        // 2. gdn_step -> consumer reads conv_state (10), matrix_state (11), out (12)
        let gdn_seq = [
            stage(
                2,
                &[span(10, 0, 256), span(11, 0, 2048), span(12, 0, 512)],
                false,
            ),
            stage(
                3,
                &[span(10, 0, 256), span(11, 0, 2048), span(12, 0, 512)],
                true,
            ),
        ];
        let gdn_plan = plan_cached_barrier_ranges(&gdn_seq, writes, resolve);
        assert_eq!(
            spans_of(gdn_plan[1].as_ref()),
            Some(&[span(10, 0, 256), span(11, 0, 2048), span(12, 0, 512)][..])
        );

        // 3. attn_flash -> combine reads k_cache (20), v_cache (21), partial_out (22), partial_lse (23)
        let attn_seq = [
            stage(
                4,
                &[
                    span(20, 128, 256),
                    span(21, 128, 256),
                    span(22, 0, 1024),
                    span(23, 0, 64),
                ],
                false,
            ),
            stage(
                5,
                &[
                    span(20, 128, 256),
                    span(21, 128, 256),
                    span(22, 0, 1024),
                    span(23, 0, 64),
                ],
                true,
            ),
        ];
        let attn_plan = plan_cached_barrier_ranges(&attn_seq, writes, resolve);
        assert_eq!(
            spans_of(attn_plan[1].as_ref()),
            Some(
                &[
                    span(20, 128, 256),
                    span(21, 128, 256),
                    span(22, 0, 1024),
                    span(23, 0, 64),
                ][..]
            )
        );

        // 4. Overflow past MAX_BARRIER_RANGES (8) falls back cleanly to a global barrier (None).
        let nine: Vec<BufferSpan> = (0..9).map(|i| span(i, 0, 64)).collect();
        let overflow_seq = [stage(6, &nine, false), stage(7, &nine, true)];
        let overflow_plan = plan_cached_barrier_ranges(&overflow_seq, writes, resolve);
        assert_eq!(overflow_plan, [None, None]);
    }

    #[test]
    fn mapped_floats_initialize_reused_capacity_with_exact_bits() {
        let bits = [0_u32, 0x8000_0000, 1, 0x3f80_0000, 0x7f80_0000, 0x7fc0_1234];
        let mut output = vec![1.0_f32; bits.len()];
        let ptr = output.as_ptr();
        output.clear();
        append_mapped_f32(&mut output, &bits.map(u32::to_le_bytes));
        assert_eq!(output.as_ptr(), ptr);
        assert_eq!(output.len(), bits.len());
        for (value, expected) in output.iter().zip(bits) {
            assert_eq!(value.to_bits(), expected);
        }
    }

    #[test]
    fn forbidden_vk_env_names_are_rejected_case_insensitively() {
        fn assert_send<T: Send>() {}
        assert_send::<AdrenoVulkanDevice>();
        assert!(is_forbidden_vk_env("vk_icd_filenames"));
        assert!(is_forbidden_vk_env("VK_LAYER_PATH"));
        assert!(!is_forbidden_vk_env("SYSTEMROOT"));
    }

    #[test]
    fn buffer_span_validation_enforces_alignment_bounds_and_max_range() -> Result<(), Error> {
        let ok_explicit = BufferSpan {
            buffer: BufferId(0),
            offset: 256,
            range: 1024,
        };
        validate_buffer_span_limits(ok_explicit, 2048, 256, 1024)?;

        let ok_whole = BufferSpan {
            buffer: BufferId(0),
            offset: 1024,
            range: vk::WHOLE_SIZE,
        };
        validate_buffer_span_limits(ok_whole, 2048, 256, 1024)?;

        let unaligned = BufferSpan {
            buffer: BufferId(0),
            offset: 128,
            range: 256,
        };
        assert!(matches!(
            validate_buffer_span_limits(unaligned, 2048, 256, 4096),
            Err(Error::InvalidInput(_))
        ));

        let over_explicit_range = BufferSpan {
            buffer: BufferId(0),
            offset: 256,
            range: 2048,
        };
        assert!(matches!(
            validate_buffer_span_limits(over_explicit_range, 4096, 256, 1024),
            Err(Error::ResourceLimit(_))
        ));

        let over_whole_range = BufferSpan {
            buffer: BufferId(0),
            offset: 256,
            range: vk::WHOLE_SIZE,
        };
        assert!(matches!(
            validate_buffer_span_limits(over_whole_range, 4096, 256, 1024),
            Err(Error::ResourceLimit(_))
        ));

        let whole_past_end = BufferSpan {
            buffer: BufferId(0),
            offset: 2048,
            range: vk::WHOLE_SIZE,
        };
        assert!(matches!(
            validate_buffer_span_limits(whole_past_end, 2048, 256, 4096),
            Err(Error::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn indirect_decode_is_exclusive_to_reusable_parameter_driven_splitk() -> Result<(), Error> {
        let buffers = [0, 1, 2, 3, 4].map(|id| BufferSpan::whole(BufferId(id)));
        let pipe = PipelineId(3);
        let grid = [2, 4, 2];
        let mut push = [1, 64, 63, 24, 4, 256, 0, 1, 2, 0];
        let mut staged = CommandBatchRecorder::new();
        staged.push_splitk_decode(pipe, &buffers, &push, grid);
        assert!(!staged.stages()[0].indirect_decode);
        push[9] = 1;
        let mut cached = CommandBatchRecorder::new();
        cached.push_splitk_decode(pipe, &buffers, &push, grid);
        let mut direct = CommandBatchRecorder::new();
        direct.push_barrier(pipe, &buffers, &push, grid);
        assert!(cached.stages()[0].indirect_decode);
        assert_ne!(direct, cached);
        assert_ne!(direct.identity_sha256()?, cached.identity_sha256()?);
        assert_eq!(DECODE_GRID_OFFSET, 3 * 4);
        assert_eq!(DECODE_PARAMETERS_BYTES, 6 * 4);
        Ok(())
    }

    #[test]
    fn command_batch_recorder_validates_splits_and_hashes_deterministically() -> Result<(), Error> {
        let mut batch = CommandBatchRecorder::new();
        assert!(batch.is_empty());
        assert_eq!(batch.len(), 0);
        assert_eq!(batch.total_descriptors(), 0);
        assert_eq!(batch.intra_batch_barrier_count(), 0);
        assert_eq!(batch.split_chunks(8)?, Vec::<Range<usize>>::new());

        let p0 = PipelineId(0);
        let p1 = PipelineId(1);
        let span0 = BufferSpan::whole(BufferId(0));
        let span1 = BufferSpan {
            buffer: BufferId(1),
            offset: 256,
            range: 1024,
        };
        let sub = span1.subspan(128, 512)?;
        assert_eq!(sub.offset, 384);
        assert_eq!(sub.range, 512);
        assert!(span1.subspan(600, 512).is_err());
        assert!(span1.subspan(0, 0).is_err());

        batch.push_barrier(p0, &[span0, span1], &[16, 1], [1, 1, 1]);
        batch.push_concurrent(p1, &[span0, sub], &[32], [2, 1, 1]);
        batch.push_concurrent(p1, &[span1, sub], &[64], [4, 1, 1]);
        batch.push_barrier(p0, &[span0, span1, sub], &[8], [1, 1, 1]);

        assert!(!batch.is_empty());
        assert_eq!(batch.len(), 4);
        assert_eq!(batch.stages().len(), 4);
        assert_eq!(batch.total_descriptors(), 9);
        assert_eq!(batch.intra_batch_barrier_count(), 1);

        let digest_a = batch.identity_sha256()?;
        let digest_b = batch.identity_sha256()?;
        assert_eq!(digest_a.len(), 64);
        assert_eq!(digest_a, digest_b);

        let mut modified = batch.clone();
        modified.stages[1].barrier_before = true;
        assert_ne!(modified.identity_sha256()?, digest_a);

        assert!(matches!(batch.split_chunks(0), Err(Error::InvalidInput(_))));
        assert_eq!(batch.split_chunks(2)?, vec![0..2, 2..4]);
        assert_eq!(batch.split_chunks(3)?, vec![0..3, 3..4]);
        assert_eq!(batch.split_chunks(10)?, vec![0..4]);

        let mut overbound = CommandBatchRecorder::new();
        overbound.push_barrier(p0, &[span0; MAX_STAGE_BINDINGS + 1], &[1], [1, 1, 1]);
        assert!(matches!(
            overbound.split_chunks(4),
            Err(Error::ResourceLimit(_))
        ));

        let mut pool_bound_batch = CommandBatchRecorder::with_capacity(4100);
        for _ in 0..4100 {
            pool_bound_batch.push_barrier(p0, &[span0; 5], &[1], [1, 1, 1]);
        }
        // 4100 stages * 5 descriptors = 20500 > MAX_DESCRIPTORS_PER_SUBMIT (16384):
        // first chunk caps at floor(16384 / 5) = 3276 stages, second chunk gets 824 stages.
        let desc_chunks = pool_bound_batch.split_chunks(usize::MAX)?;
        assert_eq!(desc_chunks, vec![0..3276, 3276..4100]);

        batch.clear();
        assert!(batch.is_empty());
        assert_eq!(batch.len(), 0);
        Ok(())
    }

    #[test]
    fn owned_stage_push_limits_and_readback_memory_preference() {
        let p0 = PipelineId(2);
        let span0 = BufferSpan::whole(BufferId(3));
        let mut push_over = CommandBatchRecorder::new();
        push_over.push_barrier(p0, &[span0], &[7_u32; MAX_STAGE_PUSH_U32S + 1], [1, 1, 1]);
        assert!(matches!(
            push_over.split_chunks(4),
            Err(Error::ResourceLimit(_))
        ));

        let k_a = DescriptorCacheKey::from_spans(p0, &[span0]);
        let k_b = DescriptorCacheKey::from_spans(p0, &[span0]);
        assert_eq!(k_a, k_b);

        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 2,
            ..Default::default()
        };
        props.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        props.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_CACHED;
        assert_eq!(
            find_memory_type(&props, 0b11, BufferMemoryPreference::DeviceDefault),
            Some((0, true))
        );
        assert_eq!(
            find_memory_type(&props, 0b11, BufferMemoryPreference::HostCachedReadback),
            Some((1, false))
        );
    }

    #[test]
    fn pipeline_cache_envelope_roundtrip_header_and_mismatch_rejection() -> Result<(), Error> {
        let uuid_a: [u8; vk::UUID_SIZE] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let binding = PipelineCacheBinding {
            vendor_id: QUALCOMM_VENDOR_ID,
            device_id: 0x0630_0001,
            driver_version: 512_345,
            pipeline_cache_uuid: uuid_a,
            shader_bundle_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        };
        let raw_cache = vec![0x20_u8, 0, 0, 0, 2, 0, 0, 0, 0xaa, 0xbb, 0xcc, 0xdd];
        let encoded = encode_pipeline_cache_envelope(&binding, &raw_cache)?;
        let decoded = decode_pipeline_cache_envelope(&encoded, &binding)?;
        assert_eq!(decoded, raw_cache.as_slice());

        // Magic mismatch rejected even before hash match/decode.
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            decode_pipeline_cache_envelope(&bad_magic, &binding),
            Err(Error::InvalidInput(_))
        ));

        // Truncated envelope rejected.
        assert!(matches!(
            decode_pipeline_cache_envelope(&encoded[..encoded.len() - 1], &binding),
            Err(Error::InvalidInput(_))
        ));

        // Trailing bytes invalidate trailer digest split & payload length check.
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(matches!(
            decode_pipeline_cache_envelope(&trailing, &binding),
            Err(Error::InvalidInput(_))
        ));

        // Single bit flip in payload or digest fails SHA-256 verification.
        let mut flipped_payload = encoded.clone();
        let mid = flipped_payload.len() - PIPELINE_CACHE_DIGEST_BYTES - 2;
        flipped_payload[mid] ^= 0x01;
        assert!(matches!(
            decode_pipeline_cache_envelope(&flipped_payload, &binding),
            Err(Error::InvalidInput(_))
        ));
        let mut flipped_digest = encoded.clone();
        let last = flipped_digest.len() - 1;
        flipped_digest[last] ^= 0x01;
        assert!(matches!(
            decode_pipeline_cache_envelope(&flipped_digest, &binding),
            Err(Error::InvalidInput(_))
        ));

        // Re-signed valid envelopes for any differing binding field must be rejected.
        let mut wrong_vendor = binding;
        wrong_vendor.vendor_id = 0x10DE;
        assert!(decode_pipeline_cache_envelope(&encoded, &wrong_vendor).is_err());

        let mut wrong_device = binding;
        wrong_device.device_id = 0x0700_0002;
        assert!(decode_pipeline_cache_envelope(&encoded, &wrong_device).is_err());

        let mut wrong_driver = binding;
        wrong_driver.driver_version = 512_346;
        assert!(decode_pipeline_cache_envelope(&encoded, &wrong_driver).is_err());

        let mut wrong_uuid = binding;
        wrong_uuid.pipeline_cache_uuid[0] ^= 0x01;
        assert!(decode_pipeline_cache_envelope(&encoded, &wrong_uuid).is_err());

        let mut wrong_shader = binding;
        wrong_shader.shader_bundle_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        assert!(decode_pipeline_cache_envelope(&encoded, &wrong_shader).is_err());

        // Invalid digest strings rejected cleanly.
        let mut empty_shader = binding;
        empty_shader.shader_bundle_sha256 = "";
        assert!(encode_pipeline_cache_envelope(&empty_shader, &raw_cache).is_err());
        assert!(decode_pipeline_cache_envelope(&encoded, &empty_shader).is_err());
        Ok(())
    }

    #[test]
    fn validate_buffer_span_limits_enforces_alignment_bounds_and_max_range() -> Result<(), Error> {
        let id = BufferId(0);
        let span = |offset, range| BufferSpan {
            buffer: id,
            offset,
            range,
        };
        // Zero-byte span, unaligned offset, overflow, out-of-bounds, and WHOLE_SIZE at end.
        assert!(matches!(
            validate_buffer_span_limits(span(0, 0), 256, 16, 256),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_buffer_span_limits(span(8, 32), 256, 16, 256),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_buffer_span_limits(span(u64::MAX - 15, 32), u64::MAX, 1, u64::MAX),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_buffer_span_limits(span(128, 144), 256, 16, 256),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_buffer_span_limits(span(256, vk::WHOLE_SIZE), 256, 16, 256),
            Err(Error::InvalidInput(_))
        ));
        // range > max_storage_buffer_range (explicit & WHOLE_SIZE) rejected as ResourceLimit.
        assert!(matches!(
            validate_buffer_span_limits(span(0, 192), 256, 16, 128),
            Err(Error::ResourceLimit(_))
        ));
        assert!(matches!(
            validate_buffer_span_limits(span(64, vk::WHOLE_SIZE), 256, 16, 128),
            Err(Error::ResourceLimit(_))
        ));
        // Exact boundaries accepted.
        validate_buffer_span_limits(span(64, 192), 256, 16, 192)?;
        validate_buffer_span_limits(span(64, vk::WHOLE_SIZE), 256, 16, 192)
    }

    #[test]
    fn select_pending_persistent_sets_and_fallback_drain_behave_across_faults() {
        use ash::vk::Handle as _;
        let s1 = vk::DescriptorSet::from_raw(1);
        let s2 = vk::DescriptorSet::from_raw(2);
        let s3 = vk::DescriptorSet::from_raw(3);
        let sets = [s1, s2, s3];
        let flags = [false, true, true];
        assert_eq!(
            select_pending_persistent_sets(false, &sets, &flags),
            vec![s2, s3]
        );
        assert_eq!(select_pending_persistent_sets(true, &sets, &flags), []);

        let mut faulted = false;
        let mut unwaited = 0;
        let mut wait_calls = 0;
        fallback_wait_idle_on_drain_error(&mut faulted, &mut unwaited, || {
            wait_calls += 1;
            Ok(())
        });
        assert_eq!(wait_calls, 0);
        assert!(!faulted);

        unwaited = 2;
        fallback_wait_idle_on_drain_error(&mut faulted, &mut unwaited, || {
            wait_calls += 1;
            Ok(())
        });
        assert_eq!(wait_calls, 1);
        assert_eq!(unwaited, 0);
        assert!(!faulted);

        unwaited = 3;
        fallback_wait_idle_on_drain_error(&mut faulted, &mut unwaited, || {
            wait_calls += 1;
            Err(vk::Result::ERROR_DEVICE_LOST)
        });
        assert_eq!(wait_calls, 2);
        assert_eq!(unwaited, 0);
        assert!(faulted);

        unwaited = 1;
        fallback_wait_idle_on_drain_error(&mut faulted, &mut unwaited, || {
            wait_calls += 1;
            Ok(())
        });
        assert_eq!(wait_calls, 2);
        assert!(faulted);
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    fn live_mapped_transfers_respect_pending_queue_ownership() -> Result<(), Error> {
        let mut device = AdrenoVulkanDevice::open()?;
        let input = device.create_storage_buffer(16)?;
        let output = device.create_storage_buffer(16)?;
        let staging = device.create_storage_buffer(16)?;
        device.write_buffer_f32(input, &[1.0, 2.0, 3.0, 4.0])?;
        let copy = device.create_compute_pipeline(&crate::spirv::copy_slice_f32(), 2, 2)?;
        let mut batch = CommandBatchRecorder::default();
        batch.push(
            copy,
            &[BufferSpan::whole(input), BufferSpan::whole(output)],
            &[0, 4],
            [1, 1, 1],
            false,
        );
        device.submit_pipelined_batches_with_max_stages(&batch, 1, false)?;
        assert!(device.has_pending_submissions());
        assert!(device.read_buffer_bytes(output, &mut [0; 16]).is_err());
        let mut checkpoint_words = vec![0x8000_0000];
        assert!(
            device
                .append_buffer_words(output, 4, 2, &mut checkpoint_words)
                .is_err()
        );
        assert_eq!(checkpoint_words, [0x8000_0000]);
        assert!(device.write_buffer_u32(input, &[5]).is_err());
        assert!(device.copy_buffer_bytes(output, 0, output, 4, 12).is_err());
        // The staging allocation is absent from the only submitted batch.
        device.write_mapped_f32(staging, 0, &[1.0], MappedAccess::DisjointStagingWrite)?;

        device.free_buffer(input);
        device.ensure_pipelined_idle()?;
        device.append_buffer_words(output, 4, 2, &mut checkpoint_words)?;
        assert_eq!(
            checkpoint_words,
            [0x8000_0000, 2.0_f32.to_bits(), 3.0_f32.to_bits()]
        );
        assert!(
            device
                .append_buffer_words(output, 12, 2, &mut checkpoint_words)
                .is_err()
        );
        assert_eq!(
            checkpoint_words,
            [0x8000_0000, 2.0_f32.to_bits(), 3.0_f32.to_bits()]
        );
        let mut copied = [0.0; 4];
        device.read_buffer_f32(output, &mut copied)?;
        assert_eq!(
            copied.map(f32::to_bits),
            [1.0, 2.0, 3.0, 4.0].map(f32::to_bits)
        );
        device.copy_buffer_bytes(output, 0, output, 4, 12)?;
        device.read_buffer_f32(output, &mut copied)?;
        assert_eq!(
            copied.map(f32::to_bits),
            [1.0, 1.0, 2.0, 3.0].map(f32::to_bits)
        );
        device.copy_buffer_bytes(output, 8, output, 4, 8)?;
        device.copy_buffer_bytes(output, 4, staging, 8, 8)?;
        device.read_buffer_f32(output, &mut copied)?;
        assert_eq!(
            copied.map(f32::to_bits),
            [1.0, 2.0, 3.0, 3.0].map(f32::to_bits)
        );
        let mut pair = [0.0; 2];
        device.read_buffer_f32_at(staging, 8, &mut pair)?;
        assert_eq!(pair.map(f32::to_bits), [2.0, 3.0].map(f32::to_bits));
        Ok(())
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    fn opens_native_qualcomm_adreno_and_queries_capabilities() -> Result<(), Error> {
        let device = AdrenoVulkanDevice::open()?;
        let caps = device.capabilities();
        assert_eq!(caps.vendor_id, QUALCOMM_VENDOR_ID);
        assert_eq!(caps.identity_sha256.len(), 64);
        assert!(!caps.device_name.contains("Direct3D12"));
        assert!(caps.compute_limits.max_compute_shared_memory_size >= 16_384);
        let shader_sha = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
        let blob = device.export_pipeline_cache_data(shader_sha)?;
        drop(device);
        let reopened = AdrenoVulkanDevice::open_with_pipeline_cache_data(Some(&blob), shader_sha)?;
        assert_eq!(reopened.capabilities().vendor_id, QUALCOMM_VENDOR_ID);
        Ok(())
    }

    #[test]
    #[ignore = "Requires live Qualcomm Adreno Vulkan hardware."]
    fn cached_split_batch_admits_before_submission_and_drains_cancelled_prefix() -> Result<(), Error>
    {
        let mut device = AdrenoVulkanDevice::open()?;
        let copy = device.create_compute_pipeline(&crate::spirv::copy_slice_f32(), 2, 2)?;
        let src = device.create_storage_buffer(4)?;
        let intermediate = device.create_storage_buffer(4)?;
        let dst = device.create_readback_storage_buffer(4)?;
        let initial = 1.0_f32.to_bits();
        device.write_buffer_u32(src, &[initial])?;
        device.write_buffer_u32(intermediate, &[0])?;
        device.write_buffer_u32(dst, &[0])?;
        let mut batch = CommandBatchRecorder::new();
        batch.push_barrier(
            copy,
            &[BufferSpan::whole(src), BufferSpan::whole(intermediate)],
            &[0, 1],
            [1, 1, 1],
        );
        batch.push_barrier(
            copy,
            &[BufferSpan::whole(intermediate), BufferSpan::whole(dst)],
            &[0, 1],
            [1, 1, 1],
        );
        let read = |device: &AdrenoVulkanDevice, id| {
            let mut bytes = [0; 4];
            device.read_buffer_bytes(id, &mut bytes)?;
            Ok::<_, Error>(u32::from_le_bytes(bytes))
        };

        let available_sets = device.persistent_sets_used;
        device.persistent_sets_used = usize::try_from(PERSISTENT_MAX_SETS).unwrap_or(8192) - 1;
        assert!(
            device
                .submit_and_record_cached_batches(&batch, 1, true, &|| Ok(()))?
                .is_none()
        );
        device.persistent_sets_used = available_sets;
        assert!(!device.has_pending_submissions());
        assert_eq!(read(&device, intermediate)?, 0);
        assert_eq!(read(&device, dst)?, 0);

        assert!(matches!(
            device.submit_and_record_cached_batches(&batch, 1, true, &|| Err(Error::Cancelled)),
            Err(Error::Cancelled)
        ));
        assert!(!device.has_pending_submissions());
        assert_eq!(read(&device, intermediate)?, initial);
        assert_eq!(read(&device, dst)?, 0);

        let cached = device
            .submit_and_record_cached_batches(&batch, 1, true, &|| Ok(()))?
            .ok_or_else(|| Error::ResourceLimit("copy batch must fit the cache".to_owned()))?;
        assert_eq!(cached.len(), 2);
        assert_eq!(read(&device, dst)?, initial);
        let updated = 2.0_f32.to_bits();
        device.write_buffer_u32(src, &[updated])?;
        for chunk in &cached {
            device.submit_cached_chunk(chunk)?;
        }
        assert!(!device.has_pending_submissions());
        assert_eq!(read(&device, dst)?, updated);
        device.free_cached_chunks(cached);
        Ok(())
    }

    #[test]
    fn adreno_6xx_erratum_disables_integer_dot_product_only_for_6xx() {
        for name in [
            "Qualcomm(R) Adreno(TM) 622",
            "Adreno (TM) 622",
            "Adreno(TM) 650",
            "Adreno 640",
        ] {
            assert!(is_adreno_6xx_device_name(name), "expected 6xx for {name}");
            assert!(!effective_integer_dot_product(
                is_adreno_6xx_device_name(name),
                true
            ));
        }

        for name in [
            "Qualcomm(R) Adreno(TM) X1-85 GPU",
            "Qualcomm(R) Adreno(TM) X2-90 GPU",
            "Adreno (TM) 740",
            "Adreno (TM) 830",
        ] {
            assert!(
                !is_adreno_6xx_device_name(name),
                "unexpected 6xx match for {name}"
            );
            assert!(effective_integer_dot_product(
                is_adreno_6xx_device_name(name),
                true
            ));
            assert!(!effective_integer_dot_product(
                is_adreno_6xx_device_name(name),
                false
            ));
        }
    }

    #[test]
    fn non_coherent_flush_range_aligns_to_atom_size_and_clamps_to_whole_size() {
        assert_eq!(compute_non_coherent_range(0, 256, 4096, 64), (0, 256));
        assert_eq!(compute_non_coherent_range(100, 128, 4096, 64), (64, 192));
        assert_eq!(
            compute_non_coherent_range(3968, 100, 4096, 64),
            (3968, vk::WHOLE_SIZE)
        );
        assert_eq!(
            compute_non_coherent_range(4000, 96, 4096, 64),
            (3968, vk::WHOLE_SIZE)
        );
    }

    #[test]
    fn non_coherent_transfer_ranges_cover_only_touched_atoms() {
        // A decode input uses one row of a 32-token staging buffer.
        let row = 5120 * 4;
        assert_eq!(compute_non_coherent_range(0, row, 32 * row, 256), (0, row));
        // Reading a single row from the multi-row verifier's logit storage.
        let logits = 248_320 * 4;
        assert_eq!(
            compute_non_coherent_range(logits, logits, 8 * logits, 128),
            (logits, logits)
        );
        // A compact candidate list and an unaligned checkpoint range.
        assert_eq!(compute_non_coherent_range(0, 21 * 8, 4096, 64), (0, 192));
        assert_eq!(compute_non_coherent_range(511, 2, 4096, 256), (256, 512));
        assert_eq!(
            compute_non_coherent_range(512, 4, 516, 256),
            (512, vk::WHOLE_SIZE)
        );
    }

    #[test]
    fn weight_arena_rollback_restores_last_used_and_frees_new_chunk() {
        let mut arena = WeightArena {
            align: 256,
            max_range: 1024 * 1024,
            chunks: vec![ArenaChunk {
                buffer: BufferId(10),
                capacity: 4096,
                used: 512,
            }],
        };
        let mut freed = Vec::new();
        arena.rollback_reservation(false, 256, |id| freed.push(id));
        assert_eq!(arena.chunks.len(), 1);
        assert_eq!(arena.chunks[0].used, 256);
        assert_eq!(freed, Vec::new());

        arena.chunks.push(ArenaChunk {
            buffer: BufferId(11),
            capacity: 4096,
            used: 1024,
        });
        arena.rollback_reservation(true, 0, |id| freed.push(id));
        assert_eq!(arena.chunks.len(), 1);
        assert_eq!(arena.chunks[0].used, 256);
        assert_eq!(freed, vec![BufferId(11)]);
    }

    #[test]
    fn spirv_requires_subgroup_size_64_detects_shuffle_and_coopmat_capabilities() {
        const OP_CAPABILITY: u32 = 17;
        const CAP_SHADER: u32 = 1;
        const CAP_FLOAT16: u32 = 9;
        const CAP_SHUFFLE: u32 = 65;
        const CAP_STORAGE_16: u32 = 4433;
        const CAP_VMM: u32 = 5345;
        const CAP_COOPMAT: u32 = 6022;
        let cap_word = |cap: u32| [(2_u32 << 16) | OP_CAPABILITY, cap];
        let mut base = vec![0x0723_0203_u32, 0x0001_0600, 0, 1, 0];
        base.extend_from_slice(&cap_word(CAP_SHADER));
        assert!(!spirv_requires_subgroup_size_64(&base));

        let mut with_shuffle = base.clone();
        with_shuffle.extend_from_slice(&cap_word(CAP_SHUFFLE));
        assert!(spirv_requires_subgroup_size_64(&with_shuffle));

        let mut with_coopmat = base.clone();
        with_coopmat.extend_from_slice(&cap_word(CAP_COOPMAT));
        assert!(spirv_requires_subgroup_size_64(&with_coopmat));

        let all_enabled = EnabledDeviceFeatures {
            sdot_enabled: true,
            coopmat_enabled: true,
            vulkan_memory_model_enabled: true,
            shader_float16_enabled: true,
            storage_buffer_16bit_enabled: true,
        };
        assert_eq!(
            validate_spirv_device_capabilities(&with_coopmat, all_enabled, true),
            Ok(true)
        );
        // CoopMat shader without wave64_subgroup_shuffle must be rejected so [64, 1, 1]
        // subgroup-scoped kernels cannot race on smem_c.
        assert_eq!(
            validate_spirv_device_capabilities(&with_coopmat, all_enabled, false),
            Err(Error::Unsupported)
        );

        for cap in [CAP_FLOAT16, CAP_STORAGE_16, CAP_VMM, CAP_COOPMAT] {
            let mut shader = base.clone();
            shader.extend_from_slice(&cap_word(cap));
            assert_eq!(
                validate_spirv_device_capabilities(&shader, EnabledDeviceFeatures::default(), true),
                Err(Error::Unsupported)
            );
        }
    }

    #[test]
    fn preferred_fp16_coopmat_shape_prefers_f32_acc_and_largest_volume() {
        let make_shape =
            |m: u32, n: u32, k: u32, a: &str, b: &str, c: &str, res: &str, sat: bool| {
                CoopMatShape {
                    m_size: m,
                    n_size: n,
                    k_size: k,
                    a_type: a.to_owned(),
                    b_type: b.to_owned(),
                    c_type: c.to_owned(),
                    result_type: res.to_owned(),
                    scope: 3,
                    saturating_accumulation: sat,
                }
            };
        let mut caps = VulkanDeviceCapabilities {
            device_name: "Qualcomm(R) Adreno(TM) X2-90 GPU".to_owned(),
            family: AdrenoFamily::X2,
            vendor_id: QUALCOMM_VENDOR_ID,
            device_id: 1,
            driver_version: 1,
            api_version: vk::API_VERSION_1_3,
            subgroup_size: 64,
            wave64_subgroup_shuffle: true,
            shader_float16: true,
            shader_integer_dot_product: true,
            integer_dot_4x8_packed_signed_accelerated: true,
            cooperative_matrix_shapes: vec![
                make_shape(16, 16, 16, "f16", "f16", "f16", "f16", false),
                make_shape(8, 8, 16, "f16", "f16", "f32", "f32", false),
                make_shape(16, 16, 16, "i8", "i8", "i32", "i32", false),
                // Mixed c_type / result_type must be rejected.
                make_shape(32, 32, 16, "f16", "f16", "f32", "f16", false),
                // Saturating accumulation must be rejected.
                make_shape(32, 32, 16, "f16", "f16", "f32", "f32", true),
                // Non-divisor k_size (128 % 24 != 0) must be rejected.
                make_shape(32, 32, 24, "f16", "f16", "f32", "f32", false),
                // Oversized LDS must be rejected (64*8*4 + 64*4 + 64*128*2 + 64*64*4 = 35072 > 32768).
                make_shape(64, 64, 128, "f16", "f16", "f32", "f32", false),
            ],
            qcom_cooperative_matrix_conversion: false,
            compute_limits: VulkanComputeLimits {
                max_compute_shared_memory_size: 32768,
                max_compute_work_group_count: [65535; 3],
                max_compute_work_group_invocations: 1024,
                max_compute_work_group_size: [1024, 1024, 64],
                max_storage_buffer_range: u32::MAX,
                max_push_constants_size: 128,
            },
            memory_heaps: Vec::new(),
            identity_sha256: String::new(),
        };
        let picked = caps.preferred_fp16_coopmat_shape();
        assert_eq!(
            picked.map(|s| (s.m_size, s.n_size, s.c_type.as_str())),
            Some((8, 8, "f32"))
        );
        caps.cooperative_matrix_shapes.remove(1);
        let picked_f16 = caps.preferred_fp16_coopmat_shape();
        assert_eq!(
            picked_f16.map(|s| (s.m_size, s.n_size, s.c_type.as_str())),
            Some((16, 16, "f16"))
        );
        // Tightening max_compute_shared_memory_size below 16*8*4 + 16*4 + 16*16*2 + 16*16*2 = 1600 rejects (16,16,16,f16).
        caps.compute_limits.max_compute_shared_memory_size = 1599;
        assert_eq!(caps.preferred_fp16_coopmat_shape(), None);
    }
}
