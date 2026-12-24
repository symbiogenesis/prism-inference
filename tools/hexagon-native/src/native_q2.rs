//! Full-`K` native `HTP_TYPE_Q2_0` 1-op projection session and packet builder.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Packet helpers are shared only with the audited native sibling"
)]
#![cfg_attr(
    not(all(windows, target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "Packet helpers are exercised by hosted controls and native Windows ARM64 sessions"
    )
)]

use crate::{
    Error, HMX_Q2_POWER_MODE_BURST, HMX_Q2_VTCM_REQUEST_BYTES, Q2_PROJECTION_MAX_ROWS,
    Q2ProjectionLimits, Q2ProjectionReport, compute, hmx_projection, projection,
};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static NEXT_NATIVE_REGISTRY_OWNER: AtomicU64 = AtomicU64::new(1);

/// Borrowed finite-output evidence for one successful native-Q2 submission.
///
/// The immutable borrows keep the validated elements unchanged until the evidence
/// is consumed. Consumers must bind it to every original destination with
/// [`Self::validate_destinations`]; evidence for another slice cannot admit output.
#[must_use = "Consume finite-output evidence against the original destination regions"]
pub struct NativeQ2ValidatedOutputs<'a, const N: usize> {
    outputs: [&'a [f32]; N],
}

impl<'a, const N: usize> NativeQ2ValidatedOutputs<'a, N> {
    /// Validate arbitrary submitter outputs without changing their floating-point bits.
    ///
    /// # Errors
    /// Rejects any nonfinite element, including every NaN payload and infinity.
    pub fn validate(outputs: [&'a [f32]; N]) -> Result<Self, Error> {
        if outputs.iter().all(|output| is_finite_f32_slice(output)) {
            Ok(Self::from_validated(outputs))
        } else {
            Err(Error::Contract)
        }
    }

    pub(crate) const fn from_validated(outputs: [&'a [f32]; N]) -> Self {
        Self { outputs }
    }

    /// Consume evidence only for the exact pointer and length of each destination.
    ///
    /// Capture these pairs before lending mutable outputs to the submitter. The
    /// pointers are compared without dereferencing them. Order and lengths matter.
    ///
    /// # Errors
    /// Rejects unrelated, reordered or partial destination evidence.
    pub fn validate_destinations(
        self,
        destinations: [(*const f32, usize); N],
    ) -> Result<(), Error> {
        if self
            .outputs
            .iter()
            .zip(destinations)
            .all(|(output, (ptr, len))| std::ptr::eq(output.as_ptr(), ptr) && output.len() == len)
        {
            Ok(())
        } else {
            Err(Error::Contract)
        }
    }
}

/// Largest input-column extent (`K`) for a single 1-op native `Q2_0` projection.
pub const NATIVE_Q2_MAX_COLUMNS: usize = Q2_PROJECTION_MAX_ROWS;
/// Largest weight-row extent (`M`) for a single 1-op native `Q2_0` projection.
pub const NATIVE_Q2_MAX_ROWS: usize = Q2_PROJECTION_MAX_ROWS;
/// Largest packed native `HTP_TYPE_Q2_0` weight payload for a single projection (`[5120, 17408]` or `[17408, 5120]`).
pub const NATIVE_Q2_MAX_WEIGHT_BYTES: usize = (Q2_PROJECTION_MAX_ROWS / 32) * (5120 / 64) * 576;
/// Largest working host allocation for any single native `Q2_0` projection (`[5120, 17408]` or `[17408, 5120]`).
pub const NATIVE_Q2_MAX_WORKING_BYTES: usize = layout(5120, Q2_PROJECTION_MAX_ROWS).allocation;
/// Largest immutable weight payload in a single `FastRPC` buffer (`480 MiB`, within the `512 MiB` `rpcmem` `m-size` limit).
pub const NATIVE_Q2_MAX_ARENA_WEIGHT_BYTES: usize = 480 * 1024 * 1024;
/// Exact even-arena 28-projection weight step (`479.53125 MiB`, page-aligned) used when partitioning multi-arena resident weights.
pub const NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES: usize = 502_824_960;
/// Exact odd-arena 28-projection weight step (`438.75 MiB`, page-aligned) completing each 56-projection (9-layer) pair.
pub const NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES: usize = 460_062_720;
/// Maximum number of host-mapped `FastRPC` weight arenas in a single native `Q2_0` session.
pub const NATIVE_Q2_MAX_WEIGHT_ARENAS: usize = 16;
/// Largest aggregate immutable host-mapped weight capacity across all arenas in a single native `Q2_0` session (`7,680 MiB`).
pub const NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES: usize =
    NATIVE_Q2_MAX_WEIGHT_ARENAS * NATIVE_Q2_MAX_ARENA_WEIGHT_BYTES;
/// Fixed 7 MiB VTCM request used by the 8-HVX full-`K` `Q2_0` session (`v81` hardware has 8 MiB VTCM).
pub const NATIVE_Q2_VTCM_REQUEST_BYTES: u32 = 7 * 1024 * 1024;

pub(crate) const fn arena_capacities(
    resident_weight_bytes: usize,
) -> Option<([usize; NATIVE_Q2_MAX_WEIGHT_ARENAS], usize)> {
    if resident_weight_bytes > NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES {
        return None;
    }
    if resident_weight_bytes <= NATIVE_Q2_MAX_ARENA_WEIGHT_BYTES {
        let mut capacities = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
        capacities[0] = resident_weight_bytes;
        return Some((capacities, 1));
    }
    let use_alternating_steps = resident_weight_bytes
        <= (NATIVE_Q2_MAX_WEIGHT_ARENAS / 2)
            * (NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES + NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES);
    let mut capacities = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
    let mut remaining = resident_weight_bytes;
    let mut count = 0_usize;
    while remaining > 0 {
        if count >= NATIVE_Q2_MAX_WEIGHT_ARENAS {
            return None;
        }
        let step = if use_alternating_steps {
            if count.is_multiple_of(2) {
                NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES
            } else {
                NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES
            }
        } else {
            NATIVE_Q2_MAX_ARENA_WEIGHT_BYTES
        };
        let chunk = if remaining > step { step } else { remaining };
        capacities[count] = chunk;
        remaining -= chunk;
        count += 1;
    }
    Some((capacities, count))
}

const fn arena_allocation_bytes_opt(
    columns: usize,
    rows: usize,
    resident_weight_bytes: usize,
) -> Option<([usize; NATIVE_Q2_MAX_WEIGHT_ARENAS], usize)> {
    let Some((capacities, count)) = arena_capacities(resident_weight_bytes) else {
        return None;
    };
    let working = working_allocation(columns, rows);
    let mut allocations = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
    allocations[0] = (working + capacities[0]).next_multiple_of(4096);
    let mut index = 1_usize;
    while index < count {
        allocations[index] = capacities[index].next_multiple_of(4096);
        index += 1;
    }
    Some((allocations, count))
}

pub(crate) fn arena_allocation_bytes(
    columns: usize,
    rows: usize,
    resident_weight_bytes: usize,
) -> Result<([usize; NATIVE_Q2_MAX_WEIGHT_ARENAS], usize), Error> {
    arena_allocation_bytes_opt(columns, rows, resident_weight_bytes).ok_or(Error::Contract)
}

/// Default hybrid `FastRPC` completion spin-poll budget in milliseconds (`GGML_HEXAGON_OPPOLL=50`).
pub const HTP_DEFAULT_POLL_MS: u32 = 50;
/// Maximum permitted hybrid `FastRPC` completion spin-poll budget in milliseconds.
pub const HTP_MAX_POLL_MS: u32 = 500;
/// Maximum opt-in transient `fastrpc_mmap` retry count on secondary arenas.
pub const HTP_MAX_MMAP_RETRIES: u8 = 2;

/// Host completion polling policy while waiting for HTP opbatch execution (`GGML_HEXAGON_OPPOLL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionPollPolicy {
    /// Sleep immediately between `dspqueue_read_noblock` checks (lowest host CPU usage).
    Blocking,
    /// Busy-spin for up to `ms` (`1..=500`) per opbatch before falling back to 1 ms sleeps.
    HybridMs(u32),
    /// Busy-spin until completion or deadline (minimum wakeup latency for peak benchmarks).
    FullSpin,
}

impl Default for CompletionPollPolicy {
    fn default() -> Self {
        Self::HybridMs(HTP_DEFAULT_POLL_MS)
    }
}

impl CompletionPollPolicy {
    /// Convert a millisecond poll budget (`0` = blocking, `1..=500` = hybrid) into a policy.
    ///
    /// # Errors
    /// Rejects values above `HTP_MAX_POLL_MS` (`500`).
    pub const fn from_millis(ms: u32) -> Result<Self, Error> {
        if ms == 0 {
            Ok(Self::Blocking)
        } else if ms <= HTP_MAX_POLL_MS {
            Ok(Self::HybridMs(ms))
        } else {
            Err(Error::Contract)
        }
    }
}

/// Bounded retry policy for transient `fastrpc_mmap` failures on secondary weight arenas
/// (`ggml-org/llama.cpp` PR `#32144`). Defaults to zero retries (strict fail-closed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MmapRetryPolicy {
    max_retries: u8,
}

impl MmapRetryPolicy {
    /// Construct a bounded retry policy (`0..=HTP_MAX_MMAP_RETRIES`).
    ///
    /// # Errors
    /// Rejects retry counts above `HTP_MAX_MMAP_RETRIES`.
    pub const fn new(max_retries: u8) -> Result<Self, Error> {
        if max_retries > HTP_MAX_MMAP_RETRIES {
            return Err(Error::Contract);
        }
        Ok(Self { max_retries })
    }

    /// Maximum transient retry attempts on secondary arena mapping.
    #[must_use]
    pub const fn max_retries(self) -> u8 {
        self.max_retries
    }
}

/// One terminal full-`K` native `HTP_TYPE_Q2_0` session's lifetime and work bounds.
#[derive(Clone, Copy, Debug)]
pub struct NativeQ2ProjectionLimits {
    pub(crate) columns: usize,
    pub(crate) common: Q2ProjectionLimits,
    pub(crate) resident_weight_bytes: usize,
    pub(crate) allow_partial_secondary_arenas: bool,
    pub(crate) mmap_retry_policy: MmapRetryPolicy,
    pub(crate) ddr_guard_page: bool,
    pub(crate) abi_version: crate::HtpAbiVersion,
}

impl NativeQ2ProjectionLimits {
    /// Validate 128-column multiples up to 17,408, 32-row multiples up to 17,408,
    /// at most 24,000 write attempts and a 4..=120-second session allowance.
    ///
    /// # Errors
    /// Rejects unsupported extents or bounds before any native operation.
    pub fn new(
        columns: usize,
        rows: usize,
        operations: u32,
        duration: Duration,
    ) -> Result<Self, Error> {
        if columns == 0 || columns > NATIVE_Q2_MAX_COLUMNS || !columns.is_multiple_of(128) {
            return Err(Error::Contract);
        }
        Ok(Self {
            columns,
            common: Q2ProjectionLimits::new(rows, operations, duration)?,
            resident_weight_bytes: 0,
            allow_partial_secondary_arenas: false,
            mmap_retry_policy: MmapRetryPolicy::default(),
            ddr_guard_page: false,
            abi_version: crate::HtpAbiVersion::V1GenieX010,
        })
    }

    /// Reserve optional immutable host-mapped weight arenas in the session.
    ///
    /// # Errors
    /// Rejects more than `NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES` before opening a module or allocating memory.
    pub const fn with_resident_weights(mut self, bytes: usize) -> Result<Self, Error> {
        if bytes > NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES {
            return Err(Error::Contract);
        }
        self.resident_weight_bytes = bytes;
        Ok(self)
    }

    /// Allow opening a session with a mapped prefix of secondary weight arenas when
    /// a `FastRPC` secondary allocation or DSP mapping hits a driver/address-space ceiling
    /// (for example on `v73` CDSP devices).
    #[must_use]
    pub const fn with_partial_secondary_arenas(mut self) -> Self {
        self.allow_partial_secondary_arenas = true;
        self
    }

    /// Whether partial secondary-arena residency fallback is permitted on session open.
    #[must_use]
    pub const fn allows_partial_secondary_arenas(self) -> bool {
        self.allow_partial_secondary_arenas
    }

    /// Enable persistent service-lifetime operation without idle wall-clock expiration.
    ///
    /// Individual operations retain their 3-second hardware response deadline.
    #[must_use]
    pub const fn with_persistent_session(mut self) -> Self {
        self.common.persistent = true;
        self.common.operations = u32::MAX;
        self
    }

    /// Configure host completion polling (`GGML_HEXAGON_OPPOLL`).
    #[must_use]
    pub const fn with_completion_poll_policy(mut self, policy: CompletionPollPolicy) -> Self {
        self.common.poll_policy = policy;
        self
    }

    /// Configured host completion polling policy.
    #[must_use]
    pub const fn completion_poll_policy(self) -> CompletionPollPolicy {
        self.common.poll_policy
    }

    /// Configure bounded transient `fastrpc_mmap` retries on secondary arenas.
    #[must_use]
    pub const fn with_mmap_retry_policy(mut self, policy: MmapRetryPolicy) -> Self {
        self.mmap_retry_policy = policy;
        self
    }

    /// Configured `fastrpc_mmap` retry policy.
    #[must_use]
    pub const fn mmap_retry_policy(self) -> MmapRetryPolicy {
        self.mmap_retry_policy
    }

    /// Append a trailing 4 KiB DDR guard page (`HTP_DDR_GUARD_BYTES`) to mapped allocations.
    #[must_use]
    pub const fn with_ddr_guard_page(mut self, enabled: bool) -> Self {
        self.ddr_guard_page = enabled;
        self
    }

    /// Whether mapped DDR allocations append a 4 KiB trailing guard page.
    #[must_use]
    pub const fn has_ddr_guard_page(self) -> bool {
        self.ddr_guard_page
    }

    /// Select the HTP wire ABI generation. Signed native sessions admit `V1GenieX010`.
    #[must_use]
    pub const fn with_abi_version(mut self, abi_version: crate::HtpAbiVersion) -> Self {
        self.abi_version = abi_version;
        self
    }

    /// Configured HTP wire ABI generation.
    #[must_use]
    pub const fn abi_version(self) -> crate::HtpAbiVersion {
        self.abi_version
    }

    /// Explicit opt-in immutable packed-weight payload capacity, excluding padding.
    #[must_use]
    pub const fn resident_weight_bytes(self) -> usize {
        self.resident_weight_bytes
    }

    /// Largest active input-column extent (`K`) for one operation.
    #[must_use]
    pub const fn maximum_columns(self) -> usize {
        self.columns
    }

    /// Largest active output-row extent (`M`) for one operation.
    #[must_use]
    pub const fn maximum_rows(self) -> usize {
        self.common.maximum_rows()
    }

    /// Maximum mapped host allocation across all session arenas, including command, activation, output and weights.
    #[must_use]
    pub const fn allocation_bytes(self) -> usize {
        if let Some((allocations, count)) =
            arena_allocation_bytes_opt(self.columns, self.common.rows, self.resident_weight_bytes)
        {
            let mut total = 0_usize;
            let mut index = 0_usize;
            while index < count {
                total += allocations[index];
                index += 1;
            }
            total
        } else {
            let working = working_allocation(self.columns, self.common.rows);
            (working + self.resident_weight_bytes).next_multiple_of(4096)
        }
    }

    /// Maximum single-attempt writes in the complete session.
    #[must_use]
    pub const fn maximum_operations(self) -> u32 {
        self.common.maximum_operations()
    }

    /// Absolute session allowance including the three-second cleanup reserve.
    #[must_use]
    pub const fn maximum_duration(self) -> Duration {
        self.common.maximum_duration()
    }
}

/// An immutable full-`K` tiled `Q2_0` weight extent owned by one submitter's registry.
#[derive(Clone, Debug)]
pub struct NativeQ2WeightHandle {
    owner: u64,
    arena_index: u16,
    range: Range<usize>,
    columns: usize,
    rows: usize,
    // Only immutable geometry is retained. Every command rebinds addresses,
    // tensor IDs, ABI, pass flags, and its fresh activation and output extents.
    member_descriptors: [u8; MEMBER_DESCRIPTOR_BYTES],
    #[cfg(test)]
    hvx_params: (u8, u32, u32),
    #[cfg(test)]
    hvx_workers: u8,
}

const MEMBER_TENSOR_BYTES: usize = 3 * 56;
const MEMBER_OPERATION_BYTES: usize = 232;
const MEMBER_DESCRIPTOR_BYTES: usize = MEMBER_TENSOR_BYTES + MEMBER_OPERATION_BYTES;

impl NativeQ2WeightHandle {
    /// Zero-based index of the session weight arena (`0..4`) holding this weight extent.
    #[must_use]
    pub const fn arena_index(&self) -> u16 {
        self.arena_index
    }

    /// Exact active input-column count (`K`), always a positive multiple of 128.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Exact active weight-row count (`M`), always a positive multiple of 32.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Exact packed payload size, excluding alignment gaps.
    #[must_use]
    pub const fn packed_bytes(&self) -> usize {
        self.range.end - self.range.start
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Bind all per-packet fields of one admitted resident operation."
    )]
    fn write_member(
        &self,
        bytes: &mut [u8],
        abi_version: crate::HtpAbiVersion,
        weight_desc: usize,
        op_desc: usize,
        ti_base: u16,
        weight_bi: u16,
        weight_offset: usize,
        act_offset: usize,
        out_offset: usize,
    ) -> Result<(), Error> {
        let op_id = crate::HtpOpCode::MulMat
            .wire_id(abi_version)
            .ok_or(Error::Contract)?;
        let weight_offset = u64::try_from(weight_offset).map_err(|_| Error::Contract)?;
        let act_offset = u64::try_from(act_offset).map_err(|_| Error::Contract)?;
        let out_offset = u64::try_from(out_offset).map_err(|_| Error::Contract)?;
        let (tensors, operation) = self.member_descriptors.split_at(MEMBER_TENSOR_BYTES);
        bytes[weight_desc..weight_desc + MEMBER_TENSOR_BYTES].copy_from_slice(tensors);
        bytes[op_desc..op_desc + MEMBER_OPERATION_BYTES].copy_from_slice(operation);
        for (descriptor, offset, tensor_index) in [
            (weight_desc, weight_offset, ti_base),
            (weight_desc + 56, act_offset, ti_base + 1),
            (weight_desc + 2 * 56, out_offset, ti_base + 2),
        ] {
            write_u64_le(bytes, descriptor, offset);
            write_u16_le(bytes, descriptor + 22, tensor_index);
        }
        write_u16_le(bytes, weight_desc + 20, weight_bi);
        write_u32_le(bytes, op_desc, op_id);
        write_u16_le(bytes, op_desc + 200, ti_base);
        write_u16_le(bytes, op_desc + 202, ti_base + 1);
        write_u16_le(bytes, op_desc + 220, ti_base + 2);
        Ok(())
    }
}

/// Metadata-only append-only allocator for one submitter's native `Q2_0` weight arenas.
#[derive(Clone, Copy)]
pub struct NativeQ2WeightRegistry {
    owner: u64,
    capacities: [usize; NATIVE_Q2_MAX_WEIGHT_ARENAS],
    used: [usize; NATIVE_Q2_MAX_WEIGHT_ARENAS],
    arena_count: usize,
    active_arena: usize,
    total_used: usize,
    profile: crate::HtpArchProfile,
}

impl NativeQ2WeightRegistry {
    /// Create one independent owner with an explicitly admitted payload bound
    /// using the default `v81` HTP hardware profile.
    ///
    /// # Errors
    /// Rejects capacity above `NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES`.
    pub fn new(capacity_bytes: usize) -> Result<Self, Error> {
        let (capacities, arena_count) = arena_capacities(capacity_bytes).ok_or(Error::Contract)?;
        Self::from_arena_capacities_for_profile(
            capacities,
            arena_count,
            crate::HtpArchProfile::v81(),
        )
    }

    /// Create one independent owner over an explicit mapped arena slice and hardware profile
    /// (used when partial secondary arena allocation truncates mapped arenas on `v73`).
    ///
    /// # Errors
    /// Rejects `arena_count == 0`, `arena_count > NATIVE_Q2_MAX_WEIGHT_ARENAS`, or capacities
    /// whose sum exceeds `NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES`.
    pub fn from_arena_capacities_for_profile(
        mut capacities: [usize; NATIVE_Q2_MAX_WEIGHT_ARENAS],
        arena_count: usize,
        profile: crate::HtpArchProfile,
    ) -> Result<Self, Error> {
        if arena_count == 0 || arena_count > NATIVE_Q2_MAX_WEIGHT_ARENAS {
            return Err(Error::Contract);
        }
        let mut idx = arena_count;
        while idx < NATIVE_Q2_MAX_WEIGHT_ARENAS {
            capacities[idx] = 0;
            idx += 1;
        }
        let total: usize = capacities[..arena_count].iter().copied().sum();
        if total > NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES {
            return Err(Error::Contract);
        }
        Ok(Self {
            owner: NEXT_NATIVE_REGISTRY_OWNER.fetch_add(1, Ordering::Relaxed),
            capacities,
            used: [0; NATIVE_Q2_MAX_WEIGHT_ARENAS],
            arena_count,
            active_arena: 0,
            total_used: 0,
            profile,
        })
    }

    /// Remaining payload extent from the active arena onward, including alignment charged by prior reservations.
    #[must_use]
    pub const fn remaining_bytes(&self) -> usize {
        let mut remaining = 0_usize;
        let mut index = self.active_arena;
        while index < self.arena_count {
            remaining += self.capacities[index].saturating_sub(self.used[index]);
            index += 1;
        }
        remaining
    }

    /// Returns `true` iff every chunk in `chunk_byte_sizes` (in reservation order)
    /// fits across the remaining arenas with 128-byte alignment padding.
    #[must_use]
    pub fn can_reserve_chunks(&self, chunk_byte_sizes: &[usize]) -> bool {
        let mut arena_idx = self.active_arena;
        let mut used = self.used;
        for &weight_bytes in chunk_byte_sizes {
            let mut placed = false;
            while arena_idx < self.arena_count {
                let start = used[arena_idx].next_multiple_of(128);
                let Some(end) = start.checked_add(weight_bytes) else {
                    return false;
                };
                if end <= self.capacities[arena_idx] {
                    used[arena_idx] = end;
                    placed = true;
                    break;
                }
                arena_idx += 1;
            }
            if !placed {
                return false;
            }
        }
        true
    }

    /// Validate and reserve one immutable, 128-byte-aligned packed-weight extent.
    ///
    /// # Errors
    /// Rejects malformed geometry or nonfinite packed `FP16` scales before reservation.
    pub fn prepare(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        validate_weights(
            NATIVE_Q2_MAX_COLUMNS,
            NATIVE_Q2_MAX_ROWS,
            columns,
            rows,
            weights,
        )?;
        self.prepare_validated(columns, rows, weights.len())
    }

    /// Reserve one immutable, 128-byte-aligned packed-weight extent whose
    /// geometry and `FP16` scales have already been validated.
    pub(crate) fn prepare_validated(
        &mut self,
        columns: usize,
        rows: usize,
        weight_bytes: usize,
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        let hvx_params = hvx_mv_params_for_profile(self.profile, columns, rows)?;
        let hvx_workers =
            u8::try_from(self.profile.hvx_workers.max(1)).map_err(|_| Error::Contract)?;
        let mut arena_idx = self.active_arena;
        while arena_idx < self.arena_count {
            let start = self.used[arena_idx].next_multiple_of(128);
            let end = start.checked_add(weight_bytes).ok_or(Error::Contract)?;
            if end <= self.capacities[arena_idx] {
                let arena_index = u16::try_from(arena_idx).map_err(|_| Error::Contract)?;
                let member_descriptors = prepare_member_descriptors(
                    columns,
                    rows,
                    weight_bytes,
                    hvx_params,
                    hvx_workers,
                )?;
                self.active_arena = arena_idx;
                self.used[arena_idx] = end;
                self.total_used = self.used.iter().sum();
                return Ok(Some(NativeQ2WeightHandle {
                    owner: self.owner,
                    arena_index,
                    range: start..end,
                    columns,
                    rows,
                    member_descriptors,
                    #[cfg(test)]
                    hvx_params,
                    #[cfg(test)]
                    hvx_workers,
                }));
            }
            arena_idx += 1;
        }
        Ok(None)
    }

    /// Total bytes across all immutable arenas currently populated (including internal alignment padding).
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.total_used
    }

    /// Bytes of the specified arena (`0..NATIVE_Q2_MAX_WEIGHT_ARENAS`) currently populated.
    #[must_use]
    pub const fn arena_used_bytes(&self, arena_index: usize) -> usize {
        if arena_index < NATIVE_Q2_MAX_WEIGHT_ARENAS {
            self.used[arena_index]
        } else {
            0
        }
    }

    /// Recover an owner-checked byte range inside this registry's arena.
    ///
    /// # Errors
    /// Rejects handles issued by any other registry, including earlier sessions.
    pub fn range(&self, handle: &NativeQ2WeightHandle) -> Result<Range<usize>, Error> {
        let arena_idx = usize::from(handle.arena_index);
        if self.owner != handle.owner
            || arena_idx >= self.arena_count
            || handle.range.end > self.used[arena_idx]
            || handle.range.end > self.capacities[arena_idx]
        {
            return Err(Error::Contract);
        }
        Ok(handle.range.clone())
    }
}

/// Terminal native `Q2_0` session report with the same explicit lifetime observations.
pub type NativeQ2ProjectionReport = Q2ProjectionReport;

/// Synchronous full-`K` 1-op native `HTP_TYPE_Q2_0` projection submission.
pub trait NativeQ2Submitter {
    /// Configure the HTP wire ABI generation for subsequent descriptor writes.
    ///
    /// # Errors
    /// Rejects ABI transitions that the submitter does not explicitly support.
    fn set_abi_version(&mut self, abi_version: crate::HtpAbiVersion) -> Result<(), Error> {
        abi_version.require_signed_native_q2()
    }

    /// Remaining writes in the actual borrowed native session, when known.
    fn remaining_operations(&self) -> Option<u64> {
        None
    }

    /// Remaining optional immutable host-mapped weight capacity, including padding.
    fn residency_capacity_bytes(&self) -> usize {
        0
    }

    /// Whether every chunk in `chunk_byte_sizes` (in reservation order) fits across
    /// the remaining resident weight arenas including alignment padding.
    fn can_reserve_chunks(&self, chunk_byte_sizes: &[usize]) -> bool {
        chunk_byte_sizes
            .iter()
            .copied()
            .try_fold(0_usize, usize::checked_add)
            .is_some_and(|total| total <= self.residency_capacity_bytes())
    }

    /// Copy immutable tiled `Q2_0` weights into an optional session-owned arena once.
    ///
    /// # Errors
    /// Malformed weights or an expired/faulted native session reject explicitly.
    fn prepare_weights(
        &mut self,
        _columns: usize,
        _rows: usize,
        _weights: &[u8],
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        Ok(None)
    }

    /// Whether fresh resident weights can be initialized directly in their admitted arena.
    fn supports_in_place_weight_preparation(&self) -> bool {
        false
    }

    /// Initialize one fresh, exact-length resident extent without an intermediate copy.
    ///
    /// The synchronous callback receives only the new extent and cannot retain its borrow.
    /// Geometry and capacity are checked before calling it. A handle is published only
    /// after the callback succeeds and every packed scale has been validated. Unsupported
    /// submitters return `None` without calling the callback; callers should check
    /// [`Self::supports_in_place_weight_preparation`] before selecting this path.
    ///
    /// # Errors
    /// Invalid geometry, callback failure, malformed weights or a faulted session reject.
    fn prepare_weights_in_place(
        &mut self,
        _columns: usize,
        _rows: usize,
        _initialize: &mut dyn FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        Ok(None)
    }

    /// Submit a previously prepared immutable extent without copying its weights.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles and submission failures reject;
    /// native failures permanently close the session with no CPU replay.
    fn submit_resident(
        &mut self,
        _handle: &NativeQ2WeightHandle,
        _activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        output.fill(f32::NAN);
        Err(Error::Contract)
    }

    /// Submit one resident projection and retain finite-output evidence.
    ///
    /// Arbitrary submitters retain the conservative scan. Native sessions reuse
    /// their checked copy's result. Consume the evidence against the original
    /// destination before publishing output or successful operation statistics.
    ///
    /// # Errors
    /// Propagates submission failures and rejects nonfinite output.
    fn submit_resident_validated<'a>(
        &mut self,
        handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &'a mut [f32],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 1>, Error> {
        self.submit_resident(handle, activation, output)?;
        NativeQ2ValidatedOutputs::validate([output])
    }

    /// Submit two resident `HTP_TYPE_Q2_0` projections sharing one `F32`
    /// activation vector in a single 2-op DSP queue submission.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched input columns or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_batch2(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 2],
        _activation: &[f32],
        mut outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        for output in &mut outputs {
            output.fill(f32::NAN);
        }
        Err(Error::Contract)
    }

    /// Submit two sibling projections and retain exact-destination finite evidence.
    ///
    /// # Errors
    /// Propagates submission failures and rejects nonfinite output in either member.
    fn submit_resident_batch2_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activation: &[f32],
        outputs: [&'a mut [f32]; 2],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 2>, Error> {
        let [out0, out1] = outputs;
        self.submit_resident_batch2(handles, activation, [&mut *out0, &mut *out1])?;
        NativeQ2ValidatedOutputs::validate([out0, out1])
    }

    /// Submit three resident `HTP_TYPE_Q2_0` projections sharing one `F32`
    /// activation vector in a single 3-op DSP queue submission.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched input columns or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_batch3(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 3],
        _activation: &[f32],
        mut outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        for output in &mut outputs {
            output.fill(f32::NAN);
        }
        Err(Error::Contract)
    }

    /// Submit three sibling projections and retain exact-destination finite evidence.
    ///
    /// # Errors
    /// Propagates submission failures and rejects nonfinite output in any member.
    fn submit_resident_batch3_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        outputs: [&'a mut [f32]; 3],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 3>, Error> {
        let [out0, out1, out2] = outputs;
        self.submit_resident_batch3(handles, activation, [&mut *out0, &mut *out1, &mut *out2])?;
        NativeQ2ValidatedOutputs::validate([out0, out1, out2])
    }

    /// Largest resident token group executed in exactly one queue write.
    ///
    /// Return 1, 2, 3, 4, 8 or 10. The original 2, 3, 4 and 8 widths through
    /// that limit must each have a single-packet implementation. A limit of 10
    /// additionally opts into both 6 and 10. Other values select the conservative
    /// scalar path, as does the default for arbitrary submitters.
    fn maximum_resident_token_batch(&self) -> usize {
        1
    }

    /// Submit two resident `HTP_TYPE_Q2_0` projections with per-operation `F32`
    /// activation vectors in a single 2-op DSP queue submission.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched input columns or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_multi2(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 2],
        _activations: [&[f32]; 2],
        mut outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        for output in &mut outputs {
            output.fill(f32::NAN);
        }
        Err(Error::Contract)
    }

    /// Submit three resident `HTP_TYPE_Q2_0` projections with per-operation `F32`
    /// activation vectors in a single 3-op DSP queue submission.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched input columns or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_multi3(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 3],
        _activations: [&[f32]; 3],
        mut outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        for output in &mut outputs {
            output.fill(f32::NAN);
        }
        Err(Error::Contract)
    }

    /// Submit four resident `HTP_TYPE_Q2_0` projections with per-operation `F32`
    /// activation vectors in a single 4-op DSP queue submission.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched input columns or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_multi4(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 4],
        _activations: [&[f32]; 4],
        mut outputs: [&mut [f32]; 4],
    ) -> Result<(), Error> {
        for output in &mut outputs {
            output.fill(f32::NAN);
        }
        Err(Error::Contract)
    }

    /// Submit six independent resident projections in one packet.
    ///
    /// # Errors
    /// Rejects unsupported sessions, invalid members and failed submissions.
    fn submit_resident_multi6(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 6],
        _activations: [&[f32]; 6],
        outputs: [&mut [f32]; 6],
    ) -> Result<(), Error> {
        for output in outputs {
            output.fill(f32::NAN);
        }
        Err(Error::Contract)
    }

    /// Submit ten independent resident projections in one packet.
    ///
    /// # Errors
    /// Rejects unsupported sessions, invalid members and failed submissions.
    fn submit_resident_multi10(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 10],
        _activations: [&[f32]; 10],
        outputs: [&mut [f32]; 10],
    ) -> Result<(), Error> {
        for output in outputs {
            output.fill(f32::NAN);
        }
        Err(Error::Contract)
    }

    /// Submit eight resident `HTP_TYPE_Q2_0` projections with per-operation `F32`
    /// activation vectors in a single 8-op DSP queue submission (or two 4-op
    /// submissions when the submitter only implements 4-op batching).
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched input columns or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_multi8(
        &mut self,
        handles: [&NativeQ2WeightHandle; 8],
        activations: [&[f32]; 8],
        outputs: [&mut [f32]; 8],
    ) -> Result<(), Error> {
        let [o0, o1, o2, o3, o4, o5, o6, o7] = outputs;
        self.submit_resident_multi4(
            [handles[0], handles[1], handles[2], handles[3]],
            [
                activations[0],
                activations[1],
                activations[2],
                activations[3],
            ],
            [o0, o1, o2, o3],
        )?;
        self.submit_resident_multi4(
            [handles[4], handles[5], handles[6], handles[7]],
            [
                activations[4],
                activations[5],
                activations[6],
                activations[7],
            ],
            [o4, o5, o6, o7],
        )
    }

    /// Submit a fused 3-operation `ffn_gate` + `ffn_up` + `HTP_OP_GLU_SWIGLU`
    /// chain in a single DSP queue submission with VTCM intermediate residency.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched dimensions or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_ffn_swiglu(
        &mut self,
        _gate_handle: &NativeQ2WeightHandle,
        _up_handle: &NativeQ2WeightHandle,
        _activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        output.fill(f32::NAN);
        Err(Error::Contract)
    }

    /// Submit two tokens of fused `ffn_gate` + `ffn_up` + `HTP_OP_GLU_SWIGLU`
    /// chains in a single 6-operation DSP queue submission with per-token VTCM
    /// intermediate residency (or two 3-op submissions when the submitter only
    /// implements single-token fused FFN `SwiGLU`).
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched dimensions or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_ffn_swiglu_multi2(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activations: [&[f32]; 2],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        let [o0, o1] = outputs;
        self.submit_resident_ffn_swiglu(gate_handle, up_handle, activations[0], o0)?;
        self.submit_resident_ffn_swiglu(gate_handle, up_handle, activations[1], o1)
    }

    /// Submit a full intra-layer FFN chain (`[gate_handle, up_handle, down_handle]`:
    /// `ffn_gate` + `ffn_up` + `HTP_OP_GLU_SWIGLU` + optional `HTP_OP_HADAMARD` +
    /// `ffn_down` + optional `HTP_OP_ADD` residual) with VTCM intermediate residency chaining.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched dimensions or
    /// submission failures reject and close the session with no CPU replay.
    fn submit_resident_ffn_chain(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 3],
        _activation: &[f32],
        _residual: Option<&[f32]>,
        _hadamard_block_size: Option<u32>,
        output: &mut [f32],
    ) -> Result<(), Error> {
        output.fill(f32::NAN);
        Err(Error::Contract)
    }

    /// Whether two full FFN chains execute in exactly one native queue write.
    ///
    /// The default sequential fallback returns false so callers retain exact
    /// queue accounting for arbitrary submitters.
    fn supports_ffn_chain_multi2(&self) -> bool {
        false
    }

    /// Whether a full intra-layer FFN chain with an inline `F32` `ffn_down`
    /// rank-one `LoRA` A dot side-branch is supported in one native queue packet.
    fn supports_ffn_chain_lora(&self) -> bool {
        false
    }

    /// Whether a full intra-layer FFN chain with an inline `F32` `ffn_down`
    /// multi-rank `LoRA` A dot side-branch (`1..=16`) is supported in one native
    /// queue packet.
    fn supports_ffn_chain_multi_lora(&self, _max_rank: usize) -> bool {
        false
    }

    /// Submit a full intra-layer FFN chain (`[gate_handle, up_handle, down_handle]`)
    /// with an inline `F32` `ffn_down` rank-one `LoRA` A dot side-branch
    /// (`lora_a · SwiGLU(gate(x), up(x))`), returning the single finite scalar
    /// dot product alongside the `hidden`-length `output`.
    ///
    /// # Errors
    /// Unsupported residency, foreign handles, mismatched dimensions,
    /// nonfinite values or submission failures reject and close the session with
    /// no CPU replay.
    fn submit_resident_ffn_chain_lora(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 3],
        _activation: &[f32],
        _residual: Option<&[f32]>,
        _hadamard_block_size: Option<u32>,
        _lora_a: &[f32],
        output: &mut [f32],
    ) -> Result<f32, Error> {
        output.fill(f32::NAN);
        Err(Error::Contract)
    }

    /// Submit a full intra-layer FFN chain (`[gate_handle, up_handle, down_handle]`)
    /// with an inline `F32` `ffn_down` multi-rank `LoRA` A dot side-branch
    /// (`lora_a_rows[r] · SwiGLU(gate(x), up(x))`), writing all `R` (`1..=16`)
    /// finite dot products into `lora_dots` alongside the `hidden`-length `output`.
    ///
    /// # Errors
    /// Unsupported residency, rank outside `1..=16`, foreign handles, mismatched
    /// dimensions, nonfinite values or submission failures reject and close the
    /// session with no CPU replay.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep full FFN chain handles, inputs, multi-rank LoRA A rows, dot outputs and chain output together"
    )]
    fn submit_resident_ffn_chain_multi_lora(
        &mut self,
        _handles: [&NativeQ2WeightHandle; 3],
        _activation: &[f32],
        _residual: Option<&[f32]>,
        _hadamard_block_size: Option<u32>,
        _lora_a_rows: &[&[f32]],
        lora_dots: &mut [f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        lora_dots.fill(f32::NAN);
        output.fill(f32::NAN);
        Err(Error::Contract)
    }

    /// Submit two ordered full FFN chains in one bounded native queue packet.
    ///
    /// The member chains retain the single-token arithmetic and VTCM flags.
    /// Custom submitters default to two sequential chains.
    ///
    /// # Errors
    /// Any failure invalidates both outputs; native sessions remain terminal.
    fn submit_resident_ffn_chain_multi2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activations: [&[f32]; 2],
        residuals: [Option<&[f32]>; 2],
        hadamard_block_size: Option<u32>,
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        let [out0, out1] = outputs;
        let result = (|| {
            self.submit_resident_ffn_chain(
                handles,
                activations[0],
                residuals[0],
                hadamard_block_size,
                out0,
            )?;
            self.submit_resident_ffn_chain(
                handles,
                activations[1],
                residuals[1],
                hadamard_block_size,
                out1,
            )
        })();
        if result.is_err() {
            out0.fill(f32::NAN);
            out1.fill(f32::NAN);
        }
        result
    }

    /// Reported Hexagon HTP ISA version (`81` on X2, `73` on X1).
    fn htp_architecture(&self) -> u32 {
        81
    }

    /// Eagerly clean and seal populated resident weight arenas to `PoC` during
    /// load so Token 0 TTFT does not stall on multi-gigabyte cache flushes.
    ///
    /// # Errors
    /// Rejects and faults the session if any arena cache clean or remap fails.
    fn seal_and_flush_resident_arenas(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// Read back the already-packed `HTP_TYPE_Q2_0` bytes of a resident handle
    /// so cache saving can persist arenas without re-packing every tensor.
    ///
    /// # Errors
    /// Returns `Error::Contract` when unsupported, for foreign handles, or when
    /// `dst.len() != handle.packed_bytes()`.
    fn read_resident_weight_bytes(
        &self,
        _handle: &NativeQ2WeightHandle,
        _dst: &mut [u8],
    ) -> Result<(), Error> {
        Err(Error::Contract)
    }

    /// Submit tiled `HTP_TYPE_Q2_0` weights (`[columns, rows]`) and one `F32`
    /// activation vector (`[columns]`) in a single DSP operation.
    ///
    /// # Errors
    /// Any refusal, malformed output or deadline permanently closes this
    /// session and retains uncertain native owners until supervised exit.
    fn submit(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error>;
}

impl<S: NativeQ2Submitter + ?Sized> NativeQ2Submitter for &mut S {
    fn set_abi_version(&mut self, abi_version: crate::HtpAbiVersion) -> Result<(), Error> {
        (**self).set_abi_version(abi_version)
    }

    fn htp_architecture(&self) -> u32 {
        (**self).htp_architecture()
    }

    fn maximum_resident_token_batch(&self) -> usize {
        (**self).maximum_resident_token_batch()
    }

    fn remaining_operations(&self) -> Option<u64> {
        (**self).remaining_operations()
    }

    fn residency_capacity_bytes(&self) -> usize {
        (**self).residency_capacity_bytes()
    }

    fn can_reserve_chunks(&self, chunk_byte_sizes: &[usize]) -> bool {
        (**self).can_reserve_chunks(chunk_byte_sizes)
    }

    fn prepare_weights(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        (**self).prepare_weights(columns, rows, weights)
    }

    fn supports_in_place_weight_preparation(&self) -> bool {
        (**self).supports_in_place_weight_preparation()
    }

    fn prepare_weights_in_place(
        &mut self,
        columns: usize,
        rows: usize,
        initialize: &mut dyn FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        (**self).prepare_weights_in_place(columns, rows, initialize)
    }

    fn submit_resident(
        &mut self,
        handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        (**self).submit_resident(handle, activation, output)
    }

    fn submit_resident_validated<'a>(
        &mut self,
        handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &'a mut [f32],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 1>, Error> {
        (**self).submit_resident_validated(handle, activation, output)
    }

    fn submit_resident_batch2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activation: &[f32],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        (**self).submit_resident_batch2(handles, activation, outputs)
    }

    fn submit_resident_batch2_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activation: &[f32],
        outputs: [&'a mut [f32]; 2],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 2>, Error> {
        (**self).submit_resident_batch2_validated(handles, activation, outputs)
    }

    fn submit_resident_batch3(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        (**self).submit_resident_batch3(handles, activation, outputs)
    }

    fn submit_resident_batch3_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        outputs: [&'a mut [f32]; 3],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 3>, Error> {
        (**self).submit_resident_batch3_validated(handles, activation, outputs)
    }

    fn submit_resident_multi2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activations: [&[f32]; 2],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        (**self).submit_resident_multi2(handles, activations, outputs)
    }

    fn submit_resident_multi3(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activations: [&[f32]; 3],
        outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        (**self).submit_resident_multi3(handles, activations, outputs)
    }

    fn submit_resident_multi4(
        &mut self,
        handles: [&NativeQ2WeightHandle; 4],
        activations: [&[f32]; 4],
        outputs: [&mut [f32]; 4],
    ) -> Result<(), Error> {
        (**self).submit_resident_multi4(handles, activations, outputs)
    }

    fn submit_resident_multi8(
        &mut self,
        handles: [&NativeQ2WeightHandle; 8],
        activations: [&[f32]; 8],
        outputs: [&mut [f32]; 8],
    ) -> Result<(), Error> {
        (**self).submit_resident_multi8(handles, activations, outputs)
    }

    fn submit_resident_multi6(
        &mut self,
        handles: [&NativeQ2WeightHandle; 6],
        activations: [&[f32]; 6],
        outputs: [&mut [f32]; 6],
    ) -> Result<(), Error> {
        (**self).submit_resident_multi6(handles, activations, outputs)
    }

    fn submit_resident_multi10(
        &mut self,
        handles: [&NativeQ2WeightHandle; 10],
        activations: [&[f32]; 10],
        outputs: [&mut [f32]; 10],
    ) -> Result<(), Error> {
        (**self).submit_resident_multi10(handles, activations, outputs)
    }

    fn submit_resident_ffn_swiglu(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        (**self).submit_resident_ffn_swiglu(gate_handle, up_handle, activation, output)
    }

    fn submit_resident_ffn_swiglu_multi2(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activations: [&[f32]; 2],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        (**self).submit_resident_ffn_swiglu_multi2(gate_handle, up_handle, activations, outputs)
    }

    fn submit_resident_ffn_chain(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        output: &mut [f32],
    ) -> Result<(), Error> {
        (**self).submit_resident_ffn_chain(
            handles,
            activation,
            residual,
            hadamard_block_size,
            output,
        )
    }

    fn supports_ffn_chain_multi2(&self) -> bool {
        (**self).supports_ffn_chain_multi2()
    }

    fn supports_ffn_chain_lora(&self) -> bool {
        (**self).supports_ffn_chain_lora()
    }

    fn supports_ffn_chain_multi_lora(&self, max_rank: usize) -> bool {
        (**self).supports_ffn_chain_multi_lora(max_rank)
    }

    fn submit_resident_ffn_chain_lora(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a: &[f32],
        output: &mut [f32],
    ) -> Result<f32, Error> {
        (**self).submit_resident_ffn_chain_lora(
            handles,
            activation,
            residual,
            hadamard_block_size,
            lora_a,
            output,
        )
    }

    fn submit_resident_ffn_chain_multi_lora(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a_rows: &[&[f32]],
        lora_dots: &mut [f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        (**self).submit_resident_ffn_chain_multi_lora(
            handles,
            activation,
            residual,
            hadamard_block_size,
            lora_a_rows,
            lora_dots,
            output,
        )
    }

    fn submit_resident_ffn_chain_multi2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activations: [&[f32]; 2],
        residuals: [Option<&[f32]>; 2],
        hadamard_block_size: Option<u32>,
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        (**self).submit_resident_ffn_chain_multi2(
            handles,
            activations,
            residuals,
            hadamard_block_size,
            outputs,
        )
    }

    fn seal_and_flush_resident_arenas(&mut self) -> Result<(), Error> {
        (**self).seal_and_flush_resident_arenas()
    }

    fn read_resident_weight_bytes(
        &self,
        handle: &NativeQ2WeightHandle,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        (**self).read_resident_weight_bytes(handle, dst)
    }

    fn submit(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        (**self).submit(columns, rows, weights, activation, output)
    }
}

pub(crate) const fn layout(columns: usize, rows: usize) -> projection::Layout {
    let weights = (rows / 32) * (columns / 64) * 576;
    let activation = 1024;
    let output = (activation + columns * 4).next_multiple_of(128);
    let weights_offset = (output + rows * 4).next_multiple_of(128);
    projection::Layout {
        weights,
        activation,
        output,
        allocation: (weights_offset + weights).next_multiple_of(4096),
    }
}

pub(crate) const fn working_allocation(columns: usize, rows: usize) -> usize {
    let raw = layout(columns, rows).allocation;
    // Both token chains remain live through one correlated response. Reserve
    // command bytes, eight maximum-width F32 regions per token, and (when both
    // FFN dimensions admit LoRA side-branch fusion) the 32-row F32 LoRA A matrix
    // plus 128-byte scalar dot output without inflating small-shape test fixtures.
    let extent = if columns > rows { columns } else { rows };
    let lora_buf = if columns >= 128 && rows >= 128 {
        32 * extent * 4 + 128
    } else {
        0
    };
    let chain = (8192 + 2 * extent * 4 * 8 + lora_buf).next_multiple_of(4096);
    let required = if raw > chain { raw } else { chain };
    if required > NATIVE_Q2_MAX_WORKING_BYTES {
        NATIVE_Q2_MAX_WORKING_BYTES
    } else {
        required
    }
}

// Ten members need up to six buffer descriptors and 10 * (3 * 56 + 232)
// command bytes. All activation and output extents are 128-byte multiples.
// Preserve the admitted mapping, even on small shapes with less headroom.
pub(crate) const fn resident_packet_limit(columns: usize, rows: usize) -> usize {
    if working_allocation(columns, rows) >= 8192 + 10 * (columns + rows) * 4 {
        10
    } else {
        8
    }
}

pub(crate) fn start_wire_for_profile(
    profile: crate::HtpArchProfile,
    queue_id: u64,
    allocation: usize,
) -> Result<[u8; 48], Error> {
    let mut result = compute::start_wire(queue_id);
    let vtcm_request = profile.vtcm_bytes.min(NATIVE_Q2_VTCM_REQUEST_BYTES);
    write_u32_le(&mut result, 16, profile.hvx_workers.max(1));
    write_u32_le(&mut result, 20, 1);
    write_u32_le(&mut result, 24, vtcm_request);
    write_u32_le(&mut result, 40, HMX_Q2_POWER_MODE_BURST);
    write_u64_le(
        &mut result,
        32,
        u64::try_from(allocation).map_err(|_| Error::Contract)?,
    );
    Ok(result)
}

/// Specialization of `htp_kparams_solve_matmul` (`0x1800282F0`) and
/// `htp_kparams_solve_hvx_mv` (`0x1800322DC` + `0x180029EB0`) at pinned
/// `19cce691` for `src0 = HTP_TYPE_Q2_0 (42)`, `src1 = F32`, `dst = F32`,
/// `N = 1`, parameterized by the opened HTP architecture's HVX worker count
/// and VTCM capacity (`v81`: 8 HVX, 2/4 MiB VTCM; `v73`: 4 HVX, 2 MiB VTCM).
///
/// Returns `(n_prefetch, src1_row_size, vtcm_size)`.
pub(crate) fn hvx_mv_params_for_profile(
    profile: crate::HtpArchProfile,
    columns: usize,
    rows: usize,
) -> Result<(u8, u32, u32), Error> {
    if columns == 0
        || columns > NATIVE_Q2_MAX_COLUMNS
        || !columns.is_multiple_of(128)
        || rows == 0
        || rows > NATIVE_Q2_MAX_ROWS
        || !rows.is_multiple_of(32)
    {
        return Err(Error::Contract);
    }
    // Lift the 2 MiB cap for K <= 6144 on v81 (7 MiB VTCM unlocks n_prefetch=8..16),
    // while keeping v73 capped at 2 MiB via `profile.vtcm_bytes`.
    let desired_vtcm = if profile.architecture >= 81 || columns > 6144 {
        NATIVE_Q2_VTCM_REQUEST_BYTES
    } else {
        HMX_Q2_VTCM_REQUEST_BYTES
    };
    let vtcm_request = desired_vtcm.min(profile.vtcm_bytes);
    let vtcm_budget = usize::try_from(vtcm_request.saturating_sub(crate::HTP_VTCM_GUARD_BYTES))
        .map_err(|_| Error::Contract)?;
    let n_threads = usize::try_from(profile.hvx_workers.max(1)).map_err(|_| Error::Contract)?;
    let k_groups = ((columns + 127) >> 5) & !3;
    let src1_row_size = k_groups * 1280;
    let k_tiles = (columns + 63) >> 6;
    let dst_row_bytes = rows * 4;
    let src1_vtcm = src1_row_size.next_multiple_of(256);
    let dst_vtcm = dst_row_bytes.div_ceil(n_threads).next_multiple_of(128) * n_threads;
    let act_vtcm = (columns * 4).next_multiple_of(512);
    let mut n_prefetch = 16_usize;
    while n_prefetch > 0 {
        let src0_vtcm = (n_prefetch * k_tiles * 640).next_multiple_of(256) * n_threads;
        let total_vtcm = src1_vtcm + (dst_vtcm + src0_vtcm).max(act_vtcm);
        if total_vtcm <= vtcm_budget {
            return Ok((
                u8::try_from(n_prefetch).map_err(|_| Error::Contract)?,
                u32::try_from(src1_row_size).map_err(|_| Error::Contract)?,
                u32::try_from(total_vtcm).map_err(|_| Error::Contract)?,
            ));
        }
        n_prefetch >>= 1;
    }
    Err(Error::Contract)
}

pub(crate) fn validate_inputs(
    maximum_columns: usize,
    maximum_rows: usize,
    columns: usize,
    rows: usize,
    weights: &[u8],
    activation: &[f32],
    outputs: usize,
) -> Result<(), Error> {
    validate_weights(maximum_columns, maximum_rows, columns, rows, weights)?;
    validate_activation(
        maximum_columns,
        maximum_rows,
        columns,
        rows,
        activation,
        outputs,
    )
}

#[inline]
pub(crate) fn is_finite_f32_slice(values: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    const EXP_STEP: u32 = 0x0080_0000;
    const SIGN_BIT: u32 = 0x8000_0000;

    let (chunks, tail) = values.as_chunks::<16>();
    let mut m0 = 0_u32;
    let mut m1 = 0_u32;
    let mut m2 = 0_u32;
    let mut m3 = 0_u32;
    for chunk in chunks {
        m0 |= (chunk[0].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[1].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[2].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[3].to_bits() & EXP_MASK).wrapping_add(EXP_STEP);
        m1 |= (chunk[4].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[5].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[6].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[7].to_bits() & EXP_MASK).wrapping_add(EXP_STEP);
        m2 |= (chunk[8].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[9].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[10].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[11].to_bits() & EXP_MASK).wrapping_add(EXP_STEP);
        m3 |= (chunk[12].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[13].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[14].to_bits() & EXP_MASK).wrapping_add(EXP_STEP)
            | (chunk[15].to_bits() & EXP_MASK).wrapping_add(EXP_STEP);
    }
    let mut tail_mask = (m0 | m1) | (m2 | m3);
    for &value in tail {
        tail_mask |= (value.to_bits() & EXP_MASK).wrapping_add(EXP_STEP);
    }
    (tail_mask & SIGN_BIT) == 0
}

pub(crate) const fn validate_activation_dimensions(
    maximum_columns: usize,
    maximum_rows: usize,
    columns: usize,
    rows: usize,
    activation_len: usize,
    outputs: usize,
) -> Result<(), Error> {
    if columns == 0
        || columns > maximum_columns
        || !columns.is_multiple_of(128)
        || rows == 0
        || rows > maximum_rows
        || !rows.is_multiple_of(32)
        || activation_len != columns
        || outputs != rows
    {
        return Err(Error::Contract);
    }
    Ok(())
}

pub(crate) fn validate_activation(
    maximum_columns: usize,
    maximum_rows: usize,
    columns: usize,
    rows: usize,
    activation: &[f32],
    outputs: usize,
) -> Result<(), Error> {
    validate_activation_dimensions(
        maximum_columns,
        maximum_rows,
        columns,
        rows,
        activation.len(),
        outputs,
    )?;
    if !is_finite_f32_slice(activation) {
        return Err(Error::Contract);
    }
    Ok(())
}

#[inline]
fn tile_scales_valid(scales: &[u8]) -> bool {
    const EXP_MASK: u64 = 0x7c00_7c00_7c00_7c00;
    const EXP_STEP: u64 = 0x0400_0400_0400_0400;
    const SIGN_BITS: u64 = 0x8000_8000_8000_8000;

    let mut mask = 0_u64;
    for chunk in scales.as_chunks::<8>().0 {
        let word = u64::from_le_bytes(*chunk);
        mask |= (word & EXP_MASK).wrapping_add(EXP_STEP);
    }
    (mask & SIGN_BITS) == 0
}

pub(crate) const fn packed_weight_bytes(
    maximum_columns: usize,
    maximum_rows: usize,
    columns: usize,
    rows: usize,
) -> Result<usize, Error> {
    if columns == 0
        || columns > maximum_columns
        || !columns.is_multiple_of(128)
        || rows == 0
        || rows > maximum_rows
        || !rows.is_multiple_of(32)
    {
        return Err(Error::Contract);
    }
    let bytes = layout(columns, rows).weights;
    if bytes > NATIVE_Q2_MAX_WEIGHT_BYTES {
        return Err(Error::Contract);
    }
    Ok(bytes)
}

pub(crate) fn validate_weights(
    maximum_columns: usize,
    maximum_rows: usize,
    columns: usize,
    rows: usize,
    weights: &[u8],
) -> Result<(), Error> {
    if weights.len() != packed_weight_bytes(maximum_columns, maximum_rows, columns, rows)?
        || weights
            .as_chunks::<576>()
            .0
            .iter()
            .any(|tile| !tile_scales_valid(&tile[512..]))
    {
        return Err(Error::Contract);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Forwards explicit HTP profile alongside the 7-parameter Q2 frame layout"
)]
pub(crate) fn image_for_profile(
    profile: crate::HtpArchProfile,
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    columns: usize,
    rows: usize,
    weights: &[u8],
    activation: &[f32],
) -> Result<projection::Layout, Error> {
    let active = layout(columns, rows);
    if weights.len() != active.weights || bytes.len() < active.allocation {
        return Err(Error::Contract);
    }
    let weights_offset = (active.output + rows * 4).next_multiple_of(128);
    let hvx_workers = u8::try_from(profile.hvx_workers.max(1)).map_err(|_| Error::Contract)?;
    write_frame(
        bytes,
        base,
        bytes.len(),
        fd,
        columns,
        rows,
        weights_offset,
        active,
        activation,
        hvx_mv_params_for_profile(profile, columns, rows)?,
        hvx_workers,
        abi_version,
    )?;
    bytes[weights_offset..weights_offset + weights.len()].copy_from_slice(weights);
    Ok(active)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HtpBufferDesc {
    pub(crate) base: u64,
    pub(crate) size: usize,
    pub(crate) fd: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct ResidentLayout {
    pub(crate) output: usize,
    pub(crate) n_bufs: u32,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Forwards explicit HTP ABI version alongside the 7-parameter resident Q2 frame layout"
)]
pub(crate) fn image_resident(
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    handle: &NativeQ2WeightHandle,
    activation: &[f32],
) -> Result<ResidentLayout, Error> {
    let allocation = bytes.len();
    let active = layout(handle.columns, handle.rows);
    if handle.packed_bytes() != active.weights || activation.len() != handle.columns {
        return Err(Error::Contract);
    }
    let (weight_offset, extra) = if handle.arena_index == 0 {
        let weight_offset = arena_start
            .checked_add(handle.range.start)
            .ok_or(Error::Contract)?;
        let weight_end = arena_start
            .checked_add(handle.range.end)
            .ok_or(Error::Contract)?;
        if weight_end > allocation {
            return Err(Error::Contract);
        }
        (weight_offset, None)
    } else {
        let extra = extra_arenas
            .get(usize::from(handle.arena_index - 1))
            .ok_or(Error::Contract)?;
        if handle.range.end > extra.size {
            return Err(Error::Contract);
        }
        (handle.range.start, Some(extra))
    };
    let working = bytes.get_mut(..arena_start).ok_or(Error::Contract)?;
    let act_bytes = handle.columns * 4;
    let out_bytes = handle.rows * 4;
    if active.output + out_bytes > working.len() {
        return Err(Error::Contract);
    }
    working[..1024].fill(0);
    write_u64_le(working, 0, base);
    write_u64_le(
        working,
        8,
        u64::try_from(allocation).map_err(|_| Error::Contract)?,
    );
    write_u32_le(working, 20, fd);
    if let Some(extra) = extra {
        write_u64_le(working, 24, extra.base);
        write_u64_le(
            working,
            32,
            u64::try_from(extra.size).map_err(|_| Error::Contract)?,
        );
        write_u32_le(working, 44, extra.fd);
    }
    let weight_bi = u16::from(extra.is_some());
    let n_bufs = weight_bi + 1;
    let tensors_base = usize::from(n_bufs) * 24;
    handle.write_member(
        working,
        abi_version,
        tensors_base,
        tensors_base + MEMBER_TENSOR_BYTES,
        0,
        weight_bi,
        weight_offset,
        active.activation,
        active.output,
    )?;
    copy_f32_to_le_bytes(
        &mut working[active.activation..active.activation + act_bytes],
        activation,
    );
    working[active.output..active.output + out_bytes]
        .as_chunks_mut::<4>()
        .0
        .fill(0x7fc0_ae51_u32.to_le_bytes());
    Ok(ResidentLayout {
        output: active.output,
        n_bufs: u32::from(n_bufs),
    })
}

#[derive(Clone, Copy)]
pub(crate) struct BatchLayout<const B: usize> {
    pub(crate) output_offsets: [usize; B],
    pub(crate) output_end: usize,
    pub(crate) n_bufs: u32,
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "Forwards explicit HTP ABI version alongside the 7-parameter batch resident Q2 frame layout"
)]
pub(crate) fn image_batch_resident<const B: usize>(
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    handles: [&NativeQ2WeightHandle; B],
    activation: &[f32],
) -> Result<BatchLayout<B>, Error> {
    if !matches!(B, 2 | 3) {
        return Err(Error::Contract);
    }
    image_multi_resident(
        abi_version,
        bytes,
        base,
        fd,
        arena_start,
        extra_arenas,
        handles,
        [activation; B],
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Forwards explicit HTP ABI version alongside the 7-parameter multi-resident Q2 frame layout"
)]
pub(crate) fn image_multi_resident<const B: usize>(
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    handles: [&NativeQ2WeightHandle; B],
    activations: [&[f32]; B],
) -> Result<BatchLayout<B>, Error> {
    let cmd_pad = match B {
        2..=4 => 2048,
        6 | 8 => 4096,
        10 => 8192,
        _ => return Err(Error::Contract),
    };
    image_multi_resident_with_pad(
        abi_version,
        bytes,
        base,
        fd,
        arena_start,
        extra_arenas,
        handles,
        activations,
        cmd_pad,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep multi-arena batch descriptor assembly and poison region together"
)]
fn image_multi_resident_with_pad<const B: usize>(
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    handles: [&NativeQ2WeightHandle; B],
    activations: [&[f32]; B],
    cmd_pad: usize,
) -> Result<BatchLayout<B>, Error> {
    image_multi_resident_with_pad_inner(
        abi_version,
        bytes,
        base,
        fd,
        arena_start,
        extra_arenas,
        handles,
        activations,
        cmd_pad,
        true,
    )
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "Keep multi-arena batch descriptor assembly and optional poison region together"
)]
fn image_multi_resident_with_pad_inner<const B: usize>(
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    handles: [&NativeQ2WeightHandle; B],
    activations: [&[f32]; B],
    cmd_pad: usize,
    poison_outputs: bool,
) -> Result<BatchLayout<B>, Error> {
    if !matches!(B, 2..=4 | 6 | 8 | 10) || !matches!(cmd_pad, 2048 | 4096 | 8192) {
        return Err(Error::Contract);
    }
    let allocation = bytes.len();
    let columns = handles[0].columns;
    let act_bytes = columns * 4;
    let mut next_offset = cmd_pad;
    let mut act_offsets = [0_usize; B];
    let mut act_copy_member = [false; B];
    for (member, &activation) in activations.iter().enumerate() {
        if activation.len() != columns {
            return Err(Error::Contract);
        }
        if let Some(prev) =
            (0..member).find(|&idx| std::ptr::eq(activations[idx].as_ptr(), activation.as_ptr()))
        {
            act_offsets[member] = act_offsets[prev];
        } else {
            act_offsets[member] = next_offset;
            act_copy_member[member] = true;
            next_offset = (next_offset + act_bytes).next_multiple_of(128);
        }
    }
    let mut next_out = next_offset;
    let mut weight_offsets = [0_usize; B];
    let mut weight_bis = [0_u16; B];
    let mut output_offsets = [0_usize; B];
    let mut batch_extra_arena_indices = [0_u16; B];
    let mut batch_extra_descs = [HtpBufferDesc {
        base: 0,
        size: 0,
        fd: 0,
    }; B];
    let mut extra_buf_count = 0_usize;
    for (member, handle) in handles.into_iter().enumerate() {
        let expected_weights = layout(columns, handle.rows).weights;
        if handle.columns != columns || handle.packed_bytes() != expected_weights {
            return Err(Error::Contract);
        }
        if handle.arena_index == 0 {
            let start = arena_start
                .checked_add(handle.range.start)
                .ok_or(Error::Contract)?;
            let end = arena_start
                .checked_add(handle.range.end)
                .ok_or(Error::Contract)?;
            if end > allocation {
                return Err(Error::Contract);
            }
            weight_offsets[member] = start;
            weight_bis[member] = 0;
        } else {
            let extra_idx = usize::from(handle.arena_index - 1);
            let extra = extra_arenas
                .get(extra_idx)
                .copied()
                .ok_or(Error::Contract)?;
            if handle.range.end > extra.size {
                return Err(Error::Contract);
            }
            let bi = if let Some(pos) = batch_extra_arena_indices[..extra_buf_count]
                .iter()
                .position(|&idx| idx == handle.arena_index)
            {
                u16::try_from(pos + 1).map_err(|_| Error::Contract)?
            } else {
                batch_extra_arena_indices[extra_buf_count] = handle.arena_index;
                batch_extra_descs[extra_buf_count] = extra;
                extra_buf_count += 1;
                u16::try_from(extra_buf_count).map_err(|_| Error::Contract)?
            };
            weight_offsets[member] = handle.range.start;
            weight_bis[member] = bi;
        }
        output_offsets[member] = next_out;
        next_out = (next_out + handle.rows * 4).next_multiple_of(128);
    }
    let output_end = output_offsets[B - 1] + handles[B - 1].rows * 4;
    let working = bytes.get_mut(..arena_start).ok_or(Error::Contract)?;
    if output_end > working.len() {
        return Err(Error::Contract);
    }
    let n_bufs_usize = 1 + extra_buf_count;
    if n_bufs_usize * 24 + B * (3 * 56 + 232) > cmd_pad {
        return Err(Error::Contract);
    }
    let n_bufs = u32::try_from(n_bufs_usize).map_err(|_| Error::Contract)?;
    working[..cmd_pad].fill(0);
    write_u64_le(working, 0, base);
    write_u64_le(
        working,
        8,
        u64::try_from(allocation).map_err(|_| Error::Contract)?,
    );
    write_u32_le(working, 20, fd);
    for (idx, extra) in batch_extra_descs[..extra_buf_count].iter().enumerate() {
        let buf_offset = (idx + 1) * 24;
        write_u64_le(working, buf_offset, extra.base);
        write_u64_le(
            working,
            buf_offset + 8,
            u64::try_from(extra.size).map_err(|_| Error::Contract)?,
        );
        write_u32_le(working, buf_offset + 20, extra.fd);
    }
    let tensors_base = n_bufs_usize * 24;
    let operations_base = tensors_base + B * 3 * 56;
    for (member, handle) in handles.into_iter().enumerate() {
        let ti_base = u16::try_from(member * 3).map_err(|_| Error::Contract)?;
        let weight_desc = tensors_base + (member * 3) * 56;
        let operation_desc = operations_base + member * 232;
        handle.write_member(
            working,
            abi_version,
            weight_desc,
            operation_desc,
            ti_base,
            weight_bis[member],
            weight_offsets[member],
            act_offsets[member],
            output_offsets[member],
        )?;
    }
    for (member, &activation) in activations.iter().enumerate() {
        if !act_copy_member[member] {
            continue;
        }
        let act_offset = act_offsets[member];
        copy_f32_to_le_bytes(&mut working[act_offset..act_offset + act_bytes], activation);
    }
    if poison_outputs {
        working[output_offsets[0]..output_end]
            .as_chunks_mut::<4>()
            .0
            .fill(0x7fc0_ae51_u32.to_le_bytes());
    }
    Ok(BatchLayout {
        output_offsets,
        output_end,
        n_bufs,
    })
}

#[derive(Clone, Copy)]
pub(crate) struct FfnSwigluLayout {
    pub(crate) output_offset: usize,
    pub(crate) output_end: usize,
    pub(crate) n_bufs: u32,
}

/// Build a fused 3-operation `dspqueue` packet (`OP_MUL_MAT(gate)` +
/// `OP_MUL_MAT(up)` + `HTP_OP_GLU_SWIGLU(gate_out, up_out) -> swiglu_out`)
/// with VTCM intermediate residency chaining (`KEEP_DST_IN_VTCM` +
/// `READ_SRC0_FROM_VTCM | READ_SRC1_FROM_VTCM`).
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "Keep 2x Q2_0 MulMat + 1x GluSwiglu descriptor assembly and VTCM pass flags together"
)]
pub(crate) fn image_ffn_swiglu_resident_for_profile(
    profile: crate::HtpArchProfile,
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    gate_handle: &NativeQ2WeightHandle,
    up_handle: &NativeQ2WeightHandle,
    activation: &[f32],
) -> Result<FfnSwigluLayout, Error> {
    let columns = gate_handle.columns;
    let rows = gate_handle.rows;
    if up_handle.columns != columns
        || up_handle.rows != rows
        || activation.len() != columns
        || !rows.is_multiple_of(32)
    {
        return Err(Error::Contract);
    }
    let out_bytes = rows * 4;
    // Chained VTCM flags on Op 0 (gate) and Op 1 (up) when 3 * out_bytes fits inside half of active VTCM (up to 1 MiB).
    let vtcm_chain_budget = usize::try_from(profile.vtcm_bytes / 2)
        .unwrap_or(usize::MAX)
        .min(1_048_576);
    let vtcm_chain = out_bytes.saturating_mul(3) <= vtcm_chain_budget;
    let batch = image_multi_resident_with_pad_inner::<2>(
        abi_version,
        bytes,
        base,
        fd,
        arena_start,
        extra_arenas,
        [gate_handle, up_handle],
        [activation, activation],
        2048,
        !vtcm_chain,
    )?;
    let (swiglu_out_offset, gate_out_offset, up_out_offset, output_end) = if vtcm_chain {
        // Place host-visible swiglu_out immediately after activation; VTCM-only
        // gate_out and up_out sit after output_end and skip poisoning & flush.
        let swiglu_off = (2048 + columns * 4).next_multiple_of(128);
        let out_end = swiglu_off + out_bytes;
        let gate_off = out_end.next_multiple_of(128);
        let up_off = (gate_off + out_bytes).next_multiple_of(128);
        if up_off + out_bytes > arena_start {
            return Err(Error::Contract);
        }
        (swiglu_off, gate_off, up_off, out_end)
    } else {
        let gate_off = batch.output_offsets[0];
        let up_off = batch.output_offsets[1];
        let swiglu_off = batch.output_end.next_multiple_of(128);
        let out_end = swiglu_off + out_bytes;
        if out_end > arena_start {
            return Err(Error::Contract);
        }
        (swiglu_off, gate_off, up_off, out_end)
    };
    let working = bytes.get_mut(..arena_start).ok_or(Error::Contract)?;
    let n_bufs_usize = usize::try_from(batch.n_bufs).map_err(|_| Error::Contract)?;
    // Re-layout tensors (9 descriptors = 504 bytes) and operations (3 descriptors = 696 bytes)
    // inside CMD_PAD (2048 bytes) so n_tensors = 9, n_ops = 3.
    let tensors_base = n_bufs_usize * 24;
    let old_ops_base = tensors_base + 6 * 56;
    let new_ops_base = tensors_base + 9 * 56;
    working.copy_within(old_ops_base..old_ops_base + 2 * 232, new_ops_base);
    working[tensors_base + 6 * 56..new_ops_base].fill(0);
    if vtcm_chain {
        write_u64_le(
            working,
            tensors_base + 2 * 56,
            u64::try_from(gate_out_offset).map_err(|_| Error::Contract)?,
        );
        write_u64_le(
            working,
            tensors_base + 5 * 56,
            u64::try_from(up_out_offset).map_err(|_| Error::Contract)?,
        );
    }
    let matmul_pass = if vtcm_chain {
        crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM
    } else {
        crate::htp_ops::HtpOpPassFlags::NONE
    };
    let glu_pass = if vtcm_chain {
        crate::htp_ops::HtpOpPassFlags::READ_SRC0_FROM_VTCM
            .union(crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM)
    } else {
        crate::htp_ops::HtpOpPassFlags::NONE
    };
    write_u32_le(working, new_ops_base + 4, matmul_pass.bits());
    write_u32_le(working, new_ops_base + 232 + 4, matmul_pass.bits());

    // Shape 1D [rows] F32 vectors as 2D [glu_cols, glu_rows] with glu_rows >= 2 for solve_glu_kparams.
    let (glu_cols, glu_rows) = if rows >= 64 {
        (32_usize, rows / 32)
    } else {
        (rows / 2, 2_usize)
    };
    let glu_cols_u32 = u32::try_from(glu_cols).map_err(|_| Error::Contract)?;
    let glu_rows_u32 = u32::try_from(glu_rows).map_err(|_| Error::Contract)?;
    let glu_kp =
        crate::htp_ops::solve_glu_kparams_for_profile(profile, glu_cols_u32, glu_rows_u32)?;
    let glu_row_bytes = glu_cols * 4;

    for (ti_offset, buf_offset) in [
        (6_u16, gate_out_offset),
        (7_u16, up_out_offset),
        (8_u16, swiglu_out_offset),
    ] {
        let desc = tensors_base + usize::from(ti_offset) * 56;
        write_u64_le(
            working,
            desc,
            u64::try_from(buf_offset).map_err(|_| Error::Contract)?,
        );
        write_u16_le(working, desc + 20, 0);
        write_u16_le(working, desc + 22, ti_offset);
        for (off, val) in [
            (desc + 8, out_bytes),
            (desc + 12, 0),
            (desc + 16, 0), // F32
            (desc + 24, glu_cols),
            (desc + 28, glu_rows),
            (desc + 32, 1),
            (desc + 36, 1),
            (desc + 40, 4),
            (desc + 44, glu_row_bytes),
            (desc + 48, out_bytes),
            (desc + 52, out_bytes),
        ] {
            write_u32_le(
                working,
                off,
                u32::try_from(val).map_err(|_| Error::Contract)?,
            );
        }
    }

    let glu_op_desc = new_ops_base + 2 * 232;
    working[glu_op_desc..glu_op_desc + 232].fill(0);
    let glu_op_id = crate::htp_ops::HtpOpCode::GluSwiglu
        .wire_id(abi_version)
        .ok_or(Error::Contract)?;
    write_u32_le(working, glu_op_desc, glu_op_id);
    write_u32_le(working, glu_op_desc + 4, glu_pass.bits());
    working[glu_op_desc + 72..glu_op_desc + 84].copy_from_slice(&glu_kp);
    working[glu_op_desc + 200..glu_op_desc + 228].fill(0xff);
    write_u16_le(working, glu_op_desc + 200, 6);
    write_u16_le(working, glu_op_desc + 202, 7);
    write_u16_le(working, glu_op_desc + 220, 8);

    working[swiglu_out_offset..output_end]
        .as_chunks_mut::<4>()
        .0
        .fill(0x7fc0_ae51_u32.to_le_bytes());

    Ok(FfnSwigluLayout {
        output_offset: swiglu_out_offset,
        output_end,
        n_bufs: batch.n_bufs,
    })
}

#[derive(Clone, Copy)]
pub(crate) struct FfnSwigluMulti2Layout {
    pub(crate) output_offsets: [usize; 2],
    pub(crate) output_end: usize,
    pub(crate) n_bufs: u32,
}

/// Build a fused 6-operation `dspqueue` packet for two tokens:
/// Token 0 (`OP_MUL_MAT(gate)` + `OP_MUL_MAT(up)` + `HTP_OP_GLU_SWIGLU`) followed
/// by Token 1 (`OP_MUL_MAT(gate)` + `OP_MUL_MAT(up)` + `HTP_OP_GLU_SWIGLU`),
/// with per-token VTCM intermediate residency chaining.
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "Keep 2-token 6-op FFN SwiGLU descriptor assembly and VTCM pass flags together"
)]
pub(crate) fn image_ffn_swiglu_multi2_resident_for_profile(
    profile: crate::HtpArchProfile,
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    gate_handle: &NativeQ2WeightHandle,
    up_handle: &NativeQ2WeightHandle,
    activations: [&[f32]; 2],
) -> Result<FfnSwigluMulti2Layout, Error> {
    let columns = gate_handle.columns;
    let rows = gate_handle.rows;
    if up_handle.columns != columns
        || up_handle.rows != rows
        || activations[0].len() != columns
        || activations[1].len() != columns
        || !rows.is_multiple_of(32)
    {
        return Err(Error::Contract);
    }
    let batch = image_multi_resident_with_pad::<4>(
        abi_version,
        bytes,
        base,
        fd,
        arena_start,
        extra_arenas,
        [gate_handle, up_handle, gate_handle, up_handle],
        [
            activations[0],
            activations[0],
            activations[1],
            activations[1],
        ],
        4096,
    )?;
    let out_bytes = rows * 4;
    let gate_out_0 = batch.output_offsets[0];
    let up_out_0 = batch.output_offsets[1];
    let gate_out_1 = batch.output_offsets[2];
    let up_out_1 = batch.output_offsets[3];
    let swiglu_out_0 = batch.output_end.next_multiple_of(128);
    let swiglu_out_1 = (swiglu_out_0 + out_bytes).next_multiple_of(128);
    let output_end = swiglu_out_1 + out_bytes;
    let working = bytes.get_mut(..arena_start).ok_or(Error::Contract)?;
    if output_end > working.len() {
        return Err(Error::Contract);
    }
    let n_bufs_usize = usize::try_from(batch.n_bufs).map_err(|_| Error::Contract)?;
    // Re-layout 18 tensor descriptors (1008 bytes) and 6 operation descriptors (1392 bytes)
    // inside cmd_pad (4096 bytes) so n_tensors = 18, n_ops = 6.
    let tensors_base = n_bufs_usize * 24;
    let old_ops_base = tensors_base + 12 * 56;
    let new_ops_base = tensors_base + 18 * 56;
    let mut old_ops = [0_u8; 4 * 232];
    old_ops.copy_from_slice(&working[old_ops_base..old_ops_base + 4 * 232]);
    // Shift Token 1 MulMat tensor descriptors from indices 6..12 to 9..15.
    working.copy_within(
        tensors_base + 6 * 56..tensors_base + 12 * 56,
        tensors_base + 9 * 56,
    );
    for ti in 9_u16..15_u16 {
        let desc = tensors_base + usize::from(ti) * 56;
        write_u16_le(working, desc + 22, ti);
    }
    working[tensors_base + 6 * 56..tensors_base + 9 * 56].fill(0);
    working[tensors_base + 15 * 56..new_ops_base + 6 * 232].fill(0);
    working[new_ops_base..new_ops_base + 2 * 232].copy_from_slice(&old_ops[..2 * 232]);
    working[new_ops_base + 3 * 232..new_ops_base + 5 * 232]
        .copy_from_slice(&old_ops[2 * 232..4 * 232]);
    // Update Token 1 MulMat operation tensor indices (Op 3 -> 9, 10, 11; Op 4 -> 12, 13, 14).
    let op3_desc = new_ops_base + 3 * 232;
    write_u16_le(working, op3_desc + 200, 9);
    write_u16_le(working, op3_desc + 202, 10);
    write_u16_le(working, op3_desc + 220, 11);
    let op4_desc = new_ops_base + 4 * 232;
    write_u16_le(working, op4_desc + 200, 12);
    write_u16_le(working, op4_desc + 202, 13);
    write_u16_le(working, op4_desc + 220, 14);

    let vtcm_chain_budget = usize::try_from(profile.vtcm_bytes / 2)
        .unwrap_or(usize::MAX)
        .min(1_048_576);
    let vtcm_chain = out_bytes.saturating_mul(3) <= vtcm_chain_budget;
    let matmul_pass = if vtcm_chain {
        crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM
    } else {
        crate::htp_ops::HtpOpPassFlags::NONE
    };
    let glu_pass = if vtcm_chain {
        crate::htp_ops::HtpOpPassFlags::READ_SRC0_FROM_VTCM
            .union(crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM)
    } else {
        crate::htp_ops::HtpOpPassFlags::NONE
    };
    for op_idx in [0_usize, 1, 3, 4] {
        write_u32_le(working, new_ops_base + op_idx * 232 + 4, matmul_pass.bits());
    }

    let (glu_cols, glu_rows) = if rows >= 64 {
        (32_usize, rows / 32)
    } else {
        (rows / 2, 2_usize)
    };
    let glu_cols_u32 = u32::try_from(glu_cols).map_err(|_| Error::Contract)?;
    let glu_rows_u32 = u32::try_from(glu_rows).map_err(|_| Error::Contract)?;
    let glu_kp =
        crate::htp_ops::solve_glu_kparams_for_profile(profile, glu_cols_u32, glu_rows_u32)?;
    let glu_row_bytes = glu_cols * 4;

    for (ti_offset, buf_offset) in [
        (6_u16, gate_out_0),
        (7_u16, up_out_0),
        (8_u16, swiglu_out_0),
        (15_u16, gate_out_1),
        (16_u16, up_out_1),
        (17_u16, swiglu_out_1),
    ] {
        let desc = tensors_base + usize::from(ti_offset) * 56;
        write_u64_le(
            working,
            desc,
            u64::try_from(buf_offset).map_err(|_| Error::Contract)?,
        );
        write_u16_le(working, desc + 20, 0);
        write_u16_le(working, desc + 22, ti_offset);
        for (off, val) in [
            (desc + 8, out_bytes),
            (desc + 12, 0),
            (desc + 16, 0), // F32
            (desc + 24, glu_cols),
            (desc + 28, glu_rows),
            (desc + 32, 1),
            (desc + 36, 1),
            (desc + 40, 4),
            (desc + 44, glu_row_bytes),
            (desc + 48, out_bytes),
            (desc + 52, out_bytes),
        ] {
            write_u32_le(
                working,
                off,
                u32::try_from(val).map_err(|_| Error::Contract)?,
            );
        }
    }

    let glu_op_id = crate::htp_ops::HtpOpCode::GluSwiglu
        .wire_id(abi_version)
        .ok_or(Error::Contract)?;
    for (op_idx, src0_ti, src1_ti, dst_ti) in [(2_usize, 6_u16, 7_u16, 8_u16), (5, 15, 16, 17)] {
        let glu_op_desc = new_ops_base + op_idx * 232;
        working[glu_op_desc..glu_op_desc + 232].fill(0);
        write_u32_le(working, glu_op_desc, glu_op_id);
        write_u32_le(working, glu_op_desc + 4, glu_pass.bits());
        working[glu_op_desc + 72..glu_op_desc + 84].copy_from_slice(&glu_kp);
        working[glu_op_desc + 200..glu_op_desc + 228].fill(0xff);
        write_u16_le(working, glu_op_desc + 200, src0_ti);
        write_u16_le(working, glu_op_desc + 202, src1_ti);
        write_u16_le(working, glu_op_desc + 220, dst_ti);
    }

    working[swiglu_out_0..output_end]
        .as_chunks_mut::<4>()
        .0
        .fill(0x7fc0_ae51_u32.to_le_bytes());

    Ok(FfnSwigluMulti2Layout {
        output_offsets: [swiglu_out_0, swiglu_out_1],
        output_end,
        n_bufs: batch.n_bufs,
    })
}

fn write_f32_2d_tensor_desc(
    working: &mut [u8],
    tensors_base: usize,
    ti: u16,
    buf_offset: usize,
    total_bytes: usize,
    cols: usize,
    rows: usize,
) -> Result<(), Error> {
    let desc = tensors_base + usize::from(ti) * 56;
    let row_bytes = cols.checked_mul(4).ok_or(Error::Contract)?;
    write_u64_le(
        working,
        desc,
        u64::try_from(buf_offset).map_err(|_| Error::Contract)?,
    );
    write_u16_le(working, desc + 20, 0);
    write_u16_le(working, desc + 22, ti);
    for (off, val) in [
        (desc + 8, total_bytes),
        (desc + 12, 0),
        (desc + 16, 0),
        (desc + 24, cols),
        (desc + 28, rows),
        (desc + 32, 1),
        (desc + 36, 1),
        (desc + 40, 4),
        (desc + 44, row_bytes),
        (desc + 48, total_bytes),
        (desc + 52, total_bytes),
    ] {
        write_u32_le(
            working,
            off,
            u32::try_from(val).map_err(|_| Error::Contract)?,
        );
    }
    Ok(())
}

pub(crate) const NATIVE_Q2_MAX_FFN_LORA_RANK: usize = 16;

/// Holds the immutable inputs checked before the native session imports any arenas.
pub(crate) struct FfnChainInputs<'a, const B: usize> {
    hidden: usize,
    ffn_dim: usize,
    activations: [&'a [f32]; B],
    residuals: [Option<&'a [f32]>; B],
    lora_a_rows: [&'a [f32]; NATIVE_Q2_MAX_FFN_LORA_RANK],
    lora_rank: usize,
}

impl<'a, const B: usize> FfnChainInputs<'a, B> {
    pub(crate) fn new(
        gate_handle: &NativeQ2WeightHandle,
        activations: [&'a [f32]; B],
        residuals: [Option<&'a [f32]>; B],
        lora_a: Option<&'a [f32]>,
    ) -> Result<Self, Error> {
        if let Some(a) = lora_a {
            Self::new_multi_lora(gate_handle, activations, residuals, &[a])
        } else {
            Self::validate_base(gate_handle, activations, residuals)?;
            Ok(Self {
                hidden: gate_handle.columns,
                ffn_dim: gate_handle.rows,
                activations,
                residuals,
                lora_a_rows: [&[]; NATIVE_Q2_MAX_FFN_LORA_RANK],
                lora_rank: 0,
            })
        }
    }

    pub(crate) fn new_multi_lora(
        gate_handle: &NativeQ2WeightHandle,
        activations: [&'a [f32]; B],
        residuals: [Option<&'a [f32]>; B],
        lora_a: &[&'a [f32]],
    ) -> Result<Self, Error> {
        Self::validate_base(gate_handle, activations, residuals)?;
        let ffn_dim = gate_handle.rows;
        if B != 1
            || lora_a.is_empty()
            || lora_a.len() > NATIVE_Q2_MAX_FFN_LORA_RANK
            || lora_a
                .iter()
                .any(|row| row.len() != ffn_dim || !is_finite_f32_slice(row))
        {
            return Err(Error::Contract);
        }
        let mut lora_a_rows = [&[][..]; NATIVE_Q2_MAX_FFN_LORA_RANK];
        lora_a_rows[..lora_a.len()].copy_from_slice(lora_a);
        Ok(Self {
            hidden: gate_handle.columns,
            ffn_dim,
            activations,
            residuals,
            lora_a_rows,
            lora_rank: lora_a.len(),
        })
    }

    fn validate_base(
        gate_handle: &NativeQ2WeightHandle,
        activations: [&'a [f32]; B],
        residuals: [Option<&'a [f32]>; B],
    ) -> Result<(), Error> {
        let hidden = gate_handle.columns;
        if !matches!(B, 1 | 2)
            || activations
                .iter()
                .any(|act| act.len() != hidden || !is_finite_f32_slice(act))
            || residuals.iter().any(|res| {
                res.is_some() != residuals[0].is_some()
                    || res.is_some_and(|res| res.len() != hidden || !is_finite_f32_slice(res))
            })
        {
            return Err(Error::Contract);
        }
        Ok(())
    }
}

#[inline]
fn copy_f32_to_le_bytes(dst: &mut [u8], src: &[f32]) {
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<64>();
    let (src_chunks, src_tail) = src.as_chunks::<16>();
    for (d, s) in dst_chunks.iter_mut().zip(src_chunks) {
        let mut buf = [0_u8; 64];
        for (idx, &val) in s.iter().enumerate() {
            buf[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        d.copy_from_slice(&buf);
    }
    for (d, &val) in dst_tail.as_chunks_mut::<4>().0.iter_mut().zip(src_tail) {
        d.copy_from_slice(&val.to_le_bytes());
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LoraAStageCache {
    offset: usize,
    ffn_dim: usize,
    rank: usize,
    cleared_from_row: usize,
    row_ptrs: [usize; NATIVE_Q2_MAX_FFN_LORA_RANK],
    hash_lo: u64,
    hash_hi: u64,
    valid: bool,
}

impl LoraAStageCache {
    pub(crate) const fn empty() -> Self {
        Self {
            offset: 0,
            ffn_dim: 0,
            rank: 0,
            cleared_from_row: 0,
            row_ptrs: [0; NATIVE_Q2_MAX_FFN_LORA_RANK],
            hash_lo: 0,
            hash_hi: 0,
            valid: false,
        }
    }

    fn fingerprint(rows: &[&[f32]]) -> ([usize; NATIVE_Q2_MAX_FFN_LORA_RANK], u64, u64) {
        let mut ptrs = [0_usize; NATIVE_Q2_MAX_FFN_LORA_RANK];
        let mut h_lo = 0x9e37_79b9_7f4a_7c15_u64;
        let mut h_hi = 0xd6e8_feb8_6659_fd93_u64;
        for (idx, &row) in rows.iter().enumerate() {
            ptrs[idx] = row.as_ptr().addr();
            h_lo =
                (h_lo ^ u64::try_from(ptrs[idx]).unwrap_or(0)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let (chunks, tail) = row.as_chunks::<2>();
            for &[a, b] in chunks {
                let w = u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32);
                h_lo = (h_lo ^ w)
                    .rotate_left(17)
                    .wrapping_mul(0x94d0_49bb_1331_11eb);
                h_hi = (h_hi.wrapping_add(w))
                    .rotate_left(29)
                    .wrapping_mul(0x2545_f491_4f6c_dd1d);
            }
            for &v in tail {
                let w = u64::from(v.to_bits());
                h_lo = (h_lo ^ w).wrapping_mul(0x94d0_49bb_1331_11eb);
                h_hi = h_hi.wrapping_add(w).wrapping_mul(0x2545_f491_4f6c_dd1d);
            }
        }
        (ptrs, h_lo ^ (h_lo >> 31), h_hi ^ (h_hi >> 27))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FfnFullChainBatchLayout<const B: usize> {
    pub(crate) output_offsets: [usize; B],
    pub(crate) lora_out_offsets: [Option<usize>; B],
    pub(crate) output_end: usize,
    pub(crate) lora_a_flush_end: Option<usize>,
    pub(crate) n_bufs: u32,
    pub(crate) n_tensors: u32,
    pub(crate) n_ops: u32,
}

impl<const B: usize> FfnFullChainBatchLayout<B> {
    pub(crate) const fn flush_end(&self) -> usize {
        match self.lora_a_flush_end {
            Some(lora_end) if lora_end > self.output_end => lora_end,
            _ => self.output_end,
        }
    }
}

/// Build gate, up, `SwiGLU` and down in one resident packet with VTCM
/// intermediates. A single-token packet also supports a rank-one `LoRA` dot
/// side branch. Hadamard and residual addition are optional in both variants.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "Keep exact per-token FFN descriptors and checked offsets in one bounded packet builder"
)]
pub(crate) fn image_ffn_full_chain_resident_batch<const B: usize>(
    profile: crate::HtpArchProfile,
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    handles: [&NativeQ2WeightHandle; 3],
    inputs: &FfnChainInputs<'_, B>,
    hadamard_block_size: Option<u32>,
) -> Result<FfnFullChainBatchLayout<B>, Error> {
    image_ffn_full_chain_resident_batch_staged(
        profile,
        abi_version,
        bytes,
        base,
        fd,
        arena_start,
        extra_arenas,
        handles,
        inputs,
        hadamard_block_size,
        None,
    )
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "Keep exact per-token FFN descriptors, reordered host-visible prefix, VTCM scratch and staged LoRA A cache in one bounded packet builder"
)]
pub(crate) fn image_ffn_full_chain_resident_batch_staged<const B: usize>(
    profile: crate::HtpArchProfile,
    abi_version: crate::HtpAbiVersion,
    bytes: &mut [u8],
    base: u64,
    fd: u32,
    arena_start: usize,
    extra_arenas: &[HtpBufferDesc],
    handles: [&NativeQ2WeightHandle; 3],
    inputs: &FfnChainInputs<'_, B>,
    hadamard_block_size: Option<u32>,
    lora_stage: Option<&mut LoraAStageCache>,
) -> Result<FfnFullChainBatchLayout<B>, Error> {
    let [gate_handle, up_handle, down_handle] = handles;
    let &FfnChainInputs {
        hidden,
        ffn_dim,
        activations,
        residuals,
        lora_a_rows,
        lora_rank,
    } = inputs;
    let has_lora = lora_rank > 0;
    if gate_handle.columns != hidden
        || gate_handle.rows != ffn_dim
        || up_handle.columns != hidden
        || up_handle.rows != ffn_dim
        || down_handle.columns != ffn_dim
        || down_handle.rows != hidden
        || !hidden.is_multiple_of(128)
        || !ffn_dim.is_multiple_of(128)
    {
        return Err(Error::Contract);
    }
    if let Some(block_size) = hadamard_block_size {
        let block_usize = usize::try_from(block_size).map_err(|_| Error::Contract)?;
        if block_size < 32 || !block_size.is_power_of_two() || !ffn_dim.is_multiple_of(block_usize)
        {
            return Err(Error::Contract);
        }
    }
    let lora_a_bytes = ffn_dim
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_mul(32))
        .ok_or(Error::Contract)?;
    let lora_vtcm_bytes = ffn_dim
        .checked_mul(4)
        .and_then(|row| row.checked_mul(5))
        .and_then(|bytes| bytes.checked_add(128))
        .ok_or(Error::Contract)?;
    if has_lora {
        let vtcm_limit = usize::try_from(profile.vtcm_bytes.min(NATIVE_Q2_VTCM_REQUEST_BYTES))
            .map_err(|_| Error::Contract)?;
        if lora_vtcm_bytes > vtcm_limit
            || crate::htp_ops::requires_dma64_stride(
                u64::try_from(lora_a_bytes).map_err(|_| Error::Contract)?,
            )
        {
            return Err(Error::Contract);
        }
    }
    let allocation = bytes.len();
    if arena_start > allocation || arena_start < 4096 {
        return Err(Error::Contract);
    }
    let mut extra_buf_count = 0_usize;
    let mut batch_extra_arena_indices = [0_u16; 3];
    let mut batch_extra_descs = [HtpBufferDesc {
        base: 0,
        size: 0,
        fd: 0,
    }; 3];
    let mut weight_offsets = [0_usize; 3];
    let mut weight_bis = [0_u16; 3];
    for (member, handle) in handles.into_iter().enumerate() {
        let expected_weights = layout(handle.columns, handle.rows).weights;
        if handle.packed_bytes() != expected_weights {
            return Err(Error::Contract);
        }
        if handle.arena_index == 0 {
            let start = arena_start
                .checked_add(handle.range.start)
                .ok_or(Error::Contract)?;
            let end = arena_start
                .checked_add(handle.range.end)
                .ok_or(Error::Contract)?;
            if end > allocation {
                return Err(Error::Contract);
            }
            weight_offsets[member] = start;
            weight_bis[member] = 0;
        } else {
            let extra_idx = usize::from(handle.arena_index - 1);
            let extra = extra_arenas
                .get(extra_idx)
                .copied()
                .ok_or(Error::Contract)?;
            if handle.range.end > extra.size {
                return Err(Error::Contract);
            }
            let bi = if let Some(pos) = batch_extra_arena_indices[..extra_buf_count]
                .iter()
                .position(|&idx| idx == handle.arena_index)
            {
                u16::try_from(pos + 1).map_err(|_| Error::Contract)?
            } else {
                batch_extra_arena_indices[extra_buf_count] = handle.arena_index;
                batch_extra_descs[extra_buf_count] = extra;
                extra_buf_count += 1;
                u16::try_from(extra_buf_count).map_err(|_| Error::Contract)?
            };
            weight_offsets[member] = handle.range.start;
            weight_bis[member] = bi;
        }
    }

    let cmd_pad = if B == 1 { 4096_usize } else { 8192_usize };
    let working = bytes.get_mut(..arena_start).ok_or(Error::Contract)?;
    if cmd_pad > working.len() {
        return Err(Error::Contract);
    }
    let n_bufs_usize = 1 + extra_buf_count;
    let n_bufs = u32::try_from(n_bufs_usize).map_err(|_| Error::Contract)?;
    let member_tensors = 12
        + usize::from(has_lora) * 3
        + usize::from(hadamard_block_size.is_some()) * 2
        + usize::from(residuals[0].is_some()) * 3;
    let n_tensors_usize = member_tensors * B;
    let member_ops = 4
        + usize::from(has_lora)
        + usize::from(hadamard_block_size.is_some())
        + usize::from(residuals[0].is_some());
    let n_ops_usize = member_ops * B;
    let tensors_base = n_bufs_usize * 24;
    let ops_base = tensors_base + n_tensors_usize * 56;
    if ops_base + n_ops_usize * 232 > cmd_pad {
        return Err(Error::Contract);
    }
    working[..cmd_pad].fill(0);
    write_u64_le(working, 0, base);
    write_u64_le(
        working,
        8,
        u64::try_from(allocation).map_err(|_| Error::Contract)?,
    );
    write_u32_le(working, 20, fd);
    for (idx, extra) in batch_extra_descs[..extra_buf_count].iter().enumerate() {
        let buf_offset = (idx + 1) * 24;
        write_u64_le(working, buf_offset, extra.base);
        write_u64_le(
            working,
            buf_offset + 8,
            u64::try_from(extra.size).map_err(|_| Error::Contract)?,
        );
        write_u32_le(working, buf_offset + 20, extra.fd);
    }

    let hidden_bytes = hidden * 4;
    let ffn_bytes = ffn_dim * 4;
    let vtcm_chain_budget = usize::try_from(profile.vtcm_bytes / 2)
        .unwrap_or(usize::MAX)
        .min(1_048_576);
    let vtcm_chain = ffn_bytes.saturating_mul(3) <= vtcm_chain_budget;
    let keep_vtcm = if vtcm_chain {
        crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM
    } else {
        crate::htp_ops::HtpOpPassFlags::NONE
    };
    // Both tokens in a packet have the same shape, optional stages and worker budget.
    let glu_cols = 32_usize;
    let glu_rows = ffn_dim / glu_cols;
    let glu_kp = crate::htp_ops::solve_glu_kparams_for_profile(
        profile,
        32,
        u32::try_from(glu_rows).map_err(|_| Error::Contract)?,
    )?;
    let hadamard = hadamard_block_size
        .map(|block_size| {
            let cols = usize::try_from(block_size).map_err(|_| Error::Contract)?;
            let rows = ffn_dim / cols;
            let params = crate::htp_ops::solve_unary_kparams_for_profile(
                profile,
                crate::htp_ops::HtpOpCode::Hadamard,
                block_size,
                u32::try_from(rows).map_err(|_| Error::Contract)?,
                1,
            )?;
            Ok((cols, rows, params))
        })
        .transpose()?;
    let residual_kp = residuals[0]
        .map(|_| {
            crate::htp_ops::solve_binary_kparams_for_profile(
                profile,
                crate::htp_ops::HtpOpCode::Add,
                u32::try_from(hidden).map_err(|_| Error::Contract)?,
                1,
            )
        })
        .transpose()?;

    let mut output_offsets = [0_usize; B];
    let mut lora_out_offsets = [None; B];
    let mut act_offsets = [0_usize; B];
    let mut res_offsets = [0_usize; B];
    let mut lora_out_offs = [0_usize; B];
    let mut final_out_offs = [0_usize; B];

    // Pass 1: lay out all host-visible buffers (act, optional res, optional
    // lora_out, final_out) contiguously immediately after `cmd_pad` so FastRPC
    // only flushes/invalidates ~44-64 KiB instead of ~344 KiB (or ~2.5 MiB with LoRA).
    let mut host_cursor = cmd_pad;
    for token in 0..B {
        let act_offset = host_cursor;
        host_cursor = (act_offset + hidden_bytes).next_multiple_of(128);
        let res_offset = if residuals[token].is_some() {
            let off = host_cursor;
            host_cursor = (off + hidden_bytes).next_multiple_of(128);
            off
        } else {
            0
        };
        let lora_out_offset = if has_lora {
            let off = host_cursor;
            host_cursor = (off + 128).next_multiple_of(128);
            off
        } else {
            0
        };
        let final_out_offset = host_cursor;
        host_cursor = (final_out_offset + hidden_bytes).next_multiple_of(128);
        act_offsets[token] = act_offset;
        res_offsets[token] = res_offset;
        lora_out_offs[token] = lora_out_offset;
        final_out_offs[token] = final_out_offset;
        output_offsets[token] = final_out_offset;
        lora_out_offsets[token] = has_lora.then_some(lora_out_offset);
    }
    let host_end = host_cursor;

    // Pass 2: place all VTCM-only / DSP-internal scratch buffers after `host_end`.
    let mut scratch_cursor = host_end;
    let mut gate_out_offs = [0_usize; B];
    let mut up_out_offs = [0_usize; B];
    let mut swiglu_out_offs = [0_usize; B];
    let mut hadamard_out_offs = [0_usize; B];
    let mut down_out_offs = [0_usize; B];
    for token in 0..B {
        let gate_out_offset = scratch_cursor;
        let up_out_offset = (gate_out_offset + ffn_bytes).next_multiple_of(128);
        let swiglu_out_offset = (up_out_offset + ffn_bytes).next_multiple_of(128);
        let after_swiglu_offset = (swiglu_out_offset + ffn_bytes).next_multiple_of(128);
        let hadamard_out_offset = if hadamard_block_size.is_some() {
            after_swiglu_offset
        } else {
            swiglu_out_offset
        };
        let after_hadamard_offset = if hadamard_block_size.is_some() {
            (hadamard_out_offset + ffn_bytes).next_multiple_of(128)
        } else {
            after_swiglu_offset
        };
        let down_out_offset = if residuals[token].is_some() {
            let off = after_hadamard_offset;
            scratch_cursor = (off + hidden_bytes).next_multiple_of(128);
            off
        } else {
            scratch_cursor = after_hadamard_offset;
            final_out_offs[token]
        };
        gate_out_offs[token] = gate_out_offset;
        up_out_offs[token] = up_out_offset;
        swiglu_out_offs[token] = swiglu_out_offset;
        hadamard_out_offs[token] = hadamard_out_offset;
        down_out_offs[token] = down_out_offset;
    }
    let scratch_end = scratch_cursor;
    let lora_a_offset = if has_lora { scratch_end } else { 0 };
    let lora_a_end = if has_lora {
        lora_a_offset + lora_a_bytes
    } else {
        scratch_end
    };
    if host_end > working.len() || scratch_end > working.len() || lora_a_end > working.len() {
        return Err(Error::Contract);
    }

    let mut lora_a_flush_end = None;
    if has_lora {
        let active_rows = &lora_a_rows[..lora_rank];
        let (ptrs, hash_lo, hash_hi) = LoraAStageCache::fingerprint(active_rows);
        let cache_hit = lora_stage.as_deref().is_some_and(|stage| {
            stage.valid
                && stage.offset == lora_a_offset
                && stage.ffn_dim == ffn_dim
                && stage.rank == lora_rank
                && stage.row_ptrs[..lora_rank] == ptrs[..lora_rank]
                && stage.hash_lo == hash_lo
                && stage.hash_hi == hash_hi
        });
        if !cache_hit {
            let prev_cleared = lora_stage
                .as_deref()
                .filter(|stage| stage.offset == lora_a_offset && stage.ffn_dim == ffn_dim)
                .map_or(0, |stage| stage.cleared_from_row);
            let prev_rank = lora_stage
                .as_deref()
                .filter(|stage| {
                    stage.offset == lora_a_offset && stage.ffn_dim == ffn_dim && stage.valid
                })
                .map_or(0, |stage| stage.rank);
            if prev_cleared == 0 {
                // First fill of this staging region: clear unused trailing rows once.
                let tail_start = lora_a_offset + lora_rank * ffn_bytes;
                working[tail_start..lora_a_end].fill(0);
            } else if lora_rank < prev_rank {
                // Clear only rows previously populated beyond the new rank.
                let clear_start = lora_a_offset + lora_rank * ffn_bytes;
                let clear_end = lora_a_offset + prev_rank * ffn_bytes;
                working[clear_start..clear_end].fill(0);
            }
            for (row_idx, &row_slice) in active_rows.iter().enumerate() {
                let row_offset = lora_a_offset + row_idx * ffn_bytes;
                copy_f32_to_le_bytes(&mut working[row_offset..row_offset + ffn_bytes], row_slice);
            }
            let flush_limit = if prev_cleared == 0 {
                lora_a_end
            } else {
                lora_a_offset + lora_rank.max(prev_rank) * ffn_bytes
            };
            lora_a_flush_end = Some(flush_limit);
            if let Some(stage) = lora_stage {
                stage.offset = lora_a_offset;
                stage.ffn_dim = ffn_dim;
                stage.rank = lora_rank;
                stage.cleared_from_row = 32;
                stage.row_ptrs = ptrs;
                stage.hash_lo = hash_lo;
                stage.hash_hi = hash_hi;
                stage.valid = true;
            }
        }
    }

    for token in 0..B {
        let activation = activations[token];
        let residual = residuals[token];
        let ti = u16::try_from(token * member_tensors).map_err(|_| Error::Contract)?;
        let first_tensor_desc = tensors_base + usize::from(ti) * 56;
        let ops_base = ops_base + token * member_ops * 232;
        let act_offset = act_offsets[token];
        let res_offset = res_offsets[token];
        let lora_out_offset = lora_out_offs[token];
        let final_out_offset = final_out_offs[token];
        let gate_out_offset = gate_out_offs[token];
        let up_out_offset = up_out_offs[token];
        let swiglu_out_offset = swiglu_out_offs[token];
        let hadamard_out_offset = hadamard_out_offs[token];
        let down_out_offset = down_out_offs[token];

        // Op 0 (gate: ti 0, 1 -> 2) and Op 1 (up: ti 3, 4 -> 5).
        gate_handle.write_member(
            working,
            abi_version,
            first_tensor_desc,
            ops_base,
            ti,
            weight_bis[0],
            weight_offsets[0],
            act_offset,
            gate_out_offset,
        )?;
        write_u32_le(working, ops_base + 4, keep_vtcm.bits());

        let up_tensor_desc = first_tensor_desc + 3 * 56;
        let up_op_desc = ops_base + 232;
        up_handle.write_member(
            working,
            abi_version,
            up_tensor_desc,
            up_op_desc,
            ti + 3,
            weight_bis[1],
            weight_offsets[1],
            act_offset,
            up_out_offset,
        )?;
        write_u32_le(working, up_op_desc + 4, keep_vtcm.bits());

        // Op 2: GluSwiglu (ti 6, 7 -> 8).
        for (index, buf_off) in [
            (ti + 6, gate_out_offset),
            (ti + 7, up_out_offset),
            (ti + 8, swiglu_out_offset),
        ] {
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                index,
                buf_off,
                ffn_bytes,
                glu_cols,
                glu_rows,
            )?;
        }
        let glu_op_desc = ops_base + 2 * 232;
        let glu_flags = if vtcm_chain {
            let base_flags = crate::htp_ops::HtpOpPassFlags::READ_SRC0_FROM_VTCM
                .union(crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM);
            if has_lora {
                // swiglu_out has two consumers (F32 LoRA A and Hadamard/down);
                // keep it in the DSP-cached working buffer rather than VTCM.
                base_flags
            } else {
                base_flags.union(crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM)
            }
        } else {
            crate::htp_ops::HtpOpPassFlags::NONE
        };
        let glu_op_id = crate::htp_ops::HtpOpCode::GluSwiglu
            .wire_id(abi_version)
            .ok_or(Error::Contract)?;
        write_u32_le(working, glu_op_desc, glu_op_id);
        write_u32_le(working, glu_op_desc + 4, glu_flags.bits());
        working[glu_op_desc + 72..glu_op_desc + 84].copy_from_slice(&glu_kp);
        working[glu_op_desc + 200..glu_op_desc + 228].fill(0xff);
        write_u16_le(working, glu_op_desc + 200, ti + 6);
        write_u16_le(working, glu_op_desc + 202, ti + 7);
        write_u16_le(working, glu_op_desc + 220, ti + 8);

        let mut next_ti = ti + 9;
        let mut next_op = 3_usize;

        // Optional Op 3: F32 MUL_MAT(lora_a, swiglu_out) -> lora_out (M=32, N=1).
        if has_lora {
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti,
                lora_a_offset,
                lora_a_bytes,
                ffn_dim,
                32,
            )?;
            write_u32_le(working, tensors_base + usize::from(next_ti) * 56 + 12, 1);
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti + 1,
                swiglu_out_offset,
                ffn_bytes,
                ffn_dim,
                1,
            )?;
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti + 2,
                lora_out_offset,
                128,
                32,
                1,
            )?;
            let lora_op_desc = ops_base + next_op * 232;
            let kp = lora_op_desc + 72;
            let mul_mat_op_id = crate::htp_ops::HtpOpCode::MulMat
                .wire_id(abi_version)
                .ok_or(Error::Contract)?;
            write_u32_le(working, lora_op_desc, mul_mat_op_id);
            write_u32_le(
                working,
                lora_op_desc + 4,
                crate::htp_ops::HtpOpPassFlags::NONE.bits(),
            );
            working[kp] = 4; // HTP_MM_KERNEL_HVX_F32_F32_VTCM.
            working[kp + 4] = 1; // One compute thread.
            working[kp + 6] = 4; // n_prefetch = 4.
            write_u32_le(
                working,
                kp + 24,
                u32::try_from(ffn_bytes).map_err(|_| Error::Contract)?,
            );
            write_u32_le(
                working,
                kp + 28,
                u32::try_from(lora_vtcm_bytes).map_err(|_| Error::Contract)?,
            );
            for index in 0..5 {
                write_u32_le(working, kp + 36 + index * 8, 1);
            }
            working[lora_op_desc + 200..lora_op_desc + 228].fill(0xff);
            write_u16_le(working, lora_op_desc + 200, next_ti);
            write_u16_le(working, lora_op_desc + 202, next_ti + 1);
            write_u16_le(working, lora_op_desc + 220, next_ti + 2);
            next_ti += 3;
            next_op += 1;
        }

        // Optional Op: HTP_OP_HADAMARD (69) over [block_size, ffn_dim / block_size].
        if let Some((block_cols, block_rows, ref had_kp)) = hadamard {
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti,
                swiglu_out_offset,
                ffn_bytes,
                block_cols,
                block_rows,
            )?;
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti + 1,
                hadamard_out_offset,
                ffn_bytes,
                block_cols,
                block_rows,
            )?;
            let had_op_desc = ops_base + next_op * 232;
            let had_flags = if vtcm_chain {
                if has_lora {
                    crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM
                } else {
                    crate::htp_ops::HtpOpPassFlags::READ_SRC0_FROM_VTCM
                        .union(crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM)
                }
            } else {
                crate::htp_ops::HtpOpPassFlags::NONE
            };
            let had_op_id = crate::htp_ops::HtpOpCode::Hadamard
                .wire_id(abi_version)
                .ok_or(Error::Contract)?;
            write_u32_le(working, had_op_desc, had_op_id);
            write_u32_le(working, had_op_desc + 4, had_flags.bits());
            working[had_op_desc + 72..had_op_desc + 136].copy_from_slice(had_kp);
            working[had_op_desc + 200..had_op_desc + 228].fill(0xff);
            write_u16_le(working, had_op_desc + 200, next_ti);
            write_u16_le(working, had_op_desc + 220, next_ti + 1);
            next_ti += 2;
            next_op += 1;
        }

        // Next Op: MUL_MAT(down) reading activation from VTCM when kept in VTCM.
        let down_op_desc = ops_base + next_op * 232;
        down_handle.write_member(
            working,
            abi_version,
            tensors_base + usize::from(next_ti) * 56,
            down_op_desc,
            next_ti,
            weight_bis[2],
            weight_offsets[2],
            hadamard_out_offset,
            down_out_offset,
        )?;
        let down_flags = if vtcm_chain {
            let mut base_flags = if hadamard_block_size.is_some() || !has_lora {
                crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM
            } else {
                crate::htp_ops::HtpOpPassFlags::NONE
            };
            if residual.is_some() {
                base_flags = base_flags.union(crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM);
            }
            base_flags
        } else {
            crate::htp_ops::HtpOpPassFlags::NONE
        };
        write_u32_le(working, down_op_desc + 4, down_flags.bits());
        next_ti += 3;
        next_op += 1;

        // Optional Final Op: HTP_OP_ADD(down_out, residual) -> final_out.
        if let Some(ref add_kp) = residual_kp {
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti,
                down_out_offset,
                hidden_bytes,
                hidden,
                1,
            )?;
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti + 1,
                res_offset,
                hidden_bytes,
                hidden,
                1,
            )?;
            write_f32_2d_tensor_desc(
                working,
                tensors_base,
                next_ti + 2,
                final_out_offset,
                hidden_bytes,
                hidden,
                1,
            )?;
            let add_op_desc = ops_base + next_op * 232;
            let add_flags = if vtcm_chain {
                crate::htp_ops::HtpOpPassFlags::READ_SRC0_FROM_VTCM
            } else {
                crate::htp_ops::HtpOpPassFlags::NONE
            };
            let add_op_id = crate::htp_ops::HtpOpCode::Add
                .wire_id(abi_version)
                .ok_or(Error::Contract)?;
            write_u32_le(working, add_op_desc, add_op_id);
            write_u32_le(working, add_op_desc + 4, add_flags.bits());
            working[add_op_desc + 72..add_op_desc + 168].copy_from_slice(add_kp);
            working[add_op_desc + 200..add_op_desc + 228].fill(0xff);
            write_u16_le(working, add_op_desc + 200, next_ti);
            write_u16_le(working, add_op_desc + 202, next_ti + 1);
            write_u16_le(working, add_op_desc + 220, next_ti + 2);
        }

        copy_f32_to_le_bytes(
            &mut working[act_offset..act_offset + hidden_bytes],
            activation,
        );
        if let Some(res_slice) = residual {
            copy_f32_to_le_bytes(
                &mut working[res_offset..res_offset + hidden_bytes],
                res_slice,
            );
        }
        // Only poison host-visible outputs when VTCM chaining keeps intermediates
        // in VTCM; otherwise poison the full intermediate scratch range too.
        working[final_out_offset..final_out_offset + hidden_bytes]
            .as_chunks_mut::<4>()
            .0
            .fill(0x7fc0_ae51_u32.to_le_bytes());
        if has_lora {
            working[lora_out_offset..lora_out_offset + 128]
                .as_chunks_mut::<4>()
                .0
                .fill(0x7fc0_ae51_u32.to_le_bytes());
        }
        if !vtcm_chain {
            working[gate_out_offset..scratch_end]
                .as_chunks_mut::<4>()
                .0
                .fill(0x7fc0_ae51_u32.to_le_bytes());
        }
    }
    let output_end = if vtcm_chain { host_end } else { scratch_end };
    Ok(FfnFullChainBatchLayout {
        output_offsets,
        lora_out_offsets,
        output_end,
        lora_a_flush_end,
        n_bufs,
        n_tensors: u32::try_from(n_tensors_usize).map_err(|_| Error::Contract)?,
        n_ops: u32::try_from(n_ops_usize).map_err(|_| Error::Contract)?,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep full-K Q2_0 tensor descriptors, HVX kparams and output poison region together"
)]
fn write_frame(
    bytes: &mut [u8],
    base: u64,
    allocation_bytes: usize,
    fd: u32,
    columns: usize,
    rows: usize,
    weight_offset: usize,
    active: projection::Layout,
    activation: &[f32],
    hvx_params: (u8, u32, u32),
    hvx_workers: u8,
    abi_version: crate::HtpAbiVersion,
) -> Result<(), Error> {
    if activation.len() != columns {
        return Err(Error::Contract);
    }
    write_descriptors(
        bytes,
        base,
        allocation_bytes,
        fd,
        columns,
        rows,
        weight_offset,
        active.weights,
        active.activation,
        active.output,
        hvx_params,
        hvx_workers,
        abi_version,
    )?;
    let act_bytes = columns * 4;
    let out_bytes = rows * 4;
    copy_f32_to_le_bytes(
        &mut bytes[active.activation..active.activation + act_bytes],
        activation,
    );
    bytes[active.output..active.output + out_bytes]
        .as_chunks_mut::<4>()
        .0
        .fill(0x7fc0_ae51_u32.to_le_bytes());
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep 1-op Q2_0 tensor descriptors and HVX kparams together"
)]
fn write_descriptors(
    bytes: &mut [u8],
    base: u64,
    allocation_bytes: usize,
    fd: u32,
    columns: usize,
    rows: usize,
    weight_offset: usize,
    weight_bytes: usize,
    act_offset: usize,
    out_offset: usize,
    hvx_params: (u8, u32, u32),
    hvx_workers: u8,
    abi_version: crate::HtpAbiVersion,
) -> Result<(), Error> {
    bytes[..1024].fill(0);
    write_u64_le(bytes, 0, base);
    write_u64_le(
        bytes,
        8,
        u64::try_from(allocation_bytes).map_err(|_| Error::Contract)?,
    );
    write_u32_le(bytes, 20, fd);
    write_member_descriptors(
        bytes,
        0,
        0,
        24,
        192,
        columns,
        rows,
        weight_offset,
        weight_bytes,
        act_offset,
        out_offset,
        hvx_params,
        hvx_workers,
        abi_version,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep member Q2_0 tensor descriptors and HVX kparams together"
)]
fn write_member_descriptors(
    bytes: &mut [u8],
    ti_base: u16,
    weight_bi: u16,
    weight_desc: usize,
    op_desc: usize,
    columns: usize,
    rows: usize,
    weight_offset: usize,
    weight_bytes: usize,
    act_offset: usize,
    out_offset: usize,
    hvx_params: (u8, u32, u32),
    hvx_workers: u8,
    abi_version: crate::HtpAbiVersion,
) -> Result<(), Error> {
    let (n_prefetch, src1_row_size, vtcm_size) = hvx_params;
    let weight_row_bytes = 36 * (columns / 128);
    let act_bytes = columns * 4;
    let out_bytes = rows * 4;
    let act_desc = weight_desc + 56;
    let out_desc = act_desc + 56;
    write_u64_le(
        bytes,
        weight_desc,
        u64::try_from(weight_offset).map_err(|_| Error::Contract)?,
    );
    write_u16_le(bytes, weight_desc + 20, weight_bi);
    write_u16_le(bytes, weight_desc + 22, ti_base);
    write_u64_le(
        bytes,
        act_desc,
        u64::try_from(act_offset).map_err(|_| Error::Contract)?,
    );
    write_u16_le(bytes, act_desc + 22, ti_base + 1);
    write_u64_le(
        bytes,
        out_desc,
        u64::try_from(out_offset).map_err(|_| Error::Contract)?,
    );
    write_u16_le(bytes, out_desc + 22, ti_base + 2);
    for (offset, value) in [
        (weight_desc + 8, weight_bytes),
        (weight_desc + 12, 3),
        (weight_desc + 16, 42),
        (weight_desc + 24, columns),
        (weight_desc + 28, rows),
        (weight_desc + 32, 1),
        (weight_desc + 36, 1),
        (weight_desc + 40, 18),
        (weight_desc + 44, weight_row_bytes),
        (weight_desc + 48, weight_bytes),
        (weight_desc + 52, weight_bytes),
        (act_desc + 8, act_bytes),
        (act_desc + 24, columns),
        (act_desc + 28, 1),
        (act_desc + 32, 1),
        (act_desc + 36, 1),
        (act_desc + 40, 4),
        (act_desc + 44, act_bytes),
        (act_desc + 48, act_bytes),
        (act_desc + 52, act_bytes),
        (out_desc + 8, out_bytes),
        (out_desc + 24, rows),
        (out_desc + 28, 1),
        (out_desc + 32, 1),
        (out_desc + 36, 1),
        (out_desc + 40, 4),
        (out_desc + 44, out_bytes),
        (out_desc + 48, out_bytes),
        (out_desc + 52, out_bytes),
    ] {
        write_u32_le(
            bytes,
            offset,
            u32::try_from(value).map_err(|_| Error::Contract)?,
        );
    }
    let kp = op_desc + 72;
    let mul_mat_op_id = crate::htp_ops::HtpOpCode::MulMat
        .wire_id(abi_version)
        .ok_or(Error::Contract)?;
    write_u32_le(bytes, op_desc, mul_mat_op_id); // HTP_OP_MUL_MAT, no stub or fusion flags.
    bytes[kp] = 7; // HTP_MM_KERNEL_HVX_QUANT_ROW_N1 (N = 1 < n_threads).
    bytes[kp + 4] = hvx_workers;
    bytes[kp + 6] = n_prefetch;
    for (offset, value) in [(16, 576), (20, 640), (24, src1_row_size), (28, vtcm_size)] {
        write_u32_le(bytes, kp + offset, value);
    }
    for index in 0..5 {
        write_u32_le(bytes, kp + 36 + index * 8, 1);
    }
    bytes[op_desc + 200..op_desc + 228].fill(0xff);
    write_u16_le(bytes, op_desc + 200, ti_base);
    write_u16_le(bytes, op_desc + 202, ti_base + 1);
    write_u16_le(bytes, op_desc + 220, ti_base + 2);
    Ok(())
}

fn prepare_member_descriptors(
    columns: usize,
    rows: usize,
    weight_bytes: usize,
    hvx_params: (u8, u32, u32),
    hvx_workers: u8,
) -> Result<[u8; MEMBER_DESCRIPTOR_BYTES], Error> {
    let mut bytes = [0; MEMBER_DESCRIPTOR_BYTES];
    write_member_descriptors(
        &mut bytes,
        0,
        0,
        0,
        MEMBER_TENSOR_BYTES,
        columns,
        rows,
        0,
        weight_bytes,
        0,
        0,
        hvx_params,
        hvx_workers,
        crate::HtpAbiVersion::V1GenieX010,
    )?;
    Ok(bytes)
}

#[cfg(test)]
fn output_valid(bytes: &[u8]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    const EXP_STEP: u32 = 0x0080_0000;
    const SIGN_BIT: u32 = 0x8000_0000;

    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return false;
    }
    let words = bytes.as_chunks::<4>().0;
    let (chunks, tail) = words.as_chunks::<16>();
    for chunk in chunks {
        let mut mask = 0_u32;
        for word in chunk {
            let bits = u32::from_le_bytes(*word);
            mask |= (bits & EXP_MASK).wrapping_add(EXP_STEP);
        }
        if (mask & SIGN_BIT) != 0 {
            return false;
        }
    }
    let mut tail_mask = 0_u32;
    for word in tail {
        let bits = u32::from_le_bytes(*word);
        tail_mask |= (bits & EXP_MASK).wrapping_add(EXP_STEP);
    }
    (tail_mask & SIGN_BIT) == 0
}

pub(crate) fn copy_and_validate_output(bytes: &[u8], output: &mut [f32]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    const EXP_STEP: u32 = 0x0080_0000;
    const SIGN_BIT: u32 = 0x8000_0000;

    if output.is_empty() || bytes.len() != output.len().saturating_mul(4) {
        output.fill(f32::NAN);
        return false;
    }
    let words = bytes.as_chunks::<4>().0;
    let (in_chunks, in_tail) = words.as_chunks::<16>();
    let (out_chunks, out_tail) = output.as_chunks_mut::<16>();
    let mut m0 = 0_u32;
    let mut m1 = 0_u32;
    let mut m2 = 0_u32;
    let mut m3 = 0_u32;
    for (in_chunk, out_chunk) in in_chunks.iter().zip(out_chunks) {
        let mut local0 = 0_u32;
        let mut local1 = 0_u32;
        let mut local2 = 0_u32;
        let mut local3 = 0_u32;
        for i in 0..4 {
            let b0 = u32::from_le_bytes(in_chunk[i]);
            let b1 = u32::from_le_bytes(in_chunk[i + 4]);
            let b2 = u32::from_le_bytes(in_chunk[i + 8]);
            let b3 = u32::from_le_bytes(in_chunk[i + 12]);
            local0 |= (b0 & EXP_MASK).wrapping_add(EXP_STEP);
            local1 |= (b1 & EXP_MASK).wrapping_add(EXP_STEP);
            local2 |= (b2 & EXP_MASK).wrapping_add(EXP_STEP);
            local3 |= (b3 & EXP_MASK).wrapping_add(EXP_STEP);
            out_chunk[i] = f32::from_bits(b0);
            out_chunk[i + 4] = f32::from_bits(b1);
            out_chunk[i + 8] = f32::from_bits(b2);
            out_chunk[i + 12] = f32::from_bits(b3);
        }
        m0 |= local0;
        m1 |= local1;
        m2 |= local2;
        m3 |= local3;
    }
    let mut tail_mask = (m0 | m1) | (m2 | m3);
    for (word, dst) in in_tail.iter().zip(out_tail) {
        let bits = u32::from_le_bytes(*word);
        tail_mask |= (bits & EXP_MASK).wrapping_add(EXP_STEP);
        *dst = f32::from_bits(bits);
    }
    if (tail_mask & SIGN_BIT) != 0 {
        output.fill(f32::NAN);
        return false;
    }
    true
}

fn write_u16_le(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}
fn write_u32_le(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn write_u64_le(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

impl From<NativeQ2ProjectionLimits> for hmx_projection::HmxQ2ProjectionLimits {
    fn from(limits: NativeQ2ProjectionLimits) -> Self {
        Self {
            common: limits.common,
            resident_weight_bytes: limits.resident_weight_bytes,
            batch_operations: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn can_reserve_chunks_handles_empty_overflow_alignment_overflow_and_active_arena()
    -> Result<(), Error> {
        struct CapStub(usize);
        impl NativeQ2Submitter for CapStub {
            fn residency_capacity_bytes(&self) -> usize {
                self.0
            }
            fn submit(
                &mut self,
                _columns: usize,
                _rows: usize,
                _weights: &[u8],
                _activation: &[f32],
                _output: &mut [f32],
            ) -> Result<(), Error> {
                Ok(())
            }
        }
        let mut two_caps = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
        two_caps[0] = 2048;
        two_caps[1] = 2048;
        let mut reg = NativeQ2WeightRegistry::from_arena_capacities_for_profile(
            two_caps,
            2,
            crate::HtpArchProfile::v81(),
        )?;
        // Empty chunk list fits even with zero remaining capacity.
        let zero_reg = NativeQ2WeightRegistry::from_arena_capacities_for_profile(
            [0; NATIVE_Q2_MAX_WEIGHT_ARENAS],
            1,
            crate::HtpArchProfile::v81(),
        )?;
        assert!(zero_reg.can_reserve_chunks(&[]));
        assert!(reg.can_reserve_chunks(&[]));
        // Overflow in start + weight_bytes rejects cleanly.
        assert!(!reg.can_reserve_chunks(&[usize::MAX]));

        // Reserve 1152 B in arena 0 (leaving 896 B); 1024 B spills into arena 1.
        assert!(reg.prepare_validated(128, 32, 1152)?.is_some());
        assert!(reg.can_reserve_chunks(&[896]));
        assert!(!reg.can_reserve_chunks(&[897, 2048]));
        assert!(reg.can_reserve_chunks(&[897]));
        // Advance active_arena to 1 by committing a 1152 B chunk into arena 1.
        assert!(reg.prepare_validated(128, 32, 1152)?.is_some());
        assert!(!reg.can_reserve_chunks(&[896, 896]));
        assert!(reg.can_reserve_chunks(&[769]));
        // Default trait implementation rejects usize::MAX overflow and sums boundaries.
        let stub = CapStub(128);
        assert!(stub.can_reserve_chunks(&[]));
        assert!(stub.can_reserve_chunks(&[100, 28]));
        assert!(!stub.can_reserve_chunks(&[100, 29]));
        assert!(!CapStub(usize::MAX).can_reserve_chunks(&[usize::MAX, 1]));
        Ok(())
    }

    #[test]
    fn native_q2_finite_output_evidence_binds_regions_and_preserves_bits() -> Result<(), Error> {
        let bits = [0, 0x8000_0000, 1, 0x807f_ffff, 0x7f7f_ffff, 0xff7f_ffff];
        let mut first = bits.map(f32::from_bits);
        let second = bits.map(f32::from_bits);
        let regions = [
            (first.as_ptr(), first.len()),
            (second.as_ptr(), second.len()),
        ];
        NativeQ2ValidatedOutputs::validate([first.as_slice(), second.as_slice()])?
            .validate_destinations(regions)?;
        assert_eq!(first.map(f32::to_bits), bits);
        assert_eq!(second.map(f32::to_bits), bits);
        assert!(
            NativeQ2ValidatedOutputs::validate([first.as_slice(), second.as_slice()])?
                .validate_destinations([regions[1], regions[0]])
                .is_err()
        );
        assert!(
            NativeQ2ValidatedOutputs::validate([first.as_slice()])?
                .validate_destinations([(first.as_ptr(), first.len() - 1)])
                .is_err()
        );
        assert!(
            NativeQ2ValidatedOutputs::validate([&first[..first.len() - 1]])?
                .validate_destinations([regions[0]])
                .is_err()
        );
        // Consuming evidence ends the immutable borrow; a later mutation needs
        // its own validation and cannot reuse the consumed value.
        for invalid in [0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffc0_1234] {
            first[5] = f32::from_bits(invalid);
            assert!(NativeQ2ValidatedOutputs::validate([first.as_slice()]).is_err());
        }
        Ok(())
    }

    #[test]
    fn native_q2_validated_ffn_inputs_bind_packet_geometry() -> Result<(), Error> {
        let mut registry = NativeQ2WeightRegistry::new(65_536)?;
        let smaller = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let gate = registry
            .prepare_validated(256, 128, 9216)?
            .ok_or(Error::Contract)?;
        let down = registry
            .prepare_validated(128, 256, 9216)?
            .ok_or(Error::Contract)?;
        let activation = [1.0_f32; 128];
        let inputs = FfnChainInputs::new(&smaller, [&activation], [None], None)?;
        let mut image = vec![0xa5_u8; 32_768];
        assert!(
            image_ffn_full_chain_resident_batch(
                crate::HtpArchProfile::v81(),
                crate::HtpAbiVersion::V1GenieX010,
                &mut image,
                0x1000_0000,
                7,
                8192,
                &[],
                [&gate, &gate, &down],
                &inputs,
                None,
            )
            .is_err()
        );
        assert!(image.iter().all(|&byte| byte == 0xa5));
        Ok(())
    }

    #[test]
    fn full_chain_reuses_matching_up_geometry_with_its_own_arena() -> Result<(), Error> {
        let mut registry = NativeQ2WeightRegistry::new(16_384)?;
        let gate = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let mut up = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        up.arena_index = 1;
        let profile = crate::HtpArchProfile::v81();
        let abi = crate::HtpAbiVersion::V1GenieX010;
        let activation = [1.0_f32; 128];
        let mut image = vec![0_u8; 32_768 + 16_384];
        let extra = [HtpBufferDesc {
            base: 0x2000_0000,
            size: 16_384,
            fd: 8,
        }];
        let layout = image_ffn_full_chain_resident_batch(
            profile,
            abi,
            &mut image,
            0x1000_0000,
            7,
            32_768,
            &extra,
            [&gate, &up, &gate],
            &FfnChainInputs::new(&gate, [&activation], [None], None)?,
            None,
        )?;
        assert_eq!(layout.n_bufs, 2);
        let up_tensors = 2 * 24 + 3 * 56;
        let up_op = 2 * 24 + 12 * 56 + 232;
        let mut independently_written = [0_u8; 3 * 56 + 232];
        write_member_descriptors(
            &mut independently_written,
            3,
            1,
            0,
            3 * 56,
            128,
            128,
            up.range.start,
            4608,
            4096,
            4096 + 3 * 512,
            up.hvx_params,
            up.hvx_workers,
            abi,
        )?;
        write_u32_le(
            &mut independently_written,
            3 * 56 + 4,
            crate::HtpOpPassFlags::KEEP_DST_IN_VTCM.bits(),
        );
        assert_eq!(
            image[up_tensors..up_tensors + 3 * 56],
            independently_written[..3 * 56]
        );
        assert_eq!(image[up_op..up_op + 232], independently_written[3 * 56..]);
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Compare every paired chain descriptor with the original single-token builder and reject insufficient scratch"
    )]
    fn native_q2_two_chain_packets_preserve_single_token_descriptors_and_capacity()
    -> Result<(), Error> {
        let weights = vec![0_u8; 4608];
        let mut registry = NativeQ2WeightRegistry::new(16_384)?;
        let handle = registry
            .prepare(128, 128, &weights)?
            .ok_or(Error::Contract)?;
        let arena_start = 32_768;
        let activation0 = [1.0_f32; 128];
        let activation1 = [-0.0_f32; 128];
        let residual0 = [3.0_f32; 128];
        let residual1 = [4.0_f32; 128];
        let extras = [HtpBufferDesc {
            base: 0x2000_0000,
            size: 16_384,
            fd: 8,
        }];
        for secondary in [false, true] {
            let mut handle = handle.clone();
            if secondary {
                handle.arena_index = 1;
            }
            let extra = if secondary { extras.as_slice() } else { &[] };
            let buffers = 1 + usize::from(secondary);
            for (hadamard, add, member_ops, member_tensors) in [
                (None, false, 4_usize, 12_usize),
                (Some(64), false, 5, 14),
                (None, true, 5, 15),
                (Some(64), true, 6, 17),
            ] {
                let mut paired = vec![0_u8; arena_start + 16_384];
                let inputs = FfnChainInputs::new(
                    &handle,
                    [&activation0, &activation1],
                    [
                        add.then_some(residual0.as_slice()),
                        add.then_some(residual1.as_slice()),
                    ],
                    None,
                )?;
                let pair = image_ffn_full_chain_resident_batch(
                    crate::HtpArchProfile::v81(),
                    crate::HtpAbiVersion::V1GenieX010,
                    &mut paired,
                    0x1000_0000,
                    7,
                    arena_start,
                    extra,
                    [&handle; 3],
                    &inputs,
                    hadamard,
                )?;
                assert_eq!(
                    pair.n_ops,
                    u32::try_from(member_ops * 2).map_err(|_| Error::Contract)?
                );
                assert_eq!(
                    pair.n_tensors,
                    u32::try_from(member_tensors * 2).map_err(|_| Error::Contract)?
                );
                assert_eq!(
                    pair.n_bufs,
                    u32::try_from(buffers).map_err(|_| Error::Contract)?
                );
                assert!(pair.output_offsets[0] + 512 <= pair.output_offsets[1]);
                assert!(pair.output_end <= arena_start);
                for token in 0..2 {
                    let activation = [&activation0, &activation1][token];
                    let residual =
                        add.then_some([residual0.as_slice(), residual1.as_slice()][token]);
                    let mut single = vec![0_u8; paired.len()];
                    let original = image_ffn_full_chain_resident_batch(
                        crate::HtpArchProfile::v81(),
                        crate::HtpAbiVersion::V1GenieX010,
                        &mut single,
                        0x1000_0000,
                        7,
                        arena_start,
                        extra,
                        [&handle; 3],
                        &FfnChainInputs::new(&handle, [activation], [residual], None)?,
                        hadamard,
                    )?;
                    let tensor_base = buffers * 24 + token * member_tensors * 56;
                    let ops_base =
                        buffers * 24 + 2 * member_tensors * 56 + token * member_ops * 232;
                    let host_shift = pair.output_offsets[token] - original.output_offsets[0];
                    let scratch_base_pair = {
                        let off = buffers * 24 + 2 * 56;
                        usize::try_from(u64::from_le_bytes(
                            paired[off..off + 8]
                                .try_into()
                                .map_err(|_| Error::Contract)?,
                        ))
                        .map_err(|_| Error::Contract)?
                    };
                    let scratch_base_single = {
                        let off = buffers * 24 + 2 * 56;
                        usize::try_from(u64::from_le_bytes(
                            single[off..off + 8]
                                .try_into()
                                .map_err(|_| Error::Contract)?,
                        ))
                        .map_err(|_| Error::Contract)?
                    };
                    let single_scratch_per_token =
                        3 * 512 + usize::from(hadamard.is_some()) * 512 + usize::from(add) * 512;
                    let scratch_shift = (scratch_base_pair + token * single_scratch_per_token)
                        - scratch_base_single;
                    for index in 0..member_tensors {
                        let offset = tensor_base + index * 56;
                        let mut descriptor: [u8; 56] = paired[offset..offset + 56]
                            .try_into()
                            .map_err(|_| Error::Contract)?;
                        let down_index = 9 + usize::from(hadamard.is_some()) * 2;
                        let is_weight = [0, 3, down_index].contains(&index);
                        let is_host = index == 1
                            || index == 4
                            || (add && (index == down_index + 4 || index == down_index + 5))
                            || (!add && index == down_index + 2);
                        if !is_weight {
                            let data = usize::try_from(u64::from_le_bytes(
                                descriptor[..8].try_into().map_err(|_| Error::Contract)?,
                            ))
                            .map_err(|_| Error::Contract)?;
                            let shift = if is_host { host_shift } else { scratch_shift };
                            descriptor[..8].copy_from_slice(
                                &u64::try_from(data - shift)
                                    .map_err(|_| Error::Contract)?
                                    .to_le_bytes(),
                            );
                        }
                        descriptor[22..24].copy_from_slice(
                            &u16::try_from(index)
                                .map_err(|_| Error::Contract)?
                                .to_le_bytes(),
                        );
                        assert_eq!(
                            descriptor,
                            single[buffers * 24 + index * 56..buffers * 24 + (index + 1) * 56]
                        );
                    }
                    for index in 0..member_ops {
                        let offset = ops_base + index * 232;
                        let mut operation: [u8; 232] = paired[offset..offset + 232]
                            .try_into()
                            .map_err(|_| Error::Contract)?;
                        for field in (200..228).step_by(2) {
                            let global = u16::from_le_bytes(
                                operation[field..field + 2]
                                    .try_into()
                                    .map_err(|_| Error::Contract)?,
                            );
                            if global != u16::MAX {
                                let local = global
                                    - u16::try_from(token * member_tensors)
                                        .map_err(|_| Error::Contract)?;
                                operation[field..field + 2].copy_from_slice(&local.to_le_bytes());
                            }
                        }
                        let original_offset = buffers * 24 + member_tensors * 56 + index * 232;
                        assert_eq!(operation, single[original_offset..original_offset + 232]);
                    }
                    assert!(!output_valid(
                        &paired[pair.output_offsets[token]..pair.output_offsets[token] + 512]
                    ));
                }
                let mut insufficient = vec![0_u8; 8192 + 16_384];
                assert!(
                    image_ffn_full_chain_resident_batch(
                        crate::HtpArchProfile::v81(),
                        crate::HtpAbiVersion::V1GenieX010,
                        &mut insufficient,
                        0x1000_0000,
                        7,
                        8192,
                        &[],
                        [&handle; 3],
                        &FfnChainInputs::new(
                            &handle,
                            [&activation0, &activation1],
                            [None; 2],
                            None
                        )?,
                        hadamard,
                    )
                    .is_err()
                );
            }
        }
        let small = NativeQ2ProjectionLimits::new(128, 128, 24, Duration::from_secs(4))?;
        assert!(small.allocation_bytes() >= 8192 + 2 * 128 * 4 * 8);
        Ok(())
    }

    // Deliberately serialize every member with the original scalar writer.
    // This oracle does not use packet-local descriptor reuse or its relocation.
    #[expect(
        clippy::too_many_arguments,
        reason = "The independent packet oracle binds all frame inputs explicitly"
    )]
    fn reference_multi_packet<const B: usize>(
        bytes: &mut [u8],
        base: u64,
        fd: u32,
        arena_start: usize,
        extras: &[HtpBufferDesc],
        handles: [&NativeQ2WeightHandle; B],
        activations: [&[f32]; B],
        command_bytes: usize,
    ) -> Result<(), Error> {
        let mut arenas = Vec::new();
        for handle in handles {
            if handle.arena_index != 0 && !arenas.contains(&handle.arena_index) {
                arenas.push(handle.arena_index);
            }
        }
        let allocation = bytes.len();
        bytes[..command_bytes].fill(0);
        for buffer in 0..=arenas.len() {
            let descriptor = if buffer == 0 {
                HtpBufferDesc {
                    base,
                    size: allocation,
                    fd,
                }
            } else {
                extras[usize::from(arenas[buffer - 1] - 1)]
            };
            write_u64_le(bytes, buffer * 24, descriptor.base);
            write_u64_le(
                bytes,
                buffer * 24 + 8,
                u64::try_from(descriptor.size).map_err(|_| Error::Contract)?,
            );
            write_u32_le(bytes, buffer * 24 + 20, descriptor.fd);
        }
        let mut offset = command_bytes;
        let mut activation_offsets = [0_usize; B];
        for (member, activation) in activations.iter().enumerate() {
            let repeated = activations[..member]
                .iter()
                .position(|previous| std::ptr::eq(previous.as_ptr(), activation.as_ptr()));
            if let Some(previous) = repeated {
                activation_offsets[member] = activation_offsets[previous];
            } else {
                activation_offsets[member] = offset;
                copy_f32_to_le_bytes(
                    &mut bytes[offset..offset + activation.len() * 4],
                    activation,
                );
                offset = (offset + activation.len() * 4).next_multiple_of(128);
            }
        }
        let tensors = (arenas.len() + 1) * 24;
        let operations = tensors + B * 3 * 56;
        for (member, handle) in handles.into_iter().enumerate() {
            let weight_buffer = arenas.iter().position(|&arena| arena == handle.arena_index);
            let weight_offset = handle.range.start
                + if handle.arena_index == 0 {
                    arena_start
                } else {
                    0
                };
            write_member_descriptors(
                bytes,
                u16::try_from(member * 3).map_err(|_| Error::Contract)?,
                u16::try_from(weight_buffer.map_or(0, |index| index + 1))
                    .map_err(|_| Error::Contract)?,
                tensors + member * 3 * 56,
                operations + member * 232,
                handle.columns,
                handle.rows,
                weight_offset,
                handle.packed_bytes(),
                activation_offsets[member],
                offset,
                handle.hvx_params,
                handle.hvx_workers,
                crate::HtpAbiVersion::V1GenieX010,
            )?;
            for word in bytes[offset..offset + handle.rows * 4]
                .as_chunks_mut::<4>()
                .0
            {
                *word = 0x7fc0_ae51_u32.to_le_bytes();
            }
            offset = (offset + handle.rows * 4).next_multiple_of(128);
        }
        Ok(())
    }

    fn compare_reused_packet<const B: usize>(
        columns: usize,
        command_bytes: usize,
    ) -> Result<(), Error> {
        let mut registry = NativeQ2WeightRegistry::new(1024 * 1024)?;
        let mut small = registry
            .prepare_validated(columns, 32, layout(columns, 32).weights)?
            .ok_or(Error::Contract)?;
        let mut large = registry
            .prepare_validated(columns, 96, layout(columns, 96).weights)?
            .ok_or(Error::Contract)?;
        small.arena_index = 2;
        large.arena_index = 1;
        let mut local = small.clone();
        local.arena_index = 0;
        let mut changed_solver = small.clone();
        changed_solver.hvx_params.0 = 1;
        changed_solver.member_descriptors = prepare_member_descriptors(
            columns,
            changed_solver.rows,
            changed_solver.packed_bytes(),
            changed_solver.hvx_params,
            changed_solver.hvx_workers,
        )?;
        let fixtures = [small, large, local, changed_solver];
        let extras = [
            HtpBufferDesc {
                base: 0x2_0000,
                size: 1024 * 1024,
                fd: 31,
            },
            HtpBufferDesc {
                base: 0x3_0000,
                size: 1024 * 1024,
                fd: 47,
            },
        ];
        let inputs: Vec<Vec<f32>> = (0..B)
            .map(|token| {
                (0..columns)
                    .map(|lane| [0.0, -0.0, f32::from_bits(1), -1.5][(token + lane) % 4])
                    .collect()
            })
            .collect();
        let arena_start = 320 * 1024;
        for fixture_count in [1, 2, 3, 4] {
            let handles: [&NativeQ2WeightHandle; B] =
                std::array::from_fn(|member| &fixtures[member % fixture_count]);
            for shared in [false, true] {
                let activations: [&[f32]; B] = std::array::from_fn(|member| {
                    inputs[if shared { member / 2 } else { member }].as_slice()
                });
                let mut actual = vec![0xa5_u8; arena_start + 256 * 1024];
                let mut expected = actual.clone();
                reference_multi_packet(
                    &mut expected,
                    0x1_0000,
                    17,
                    arena_start,
                    &extras,
                    handles,
                    activations,
                    command_bytes,
                )?;
                image_multi_resident_with_pad(
                    crate::HtpAbiVersion::V1GenieX010,
                    &mut actual,
                    0x1_0000,
                    17,
                    arena_start,
                    &extras,
                    handles,
                    activations,
                    command_bytes,
                )?;
                assert_eq!(actual, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn native_q2_reused_packet_geometry_matches_complete_scalar_frames() -> Result<(), Error> {
        for columns in [128, 384, 6272] {
            compare_reused_packet::<2>(columns, 2048)?;
            compare_reused_packet::<3>(columns, 2048)?;
            compare_reused_packet::<4>(columns, 2048)?;
            compare_reused_packet::<4>(columns, 4096)?;
            compare_reused_packet::<6>(columns, 4096)?;
            compare_reused_packet::<8>(columns, 4096)?;
            compare_reused_packet::<10>(columns, 8192)?;
        }
        Ok(())
    }

    #[test]
    fn native_q2_extended_packets_fit_only_the_admitted_mapping() {
        assert_eq!(resident_packet_limit(128, 96), 8);
        for (columns, rows) in [(128, 32), (5120, 17_408), (17_408, 5120), (17_408, 17_408)] {
            assert_eq!(resident_packet_limit(columns, rows), 10);
        }
    }

    #[test]
    fn native_q2_reused_packet_geometry_refuses_invalid_members_before_writing() -> Result<(), Error>
    {
        let mut registry = NativeQ2WeightRegistry::new(4096)?;
        let first = registry
            .prepare_validated(128, 32, 1152)?
            .ok_or(Error::Contract)?;
        for failure in 0..5 {
            let mut repeated = first.clone();
            let activation = [1.0; 128];
            let mut second_activation = activation.as_slice();
            match failure {
                0 => repeated.columns = 256,
                1 => repeated.range.end -= 1,
                2 => repeated.arena_index = 1,
                3 => repeated.range = 8192..9344,
                4 => second_activation = &activation[..127],
                _ => return Err(Error::Contract),
            }
            let mut bytes = vec![0xa5_u8; 8192];
            let before = bytes.clone();
            assert!(
                image_multi_resident(
                    crate::HtpAbiVersion::V1GenieX010,
                    &mut bytes,
                    0x1_0000,
                    17,
                    4096,
                    &[],
                    [&first, &repeated],
                    [&activation, second_activation]
                )
                .is_err()
            );
            assert_eq!(bytes, before);
        }
        Ok(())
    }

    fn reference_hvx_params(columns: usize, rows: usize) -> Result<(u8, u32, u32), Error> {
        // Independently expand the signed solver's allocations rather than call
        // the production helper or reuse its bit-shift/prefetch loop.
        let row_size = columns.div_ceil(128) * 5120;
        let activation = (columns * 4).next_multiple_of(512);
        let output = (rows * 4).div_ceil(8).next_multiple_of(128) * 8;
        let budget = 7 * 1024 * 1024;
        for prefetch in [16_u8, 8, 4, 2, 1] {
            let weights =
                (usize::from(prefetch) * columns.div_ceil(64) * 640).next_multiple_of(256) * 8;
            let total = row_size.next_multiple_of(256) + activation.max(output + weights);
            if total <= budget {
                return Ok((
                    prefetch,
                    u32::try_from(row_size).map_err(|_| Error::Contract)?,
                    u32::try_from(total).map_err(|_| Error::Contract)?,
                ));
            }
        }
        Err(Error::Contract)
    }

    #[test]
    fn native_q2_resident_hvx_plans_match_independent_solver_and_wire() -> Result<(), Error> {
        for columns in [128, 384, 5120, 6144, 6272, 17_408] {
            for rows in [32, 96, 5120, 17_408] {
                let expected = reference_hvx_params(columns, rows)?;
                let extent = layout(columns, rows).weights;
                let mut registry = NativeQ2WeightRegistry::new(extent)?;
                let handle = registry
                    .prepare_validated(columns, rows, extent)?
                    .ok_or(Error::Contract)?;
                assert_eq!(handle.hvx_params, expected);
                let mut actual = [0_u8; 1024];
                handle.write_member(
                    &mut actual,
                    crate::HtpAbiVersion::V1GenieX010,
                    24,
                    192,
                    0,
                    0,
                    1024,
                    4096,
                    8192,
                )?;
                let kernel = 192 + 72;
                assert_eq!(actual[kernel], 7);
                assert_eq!(actual[kernel + 4], 8);
                assert_eq!(actual[kernel + 6], expected.0);
                for (offset, value) in [(16, 576), (20, 640), (24, expected.1), (28, expected.2)] {
                    assert_eq!(
                        &actual[kernel + offset..kernel + offset + 4],
                        &value.to_le_bytes()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_q2_cached_resident_frame_matches_transient_and_refuses_invalid_plan()
    -> Result<(), Error> {
        for columns in [128, 384, 6272] {
            for rows in [32, 96] {
                let active = layout(columns, rows);
                let mut weights = vec![0x55_u8; active.weights];
                for tile in weights.as_chunks_mut::<576>().0 {
                    tile[512..].fill(0);
                }
                let mut registry = NativeQ2WeightRegistry::new(weights.len())?;
                let handle = registry
                    .prepare(columns, rows, &weights)?
                    .ok_or(Error::Contract)?;
                let arena_start = (active.output + rows * 4).next_multiple_of(128);
                let activation: Vec<_> = (0..columns)
                    .map(|lane| [0.0, -0.0, f32::from_bits(1), -1.5][lane % 4])
                    .collect();
                let mut expected = vec![0xa5_u8; active.allocation];
                image_for_profile(
                    crate::HtpArchProfile::v81(),
                    crate::HtpAbiVersion::V1GenieX010,
                    &mut expected,
                    0x1_0000,
                    17,
                    columns,
                    rows,
                    &weights,
                    &activation,
                )?;
                let mut actual = vec![0xa5_u8; active.allocation];
                actual[arena_start..arena_start + weights.len()].copy_from_slice(&weights);
                let frame = image_resident(
                    crate::HtpAbiVersion::V1GenieX010,
                    &mut actual,
                    0x1_0000,
                    17,
                    arena_start,
                    &[],
                    &handle,
                    &activation,
                )?;
                assert_eq!(frame.output, active.output);
                assert_eq!(frame.n_bufs, 1);
                assert_eq!(actual, expected);
            }
        }
        let mut registry = NativeQ2WeightRegistry::new(8192)?;
        for (columns, rows) in [(0, 32), (129, 32), (128, 0), (128, 33), (17_536, 32)] {
            assert!(registry.prepare_validated(columns, rows, 1152).is_err());
            assert_eq!(registry.used_bytes(), 0);
            assert_eq!(registry.remaining_bytes(), 8192);
        }
        let weights = vec![0_u8; layout(128, 32).weights];
        let handle = registry
            .prepare(128, 32, &weights)?
            .ok_or(Error::Contract)?;
        assert_eq!(registry.range(&handle)?, 0..1152);
        Ok(())
    }

    #[test]
    fn hvx_mv_params_matches_signed_ggml_hexagon_solver() -> Result<(), Error> {
        let profile = crate::HtpArchProfile::v81();
        let (prefetch_128, row_128, vtcm_128) = hvx_mv_params_for_profile(profile, 128, 17_408)?;
        assert_eq!(prefetch_128, 16);
        assert_eq!(row_128, 5_120);
        assert_eq!(vtcm_128, 238_592);

        let (prefetch_5120, row_5120, vtcm_5120) =
            hvx_mv_params_for_profile(profile, 5120, 17_408)?;
        assert_eq!(prefetch_5120, 16);
        assert_eq!(row_5120, 204_800);
        assert_eq!(vtcm_5120, 6_828_032);
        assert!(vtcm_5120 <= NATIVE_Q2_VTCM_REQUEST_BYTES);

        let (prefetch_6144, row_6144, vtcm_6144) = hvx_mv_params_for_profile(profile, 6144, 5120)?;
        assert_eq!(prefetch_6144, 8);
        assert_eq!(row_6144, 245_760);
        assert_eq!(vtcm_6144, 4_198_400);
        assert!(vtcm_6144 <= NATIVE_Q2_VTCM_REQUEST_BYTES);

        let (prefetch_17408, row_17408, vtcm_17408) =
            hvx_mv_params_for_profile(profile, 17_408, 5120)?;
        assert_eq!(prefetch_17408, 4);
        assert_eq!(row_17408, 696_320);
        assert_eq!(vtcm_17408, 6_287_360);
        assert!(vtcm_17408 <= NATIVE_Q2_VTCM_REQUEST_BYTES);
        Ok(())
    }

    #[test]
    fn native_q2_limits_and_resident_registry_validate_scales_and_extents() -> Result<(), Error> {
        let limits = NativeQ2ProjectionLimits::new(17_408, 17_408, 24_000, Duration::from_mins(1))?
            .with_resident_weights(NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES)?;
        assert_eq!(limits.maximum_columns(), 17_408);
        assert_eq!(limits.maximum_rows(), 17_408);
        assert_eq!(
            limits.resident_weight_bytes(),
            NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES
        );
        assert_eq!(
            limits.allocation_bytes(),
            NATIVE_Q2_MAX_WORKING_BYTES + NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES
        );

        // Verify 56-projection multi-arena split (962,887,680 bytes -> [502,824,960, 460,062,720]).
        let multi_limits =
            NativeQ2ProjectionLimits::new(17_408, 17_408, 24_000, Duration::from_mins(1))?
                .with_resident_weights(962_887_680)?;
        let (caps, count) = arena_capacities(962_887_680).ok_or(Error::Contract)?;
        assert_eq!(count, 2);
        assert_eq!(&caps[..6], &[502_824_960, 460_062_720, 0, 0, 0, 0]);
        assert!(caps[6..].iter().all(|&c| c == 0));
        assert_eq!(
            multi_limits.allocation_bytes(),
            NATIVE_Q2_MAX_WORKING_BYTES + 962_887_680
        );

        // Verify 112-projection 4-arena split (1,925,775,360 bytes -> alternating [502,824,960, 460,062,720, 502,824,960, 460,062,720]).
        let quad_limits =
            NativeQ2ProjectionLimits::new(17_408, 17_408, 24_000, Duration::from_mins(1))?
                .with_resident_weights(1_925_775_360)?;
        let (quad_caps, quad_count) = arena_capacities(1_925_775_360).ok_or(Error::Contract)?;
        assert_eq!(quad_count, 4);
        assert_eq!(
            &quad_caps[..6],
            &[502_824_960, 460_062_720, 502_824_960, 460_062_720, 0, 0]
        );
        assert!(quad_caps[6..].iter().all(|&c| c == 0));
        assert_eq!(
            quad_limits.allocation_bytes(),
            NATIVE_Q2_MAX_WORKING_BYTES + 1_925_775_360
        );

        // Verify 168-projection 6-arena split (2,888,663,040 bytes -> alternating 6-arena steps).
        let six_limits =
            NativeQ2ProjectionLimits::new(17_408, 17_408, 24_000, Duration::from_mins(1))?
                .with_resident_weights(2_888_663_040)?;
        let (six_caps, six_count) = arena_capacities(2_888_663_040).ok_or(Error::Contract)?;
        assert_eq!(six_count, 6);
        assert_eq!(
            &six_caps[..6],
            &[
                502_824_960,
                460_062_720,
                502_824_960,
                460_062_720,
                502_824_960,
                460_062_720
            ]
        );
        assert!(six_caps[6..].iter().all(|&c| c == 0));
        assert_eq!(
            six_limits.allocation_bytes(),
            NATIVE_Q2_MAX_WORKING_BYTES + 2_888_663_040
        );

        let mut registry = NativeQ2WeightRegistry::new(4096)?;
        let mut weights = vec![0x55_u8; layout(128, 32).weights];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = 0x3800_u16.to_le_bytes(); // 0.5 in FP16 (non-unit finite scale).
            }
        }
        let handle = registry
            .prepare(128, 32, &weights)?
            .ok_or(Error::Contract)?;
        assert_eq!(handle.arena_index(), 0);
        assert_eq!(handle.columns(), 128);
        assert_eq!(handle.rows(), 32);
        assert_eq!(handle.packed_bytes(), 1152);

        // NaN FP16 scale must reject in every lane of the 64-byte scale block.
        for lane in 0..32 {
            let mut bad = weights.clone();
            bad[512 + lane * 2..514 + lane * 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
            assert!(registry.prepare(128, 32, &bad).is_err());
            bad[512 + lane * 2..514 + lane * 2].copy_from_slice(&0xfc00_u16.to_le_bytes());
            assert!(registry.prepare(128, 32, &bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn coalesced_finiteness_and_batch_resident_descriptors_preserve_contract() -> Result<(), Error>
    {
        for len in [1, 15, 16, 17, 32, 128] {
            let mut values = vec![-1.25_f32; len];
            assert!(is_finite_f32_slice(&values));
            let mut bytes = Vec::with_capacity(len * 4);
            for &v in &values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            assert!(output_valid(&bytes));
            let mut copied = vec![0.0_f32; len];
            assert!(copy_and_validate_output(&bytes, &mut copied));
            assert_eq!(copied, values);
            for pos in [0, len / 2, len - 1] {
                values[pos] = f32::NAN;
                assert!(!is_finite_f32_slice(&values));
                values[pos] = f32::NEG_INFINITY;
                assert!(!is_finite_f32_slice(&values));
                values[pos] = 0.5;
                let mut bad_bytes = bytes.clone();
                bad_bytes[pos * 4..pos * 4 + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
                assert!(!output_valid(&bad_bytes));
                assert!(!copy_and_validate_output(&bad_bytes, &mut copied));
            }
        }

        let mut registry = NativeQ2WeightRegistry::new(16_384)?;
        let mut weights = vec![0x55_u8; layout(128, 32).weights];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = 0x3c00_u16.to_le_bytes();
            }
        }
        let h0 = registry
            .prepare(128, 32, &weights)?
            .ok_or(Error::Contract)?;
        let h1 = registry
            .prepare(128, 32, &weights)?
            .ok_or(Error::Contract)?;
        let arena_start = 8192;
        let mut arena = vec![0_u8; arena_start + 4096];
        let activation = vec![1.5_f32; 128];
        let batch = image_batch_resident(
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &[],
            [&h0, &h1],
            &activation,
        )?;
        assert_eq!(batch.n_bufs, 1);
        assert_eq!(batch.output_offsets, [2560, 2688]);
        assert_eq!(batch.output_end, 2816);
        assert_eq!(
            u64::from_le_bytes(arena[0..8].try_into().map_err(|_| Error::Contract)?),
            0x1000_0000
        );
        assert_eq!(
            u32::from_le_bytes(arena[20..24].try_into().map_err(|_| Error::Contract)?),
            7
        );
        // Member 1 tensor indices are 3, 4, 5 and op_desc starts at 24 + 6*56 + 232 = 592.
        assert_eq!(
            u16::from_le_bytes(
                arena[24 + 3 * 56 + 22..24 + 3 * 56 + 24]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            3
        );
        assert_eq!(
            u16::from_le_bytes(
                arena[592 + 200..592 + 202]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            3
        );
        assert_eq!(
            u16::from_le_bytes(
                arena[592 + 202..592 + 204]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            4
        );
        assert_eq!(
            u16::from_le_bytes(
                arena[592 + 220..592 + 222]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            5
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "Keep multi-arena deduplication, 4/8-op batching and 3/6-op FFN SwiGLU checks together"
    )]
    fn multi_arena_resident_descriptors_deduplicate_buffers_and_route_bi() -> Result<(), Error> {
        let mut multi_reg = NativeQ2WeightRegistry::new(962_887_680)?;
        let h_arena0 = multi_reg
            .prepare_validated(5120, 17_408, 502_824_960)?
            .ok_or(Error::Contract)?;
        assert_eq!(h_arena0.arena_index(), 0);
        let h_arena1 = multi_reg
            .prepare_validated(128, 32, 1152)?
            .ok_or(Error::Contract)?;
        assert_eq!(h_arena1.arena_index(), 1);
        assert_eq!(multi_reg.arena_used_bytes(0), 502_824_960);
        assert_eq!(multi_reg.arena_used_bytes(1), 1152);
        let arena_start = 4096_usize;
        let mut arena = vec![0_u8; arena_start + 4096];
        let activation = vec![1.0_f32; 128];
        let extra = [HtpBufferDesc {
            base: 0x2000_0000,
            size: 4096,
            fd: 9,
        }];
        let single_multi = image_resident(
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &extra,
            &h_arena1,
            &activation,
        )?;
        assert_eq!(single_multi.n_bufs, 2);
        // bufs[1] is at 24..48, weight_desc is at 48..104 with bi = 1 at 48 + 20 = 68.
        assert_eq!(
            u64::from_le_bytes(arena[24..32].try_into().map_err(|_| Error::Contract)?),
            0x2000_0000
        );
        assert_eq!(
            u32::from_le_bytes(arena[44..48].try_into().map_err(|_| Error::Contract)?),
            9
        );
        assert_eq!(
            u16::from_le_bytes(arena[68..70].try_into().map_err(|_| Error::Contract)?),
            1
        );

        let batch_multi = image_batch_resident(
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &extra,
            [&h_arena1, &h_arena1],
            &activation,
        )?;
        assert_eq!(batch_multi.n_bufs, 2);
        // Both members share Arena 1 -> deduplicated into bufs[1] (bi = 1).
        assert_eq!(
            u16::from_le_bytes(
                arena[48 + 20..48 + 22]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            1
        );
        assert_eq!(
            u16::from_le_bytes(
                arena[48 + 3 * 56 + 20..48 + 3 * 56 + 22]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            1
        );

        let act1 = vec![2.5_f32; 128];
        let multi4 = image_multi_resident(
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &extra,
            [&h_arena1, &h_arena1, &h_arena1, &h_arena1],
            [&activation, &activation, &act1, &act1],
        )?;
        assert_eq!(multi4.n_bufs, 2);
        // Two unique 512-byte activations at 2048 and 2560; 4 outputs at 3072, 3200, 3328, 3456.
        assert_eq!(multi4.output_offsets, [3072, 3200, 3328, 3456]);
        assert_eq!(multi4.output_end, 3584);

        // Verify 8-op multi-resident batch and fused FFN SwiGLU 3-op packet.
        let arena8_start = 16_384_usize;
        let mut arena8 = vec![0_u8; arena8_start + 4096];
        let multi8 = image_multi_resident(
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena8,
            0x1000_0000,
            7,
            arena8_start,
            &extra,
            [
                &h_arena1, &h_arena1, &h_arena1, &h_arena1, &h_arena1, &h_arena1, &h_arena1,
                &h_arena1,
            ],
            [
                &activation,
                &activation,
                &act1,
                &act1,
                &activation,
                &activation,
                &act1,
                &act1,
            ],
        )?;
        assert_eq!(multi8.n_bufs, 2);
        assert_eq!(multi8.output_offsets[0], 5120);
        assert_eq!(multi8.output_end, 5120 + 8 * 128);

        let swiglu = image_ffn_swiglu_resident_for_profile(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &extra,
            &h_arena1,
            &h_arena1,
            &activation,
        )?;
        assert_eq!(swiglu.n_bufs, 2);
        assert_eq!(swiglu.output_offset, 2560);
        assert_eq!(swiglu.output_end, 2688);
        // Verify GluSwiglu opcode (22) at Op 2 and KEEP_DST_IN_VTCM (1) on Op 0 & Op 1.
        let ops_base = 2 * 24 + 9 * 56;
        assert_eq!(
            u32::from_le_bytes(
                arena[ops_base + 4..ops_base + 8]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM.bits()
        );
        assert_eq!(
            u32::from_le_bytes(
                arena[ops_base + 232 + 4..ops_base + 232 + 8]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM.bits()
        );
        assert_eq!(
            u32::from_le_bytes(
                arena[ops_base + 2 * 232..ops_base + 2 * 232 + 4]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            crate::htp_ops::HtpOpCode::GluSwiglu
                .wire_id(crate::HtpAbiVersion::V1GenieX010)
                .ok_or(Error::Contract)?
        );
        assert_eq!(
            u32::from_le_bytes(
                arena[ops_base + 2 * 232 + 4..ops_base + 2 * 232 + 8]
                    .try_into()
                    .map_err(|_| Error::Contract)?
            ),
            crate::htp_ops::HtpOpPassFlags::READ_SRC0_FROM_VTCM
                .union(crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM)
                .bits()
        );

        let swiglu_multi2 = image_ffn_swiglu_multi2_resident_for_profile(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena8,
            0x1000_0000,
            7,
            arena8_start,
            &extra,
            &h_arena1,
            &h_arena1,
            [&activation, &act1],
        )?;
        assert_eq!(swiglu_multi2.n_bufs, 2);
        // cmd_pad = 4096; two 512B activations at 4096 and 4608; four intermediate
        // 128B outputs at 5120, 5248, 5376, 5504; two SwiGLU outputs at 5632 and 5760.
        assert_eq!(swiglu_multi2.output_offsets, [5632, 5760]);
        assert_eq!(swiglu_multi2.output_end, 5888);
        let ops6_base = 2 * 24 + 18 * 56;
        for glu_idx in [2_usize, 5] {
            assert_eq!(
                u32::from_le_bytes(
                    arena8[ops6_base + glu_idx * 232..ops6_base + glu_idx * 232 + 4]
                        .try_into()
                        .map_err(|_| Error::Contract)?
                ),
                crate::htp_ops::HtpOpCode::GluSwiglu
                    .wire_id(crate::HtpAbiVersion::V1GenieX010)
                    .ok_or(Error::Contract)?
            );
        }

        // Verify 6-op full intra-layer FFN VTCM chain (gate + up + GluSwiglu + Hadamard + down + Add).
        let h_down = multi_reg
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let h_gate128 = multi_reg
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let extra_large = [HtpBufferDesc {
            base: 0x2000_0000,
            size: 32_768,
            fd: 9,
        }];
        let chain = image_ffn_full_chain_resident_batch(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena8,
            0x1000_0000,
            7,
            arena8_start,
            &extra_large,
            [&h_gate128, &h_gate128, &h_down],
            &FfnChainInputs::new(&h_gate128, [&activation], [Some(&act1)], None)?,
            Some(64),
        )?;
        assert_eq!(chain.n_bufs, 2);
        assert_eq!(chain.n_tensors, 17);
        assert_eq!(chain.n_ops, 6);
        let chain_ops_base = 2 * 24 + 17 * 56;
        let expected_opcodes = [
            crate::htp_ops::HtpOpCode::MulMat
                .wire_id(crate::HtpAbiVersion::V1GenieX010)
                .ok_or(Error::Contract)?,
            crate::htp_ops::HtpOpCode::MulMat
                .wire_id(crate::HtpAbiVersion::V1GenieX010)
                .ok_or(Error::Contract)?,
            crate::htp_ops::HtpOpCode::GluSwiglu
                .wire_id(crate::HtpAbiVersion::V1GenieX010)
                .ok_or(Error::Contract)?,
            crate::htp_ops::HtpOpCode::Hadamard
                .wire_id(crate::HtpAbiVersion::V1GenieX010)
                .ok_or(Error::Contract)?,
            crate::htp_ops::HtpOpCode::MulMat
                .wire_id(crate::HtpAbiVersion::V1GenieX010)
                .ok_or(Error::Contract)?,
            crate::htp_ops::HtpOpCode::Add
                .wire_id(crate::HtpAbiVersion::V1GenieX010)
                .ok_or(Error::Contract)?,
        ];
        for (op_idx, expected_op) in expected_opcodes.into_iter().enumerate() {
            let op_off = chain_ops_base + op_idx * 232;
            assert_eq!(
                u32::from_le_bytes(
                    arena8[op_off..op_off + 4]
                        .try_into()
                        .map_err(|_| Error::Contract)?
                ),
                expected_op
            );
        }

        // Verify V2Hexagon20 ABI emits V2 wire IDs (GluSwiglu=23, Hadamard=72) in the same chain.
        let _chain_v2 = image_ffn_full_chain_resident_batch(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V2Hexagon20,
            &mut arena8,
            0x1000_0000,
            7,
            arena8_start,
            &extra_large,
            [&h_gate128, &h_gate128, &h_down],
            &FfnChainInputs::new(&h_gate128, [&activation], [Some(&act1)], None)?,
            Some(64),
        )?;
        for (op_idx, expected_v2_op) in [4_u32, 4, 23, 72, 4, 1].into_iter().enumerate() {
            let op_off = chain_ops_base + op_idx * 232;
            assert_eq!(
                u32::from_le_bytes(
                    arena8[op_off..op_off + 4]
                        .try_into()
                        .map_err(|_| Error::Contract)?
                ),
                expected_v2_op
            );
        }

        // Verify 6-arena total_used accounting across arenas 4 and 5.
        let mut six_reg = NativeQ2WeightRegistry::new(2_888_663_040)?;
        for expected_arena in 0..6_u16 {
            let step = if expected_arena % 2 == 0 {
                NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES
            } else {
                NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES
            };
            let h = six_reg
                .prepare_validated(5120, 17_408, step)?
                .ok_or(Error::Contract)?;
            assert_eq!(h.arena_index(), expected_arena);
        }
        assert_eq!(six_reg.used_bytes(), 2_888_663_040);
        assert_eq!(six_reg.remaining_bytes(), 0);

        // Verify Hexagon v73 (4 HVX threads, 2 MiB VTCM) parameter solver and partial-arena registry.
        let v73 = crate::HtpArchProfile::v73_default();
        assert_eq!(
            hvx_mv_params_for_profile(v73, 5120, 17_408)?,
            (8, 204_800, 1_912_832)
        );
        assert_eq!(
            hvx_mv_params_for_profile(v73, 17_408, 5120)?,
            (1, 696_320, 1_413_120)
        );
        let wire_v73 = start_wire_for_profile(v73, 1, 64 * 1024)?;
        assert_eq!(
            u32::from_le_bytes([wire_v73[16], wire_v73[17], wire_v73[18], wire_v73[19]]),
            4
        );
        assert_eq!(
            u32::from_le_bytes([wire_v73[24], wire_v73[25], wire_v73[26], wire_v73[27]]),
            2 * 1024 * 1024
        );
        let mut partial_caps = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
        partial_caps[0] = NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES;
        partial_caps[1] = NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES;
        let mut v73_reg =
            NativeQ2WeightRegistry::from_arena_capacities_for_profile(partial_caps, 2, v73)?;
        assert_eq!(
            v73_reg.remaining_bytes(),
            NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES + NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES
        );
        let h_v73 = v73_reg
            .prepare_validated(17_408, 5120, NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES)?
            .ok_or(Error::Contract)?;
        assert_eq!(h_v73.arena_index(), 0);
        assert!(
            v73_reg
                .prepare_validated(5120, 17_408, 460_062_721)?
                .is_none()
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verify every LoRA side-branch FFN chain descriptor, VTCM double-consume avoidance, alignment and poison region together"
    )]
    fn ffn_full_chain_lora_descriptors_avoid_vtcm_double_consume_and_poison_lora_out()
    -> Result<(), Error> {
        let mut reg = NativeQ2WeightRegistry::new(65_536)?;
        let h_gate = reg
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let h_up = reg
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let h_down = reg
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let activation = [1.5_f32; 128];
        let residual = [0.25_f32; 128];
        let lora_a: Vec<f32> = (0..128)
            .map(|idx| f32::from(i16::try_from(idx % 5).unwrap_or(0) - 2) * 0.5)
            .collect();
        let arena_start = working_allocation(128, 128);
        let read_u32 = |buf: &[u8], off: usize| -> Result<u32, Error> {
            Ok(u32::from_le_bytes(
                buf[off..off + 4].try_into().map_err(|_| Error::Contract)?,
            ))
        };
        for (hadamard, add, expected_ops, expected_tensors) in [
            (None, false, 5_u32, 15_u32),
            (Some(64), false, 6, 17),
            (None, true, 6, 18),
            (Some(64), true, 7, 20),
        ] {
            let mut arena = vec![0xff_u8; arena_start + 32_768];
            let layout = image_ffn_full_chain_resident_batch(
                crate::HtpArchProfile::v81(),
                crate::HtpAbiVersion::V1GenieX010,
                &mut arena,
                0x1000_0000,
                7,
                arena_start,
                &[],
                [&h_gate, &h_up, &h_down],
                &FfnChainInputs::new(
                    &h_gate,
                    [&activation],
                    [add.then_some(residual.as_slice())],
                    Some(&lora_a),
                )?,
                hadamard,
            )?;
            assert_eq!(layout.n_bufs, 1);
            assert_eq!(layout.n_ops, expected_ops);
            assert_eq!(layout.n_tensors, expected_tensors);
            let lora_off = layout.lora_out_offsets[0].ok_or(Error::Contract)?;
            let output_offset = layout.output_offsets[0];
            assert!(lora_off + 128 <= output_offset);
            assert!(layout.output_end <= arena_start);
            assert!(!output_valid(&arena[lora_off..lora_off + 128]));
            assert!(!output_valid(&arena[output_offset..output_offset + 512]));

            let tensors_base = 24;
            let ops_base =
                tensors_base + usize::try_from(expected_tensors).map_err(|_| Error::Contract)? * 56;
            // Op 2 (GluSwiglu): reads src0/src1 from VTCM, MUST clear KEEP_DST_IN_VTCM.
            let glu_op = ops_base + 2 * 232;
            assert_eq!(
                read_u32(&arena, glu_op)?,
                crate::htp_ops::HtpOpCode::GluSwiglu
                    .wire_id(crate::HtpAbiVersion::V1GenieX010)
                    .ok_or(Error::Contract)?
            );
            assert_eq!(
                read_u32(&arena, glu_op + 4)?,
                crate::htp_ops::HtpOpPassFlags::READ_SRC0_FROM_VTCM
                    .union(crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM)
                    .bits()
            );

            // Op 3 (F32 MUL_MAT for lora_a): opcode=4, flags=0, kernel=4, n_threads=1, n_prefetch=4.
            let lora_op = ops_base + 3 * 232;
            assert_eq!(
                read_u32(&arena, lora_op)?,
                crate::htp_ops::HtpOpCode::MulMat
                    .wire_id(crate::HtpAbiVersion::V1GenieX010)
                    .ok_or(Error::Contract)?
            );
            assert_eq!(read_u32(&arena, lora_op + 4)?, 0);
            assert_eq!(arena[lora_op + 72], 4);
            assert_eq!(arena[lora_op + 76], 1);
            assert_eq!(arena[lora_op + 78], 4);
            assert_eq!(read_u32(&arena, lora_op + 72 + 24)?, 128 * 4);
            assert_eq!(
                read_u32(&arena, lora_op + 72 + 28)?,
                4 * 128 * 4 + 128 * 4 + 128
            );
            // Verify lora_a weight tensor (ti=9) has flags=1, ne=[128,32], row 0 populated and rows 1..32 zeroed.
            let lora_w_desc = tensors_base + 9 * 56;
            let lora_a_buf = usize::try_from(u64::from_le_bytes(
                arena[lora_w_desc..lora_w_desc + 8]
                    .try_into()
                    .map_err(|_| Error::Contract)?,
            ))
            .map_err(|_| Error::Contract)?;
            assert_eq!(read_u32(&arena, lora_w_desc + 12)?, 1);
            assert_eq!(read_u32(&arena, lora_w_desc + 24)?, 128);
            assert_eq!(read_u32(&arena, lora_w_desc + 28)?, 32);
            for (idx, chunk) in arena[lora_a_buf..lora_a_buf + 512]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                assert_eq!(*chunk, lora_a[idx].to_le_bytes());
            }
            assert!(
                arena[lora_a_buf + 512..lora_a_buf + 32 * 512]
                    .iter()
                    .all(|&b| b == 0)
            );

            // Consumer of swiglu_out (Op 4: Hadamard if present, else down) clears READ_SRC*.
            if hadamard.is_some() {
                let had_op = ops_base + 4 * 232;
                assert_eq!(
                    read_u32(&arena, had_op)?,
                    crate::htp_ops::HtpOpCode::Hadamard
                        .wire_id(crate::HtpAbiVersion::V1GenieX010)
                        .ok_or(Error::Contract)?
                );
                assert_eq!(
                    read_u32(&arena, had_op + 4)?,
                    crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM.bits()
                );
                let down_op = ops_base + 5 * 232;
                let expected_down = if add {
                    crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM
                        .union(crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM)
                        .bits()
                } else {
                    crate::htp_ops::HtpOpPassFlags::READ_SRC1_FROM_VTCM.bits()
                };
                assert_eq!(read_u32(&arena, down_op + 4)?, expected_down);
            } else {
                let down_op = ops_base + 4 * 232;
                let expected_down = if add {
                    crate::htp_ops::HtpOpPassFlags::KEEP_DST_IN_VTCM.bits()
                } else {
                    0
                };
                assert_eq!(read_u32(&arena, down_op + 4)?, expected_down);
            }
        }
        // Reject nonfinite lora_a and mismatched length.
        let mut bad_a = lora_a;
        bad_a[17] = f32::NAN;
        assert!(FfnChainInputs::new(&h_gate, [&activation], [None], Some(&bad_a)).is_err());
        assert!(FfnChainInputs::new(&h_gate, [&activation], [None], Some(&bad_a[..127])).is_err());
        Ok(())
    }

    #[test]
    fn native_registry_can_reserve_chunks_checks_per_arena_fit_across_boundaries()
    -> Result<(), Error> {
        let mut caps = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
        caps[0] = 2048;
        caps[1] = 2048;
        let mut reg = NativeQ2WeightRegistry::from_arena_capacities_for_profile(
            caps,
            2,
            crate::HtpArchProfile::v81(),
        )?;
        // Total remaining is 4096, and 1536 + 1536 = 3072 <= 4096,
        // so chunk 0 fits in arena 0 and chunk 1 fits in arena 1.
        assert!(reg.can_reserve_chunks(&[1536, 1536]));
        // 1536 + 1536 + 1024 = 4096, but chunk 1 leaves only 512 in arena 1 so chunk 2 cannot fit.
        assert!(!reg.can_reserve_chunks(&[1536, 1536, 1024]));
        // Alignment padding can push a chunk past an arena boundary: 1280 + 1152 = 2432 > 2048,
        // leaving 768 unused in arena 0 and putting chunk 1 in arena 1 (leaving 896 in arena 1).
        assert!(reg.can_reserve_chunks(&[1280, 1152]));
        assert!(!reg.can_reserve_chunks(&[1280, 1152, 1024]));
        // Verify reservation matches simulation.
        assert!(reg.prepare_validated(128, 32, 1280)?.is_some());
        assert!(reg.prepare_validated(128, 32, 1152)?.is_some());
        assert!(reg.prepare_validated(128, 32, 1024)?.is_none());
        Ok(())
    }

    #[test]
    fn poll_mmap_guard_and_abi_options_enforce_bounds() -> Result<(), Error> {
        assert_eq!(
            CompletionPollPolicy::default(),
            CompletionPollPolicy::HybridMs(50)
        );
        assert_eq!(
            CompletionPollPolicy::from_millis(0)?,
            CompletionPollPolicy::Blocking
        );
        assert_eq!(
            CompletionPollPolicy::from_millis(25)?,
            CompletionPollPolicy::HybridMs(25)
        );
        assert!(CompletionPollPolicy::from_millis(HTP_MAX_POLL_MS + 1).is_err());
        assert_eq!(MmapRetryPolicy::default().max_retries(), 0);
        assert_eq!(MmapRetryPolicy::new(2)?.max_retries(), 2);
        assert!(MmapRetryPolicy::new(3).is_err());
        let limits = NativeQ2ProjectionLimits::new(5120, 5120, 32, Duration::from_secs(10))?
            .with_completion_poll_policy(CompletionPollPolicy::FullSpin)
            .with_mmap_retry_policy(MmapRetryPolicy::new(2)?)
            .with_ddr_guard_page(true)
            .with_abi_version(crate::HtpAbiVersion::V2Hexagon20);
        assert_eq!(
            limits.completion_poll_policy(),
            CompletionPollPolicy::FullSpin
        );
        assert_eq!(limits.mmap_retry_policy().max_retries(), 2);
        assert!(limits.has_ddr_guard_page());
        assert_eq!(limits.abi_version(), crate::HtpAbiVersion::V2Hexagon20);
        Ok(())
    }

    #[test]
    fn ffn_chain_multi_lora_encodes_all_ranks_and_default_submitter_rejects() -> Result<(), Error> {
        struct DefaultSubmitter;
        impl NativeQ2Submitter for DefaultSubmitter {
            fn submit(
                &mut self,
                _columns: usize,
                _rows: usize,
                _weights: &[u8],
                _activation: &[f32],
                _output: &mut [f32],
            ) -> Result<(), Error> {
                Ok(())
            }
        }

        let mut registry = NativeQ2WeightRegistry::new(65_536)?;
        let h_gate = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let h_up = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let h_down = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;

        let mut default_sub = DefaultSubmitter;
        assert!(!default_sub.supports_ffn_chain_multi_lora(1));
        assert!(!default_sub.supports_ffn_chain_multi_lora(16));
        let mut dots = [0.0_f32; 4];
        let mut out = [0.0_f32; 128];
        let row = [0.25_f32; 128];
        assert!(
            default_sub
                .submit_resident_ffn_chain_multi_lora(
                    [&h_gate, &h_up, &h_down],
                    &[1.0_f32; 128],
                    None,
                    None,
                    &[row.as_slice(); 4],
                    &mut dots,
                    &mut out,
                )
                .is_err()
        );
        assert!(dots.iter().all(|v| v.is_nan()));
        assert!(out.iter().all(|v| v.is_nan()));

        let activation = [0.5_f32; 128];
        let rows: Vec<Vec<f32>> = (0..NATIVE_Q2_MAX_FFN_LORA_RANK)
            .map(|r| {
                let base = f32::from(u8::try_from(r + 1).unwrap_or(1));
                (0..128)
                    .map(|idx| base.mul_add(0.125, f32::from(u8::try_from(idx % 4).unwrap_or(0))))
                    .collect()
            })
            .collect();
        let row_refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let arena_start = working_allocation(128, 128);
        let mut arena = vec![0xff_u8; arena_start + 32_768];
        let layout = image_ffn_full_chain_resident_batch(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &[],
            [&h_gate, &h_up, &h_down],
            &FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &row_refs)?,
            Some(64),
        )?;
        assert_eq!((layout.n_ops, layout.n_tensors), (6, 17));
        let lora_w_desc = 24 + 9 * 56;
        let lora_a_buf = usize::try_from(u64::from_le_bytes(
            arena[lora_w_desc..lora_w_desc + 8]
                .try_into()
                .map_err(|_| Error::Contract)?,
        ))
        .map_err(|_| Error::Contract)?;
        for (r, expected_row) in rows.iter().enumerate() {
            let off = lora_a_buf + r * 512;
            for (idx, chunk) in arena[off..off + 512].as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(*chunk, expected_row[idx].to_le_bytes());
            }
        }
        assert!(
            arena[lora_a_buf + 16 * 512..lora_a_buf + 32 * 512]
                .iter()
                .all(|&b| b == 0)
        );

        // Reject rank 0, rank 17, mismatched length, and nonfinite element in any row.
        assert!(FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &[]).is_err());
        let seventeen = [&row[..]; 17];
        assert!(
            FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &seventeen).is_err()
        );
        assert!(
            FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &[&row[..127]]).is_err()
        );
        let mut bad_rows = rows.clone();
        bad_rows[15][7] = f32::INFINITY;
        let bad_refs: Vec<&[f32]> = bad_rows.iter().map(Vec::as_slice).collect();
        assert!(FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &bad_refs).is_err());
        Ok(())
    }

    #[test]
    fn ffn_full_chain_reorders_host_prefix_skips_vtcm_poison_and_caches_lora_a() -> Result<(), Error>
    {
        let mut registry = NativeQ2WeightRegistry::new(64 * 1024)?;
        let h_gate = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let h_up = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let h_down = registry
            .prepare_validated(128, 128, 4608)?
            .ok_or(Error::Contract)?;
        let activation = [0.5_f32; 128];
        let arena_start = working_allocation(128, 128);
        let mut arena = vec![0xaa_u8; arena_start + 32_768];
        // No-LoRA, no-residual VTCM chain: only cmd_pad(4096) + act(512) + final_out(512) = 5120.
        let layout_plain = image_ffn_full_chain_resident_batch(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &[],
            [&h_gate, &h_up, &h_down],
            &FfnChainInputs::new(&h_gate, [&activation], [None], None)?,
            Some(64),
        )?;
        assert_eq!(layout_plain.output_end, 4096 + 512 + 512);
        assert_eq!(layout_plain.lora_a_flush_end, None);
        // VTCM-only scratch after output_end must retain sentinel 0xaa (no NaN poisoning).
        assert!(
            arena[layout_plain.output_end..layout_plain.output_end + 512]
                .iter()
                .all(|&b| b == 0xaa)
        );

        // Staged LoRA A cache: miss writes & returns flush_end; hit skips write & flush.
        let mut stage = LoraAStageCache::empty();
        let mut row = [0.25_f32; 128];
        let row_ref = [row.as_slice()];
        let miss = image_ffn_full_chain_resident_batch_staged(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &[],
            [&h_gate, &h_up, &h_down],
            &FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &row_ref)?,
            Some(64),
            Some(&mut stage),
        )?;
        assert!(miss.lora_a_flush_end.is_some());
        assert!(miss.flush_end() > miss.output_end);

        let hit = image_ffn_full_chain_resident_batch_staged(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &[],
            [&h_gate, &h_up, &h_down],
            &FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &row_ref)?,
            Some(64),
            Some(&mut stage),
        )?;
        assert_eq!(hit.lora_a_flush_end, None);
        assert_eq!(hit.flush_end(), hit.output_end);

        // Mutating one float in place must miss and trigger a fresh flush.
        row[17] = -0.75;
        let row_ref2 = [row.as_slice()];
        let miss2 = image_ffn_full_chain_resident_batch_staged(
            crate::HtpArchProfile::v81(),
            crate::HtpAbiVersion::V1GenieX010,
            &mut arena,
            0x1000_0000,
            7,
            arena_start,
            &[],
            [&h_gate, &h_up, &h_down],
            &FfnChainInputs::new_multi_lora(&h_gate, [&activation], [None], &row_ref2)?,
            Some(64),
            Some(&mut stage),
        )?;
        assert!(miss2.lora_a_flush_end.is_some());
        Ok(())
    }
}
