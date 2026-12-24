//! One bounded reusable queue for fixed-K/N guarded-Q2 projection operations.

use super::{
    Driver, ExtraExtent, Map, QueueBuffer, QueueRead, RemoteBuffer, Unmap, WriteCall,
    cleanup_extents, compute,
    mapping::{MappedArenaExtent, MappedArenaStack},
    null_mut, open_module, open_module_with_discovery, write_packet,
};
use crate::{
    Error, GuardedQ2Submitter, HMX_Q2_BATCH_OPERATIONS, HMX_Q2_BATCH10_OPERATIONS,
    HmxQ2ProjectionLimits, HmxQ2Submitter, HmxQ2WeightHandle, HmxQ2WeightRegistry,
    NATIVE_Q2_MAX_WEIGHT_ARENAS, NativeQ2ProjectionLimits, NativeQ2Submitter,
    NativeQ2ValidatedOutputs, NativeQ2WeightHandle, NativeQ2WeightRegistry, Q2ProjectionLimits,
    Q2ProjectionReport, SessionPreparationReport, hmx_projection, native_q2, projection,
};
use std::ffi::c_void;
use std::path::Path;
use std::time::{Duration, Instant};

const MAX_EXTRA_WEIGHT_ARENAS: usize = NATIVE_Q2_MAX_WEIGHT_ARENAS - 1;

#[derive(Clone, Copy)]
struct ExtraWeightArena {
    memory: *mut c_void,
    fd: i32,
    fd_u32: u32,
    allocation_bytes: usize,
    dirty: bool,
    dsp_mapped: bool,
}

impl ExtraWeightArena {
    const fn empty() -> Self {
        Self {
            memory: null_mut(),
            fd: -1,
            fd_u32: u32::MAX,
            allocation_bytes: 0,
            dirty: false,
            dsp_mapped: false,
        }
    }

    const fn as_extent(self) -> ExtraExtent {
        ExtraExtent {
            fd: self.fd,
            memory: self.memory,
            allocation_bytes: self.allocation_bytes,
        }
    }
}

#[derive(Clone, Copy)]
struct DomainMapper {
    domain: i32,
    map: Map,
    unmap: Unmap,
}

trait ProgressSink {
    fn report(&mut self, report: &Q2ProjectionReport);
}

impl<F: FnMut(&Q2ProjectionReport)> ProgressSink for F {
    fn report(&mut self, report: &Q2ProjectionReport) {
        self(report);
    }
}

#[derive(Clone, Copy, Default)]
struct NoopProgress;

impl ProgressSink for NoopProgress {
    fn report(&mut self, _report: &Q2ProjectionReport) {}
}

fn entered(
    report: &mut Q2ProjectionReport,
    stage: &'static str,
    progress: &mut (impl ProgressSink + ?Sized),
) {
    report.queue.stage = stage;
    progress.report(report);
}

pub(super) fn run(
    driver: Driver,
    package: &Path,
    limits: Q2ProjectionLimits,
    progress: impl FnMut(&Q2ProjectionReport),
    work: impl FnOnce(&mut dyn GuardedQ2Submitter) -> Result<(), Error>,
) -> Result<Q2ProjectionReport, Error> {
    run_mode(
        driver,
        package,
        limits,
        Mode::Guarded,
        0,
        progress,
        |session| work(session),
    )
}

pub(super) fn run_hmx(
    driver: Driver,
    package: &Path,
    limits: HmxQ2ProjectionLimits,
    progress: impl FnMut(&Q2ProjectionReport),
    work: impl FnOnce(&mut dyn HmxQ2Submitter) -> Result<(), Error>,
) -> Result<Q2ProjectionReport, Error> {
    let mode = match limits.batch_operations {
        HMX_Q2_BATCH_OPERATIONS => Mode::HmxBatch4,
        HMX_Q2_BATCH10_OPERATIONS => Mode::HmxBatch10,
        _ => Mode::Hmx,
    };
    run_mode(
        driver,
        package,
        limits.common,
        mode,
        limits.resident_weight_bytes,
        progress,
        |session| work(session),
    )
}

pub(super) fn run_native_q2(
    driver: Driver,
    package: &Path,
    limits: NativeQ2ProjectionLimits,
    progress: impl FnMut(&Q2ProjectionReport),
    work: impl FnOnce(&mut dyn NativeQ2Submitter) -> Result<(), Error>,
) -> Result<Q2ProjectionReport, Error> {
    run_mode(
        driver,
        package,
        limits.common,
        Mode::NativeQ2 {
            columns: limits.columns,
        },
        limits.resident_weight_bytes,
        progress,
        |session| work(session),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Guarded,
    Hmx,
    HmxBatch4,
    HmxBatch10,
    NativeQ2 { columns: usize },
}

impl Mode {
    const fn is_hmx(self) -> bool {
        matches!(self, Self::Hmx | Self::HmxBatch4 | Self::HmxBatch10)
    }

    const fn is_native_q2(self) -> bool {
        matches!(self, Self::NativeQ2 { .. })
    }

    const fn batch_operations(self) -> u32 {
        match self {
            Self::Guarded | Self::Hmx | Self::NativeQ2 { .. } => 1,
            Self::HmxBatch4 => 4,
            Self::HmxBatch10 => 10,
        }
    }

    const fn allocation_bytes(self, rows: usize) -> usize {
        match self {
            Self::Guarded => projection::layout(rows).allocation,
            Self::Hmx => hmx_projection::layout(rows).allocation,
            Self::HmxBatch4 => hmx_projection::batch_layout(rows).allocation,
            Self::HmxBatch10 => hmx_projection::batch10_layout(rows).allocation,
            Self::NativeQ2 { columns } => native_q2::working_allocation(columns, rows),
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "One shared terminal ownership protocol covers both fixed signed-source arithmetic modes"
)]
fn run_mode<P: ProgressSink>(
    driver: Driver,
    package: &Path,
    limits: Q2ProjectionLimits,
    mode: Mode,
    resident_weight_bytes: usize,
    mut progress: P,
    work: impl FnOnce(&mut Session<'_, P>) -> Result<(), Error>,
) -> Result<Q2ProjectionReport, Error> {
    let started = Instant::now();
    let deadline = started + limits.duration;
    let work_deadline = started
        + limits
            .duration
            .checked_sub(Duration::from_secs(3))
            .ok_or(Error::Contract)?;
    let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0));
    report.batch_operations = mode.batch_operations();
    report.queue.hmx_bitplane = mode.is_hmx();
    let (queue_report, opened) = open_module(
        driver,
        package,
        &mut |queue| {
            report.queue = *queue;
            report.queue.hmx_bitplane = mode.is_hmx();
            progress.report(&report);
        },
        compute::ComputeFixture::GuardedQ2NoBlock,
    )?;
    report.queue = queue_report;
    report.queue.hmx_bitplane = mode.is_hmx();
    let Some((handle, domain, calls, arch_profile)) = opened else {
        return Ok(report);
    };
    if Instant::now() >= work_deadline {
        report.deadline_expired = true;
        report.queue.stage = "projection-initialization-expired-pinned";
        return Ok(report);
    }
    let (arena_allocations, arena_count) = if let Mode::NativeQ2 { columns } = mode {
        native_q2::arena_allocation_bytes(columns, limits.rows, resident_weight_bytes)?
    } else {
        let mut allocations = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
        allocations[0] =
            (mode.allocation_bytes(limits.rows) + resident_weight_bytes).next_multiple_of(4096);
        (allocations, 1)
    };
    let allocation_bytes = arena_allocations[0];
    let allocator_request = i32::try_from(allocation_bytes).map_err(|_| Error::Contract)?;
    let descriptor_size = u32::try_from(allocation_bytes).map_err(|_| Error::Contract)?;
    entered(&mut report, "projection-allocation-entered", &mut progress);
    // SAFETY: one explicitly bounded cached system-heap allocation, under i32 limits.
    let memory = unsafe { (calls.alloc)(25, 1, allocator_request) };
    if memory.is_null() || !memory.addr().is_multiple_of(4096) {
        report.queue.stage = "projection-allocation-refused-pinned";
        return Ok(report);
    }
    // Zero only the working/header prefix and any alignment/DDR-guard tail;
    // avoid zero-filling gigabytes of weight payload space that will be overwritten.
    let working_zero = allocation_bytes
        .min(native_q2::working_allocation(limits.columns, limits.common.rows));
    // SAFETY: fresh, exclusive, correctly aligned allocator-owned extent.
    unsafe {
        std::ptr::write_bytes(memory.cast::<u8>(), 0, working_zero);
        if allocation_bytes > arena_allocations[0] {
            std::ptr::write_bytes(
                memory.cast::<u8>().wrapping_add(arena_allocations[0]),
                0,
                allocation_bytes - arena_allocations[0],
            );
        }
    }
    // SAFETY: only this driver's fresh allocator-owned pointer is passed back.
    let fd = unsafe { (calls.to_fd)(memory) };
    let Ok(fd_u32) = u32::try_from(fd) else {
        report.queue.stage = "projection-fd-refused-pinned";
        return Ok(report);
    };
    let mut extra_arenas = [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS];
    let extra_arena_count = arena_count.saturating_sub(1);
    for (extra_idx, &extra_bytes) in arena_allocations[1..arena_count].iter().enumerate() {
        let extra_req = i32::try_from(extra_bytes).map_err(|_| Error::Contract)?;
        // SAFETY: each secondary weight arena is bounded by 480 MiB (< i32::MAX).
        let extra_mem = unsafe { (calls.alloc)(25, 1, extra_req) };
        if extra_mem.is_null() || !extra_mem.addr().is_multiple_of(4096) {
            report.queue.stage = "projection-allocation-refused-pinned";
            return Ok(report);
        }
        // Zero only alignment/DDR-guard padding tail; avoid zero-filling up to 480 MiB
        // per secondary arena before immediately writing packed weights.
        if extra_bytes > extra_base_bytes {
            // SAFETY: fresh, exclusive, page-aligned allocator-owned secondary arena tail.
            unsafe {
                std::ptr::write_bytes(
                    extra_mem.cast::<u8>().wrapping_add(extra_base_bytes),
                    0,
                    extra_bytes - extra_base_bytes,
                );
            }
        }
        // SAFETY: only this driver's fresh allocator-owned pointer is passed back.
        let extra_fd = unsafe { (calls.to_fd)(extra_mem) };
        let Ok(extra_fd_u32) = u32::try_from(extra_fd) else {
            report.queue.stage = "projection-fd-refused-pinned";
            return Ok(report);
        };
        extra_arenas[extra_idx] = ExtraWeightArena {
            memory: extra_mem,
            fd: extra_fd,
            fd_u32: extra_fd_u32,
            allocation_bytes: extra_bytes,
            dirty: false,
            dsp_mapped: false,
        };
    }
    report.queue.allocation_succeeded = true;
    entered(&mut report, "projection-fd-map-entered", &mut progress);
    // SAFETY: exact aligned pointer/FD/length and original validated effective domain.
    let result = unsafe { (calls.map)(domain, fd, memory, 0, allocation_bytes, 2) };
    report.queue.mapping_result = Some(result);
    if result != 0 {
        report.queue.stage = "projection-fd-map-refused-pinned";
        return Ok(report);
    }
    let mut total_mapped_bytes = allocation_bytes;
    for extra in &extra_arenas[..extra_arena_count] {
        // SAFETY: exact aligned pointer/FD/length for each secondary weight arena.
        let extra_res =
            unsafe { (calls.map)(domain, extra.fd, extra.memory, 0, extra.allocation_bytes, 2) };
        if extra_res != 0 {
            report.queue.mapping_result = Some(extra_res);
            report.queue.stage = "projection-fd-map-refused-pinned";
            return Ok(report);
        }
        total_mapped_bytes += extra.allocation_bytes;
    }
    report.mapped_allocation_bytes = total_mapped_bytes;
    let mut queue = null_mut();
    entered(
        &mut report,
        "projection-queue-create-entered",
        &mut progress,
    );
    // SAFETY: fixed bounded queues, no callbacks/context; exact checked public ABI.
    let result = unsafe {
        (calls.queue_create)(
            domain,
            0,
            4096,
            4096,
            None,
            None,
            null_mut(),
            &raw mut queue,
        )
    };
    report.queue.queue_create_result = Some(result);
    if result != 0 || queue.is_null() {
        report.queue.stage = "projection-queue-create-refused-pinned";
        return Ok(report);
    }
    let mut queue_id = u64::MAX;
    entered(
        &mut report,
        "projection-queue-export-entered",
        &mut progress,
    );
    // SAFETY: one live driver-owned queue and poisoned writable u64 export ID.
    let result = unsafe { (calls.queue_export)(queue, &raw mut queue_id) };
    report.queue.queue_export_result = Some(result);
    if result != 0 || queue_id == u64::MAX {
        report.queue.stage = "projection-queue-export-refused-pinned";
        return Ok(report);
    }
    let mut start = match mode {
        Mode::Guarded => {
            let mut start = compute::start_wire(queue_id);
            start[32..40].copy_from_slice(&u64::from(descriptor_size).to_le_bytes());
            start
        }
        Mode::Hmx | Mode::HmxBatch4 | Mode::HmxBatch10 => {
            hmx_projection::start_wire(queue_id, allocation_bytes)?
        }
        Mode::NativeQ2 { .. } => {
            native_q2::start_wire_for_profile(arch_profile, queue_id, total_mapped_bytes)?
        }
    };
    let mut argument = RemoteBuffer {
        pointer: start.as_mut_ptr().cast(),
        bytes: start.len(),
    };
    entered(&mut report, "projection-queue-start-entered", &mut progress);
    // SAFETY: same independently checked 48-byte seven-argument start frame;
    // only its bounded mapped-memory allowance follows this one allocation.
    let result = unsafe { (calls.invoke)(handle, compute::START_SCALARS, &raw mut argument) };
    report.queue.queue_start_result = Some(result);
    if result != 0 {
        report.queue.stage = "projection-queue-start-refused-pinned";
        return Ok(report);
    }
    let expected = QueueBuffer {
        fd: fd_u32,
        size: descriptor_size,
        offset: 0,
        flags: 0x90,
        pointer: memory,
    };
    let mapper = Some(DomainMapper {
        domain,
        map: calls.map,
        unmap: calls.unmap,
    });
    let native_weight_budget = if mode.is_native_q2() {
        resident_weight_bytes
    } else {
        0
    };
    let (native_caps, native_cap_count) =
        native_q2::arena_capacities(native_weight_budget).ok_or(Error::Contract)?;
    let (work_result, session_failed) = {
        let mut session = Session {
            report: &mut report,
            queue_write: &calls.queue_write,
            queue_read: calls.queue_read,
            queue,
            memory,
            expected,
            extra_arenas,
            extra_arena_count,
            mapper,
            limits,
            mode,
            arch_profile,
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            resident_weights: HmxQ2WeightRegistry::new(if mode.is_hmx() {
                resident_weight_bytes
            } else {
                0
            })?,
            native_resident_weights: NativeQ2WeightRegistry::from_arena_capacities_for_profile(
                native_caps,
                native_cap_count,
                arch_profile,
            )?,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            work_deadline,
            progress: &mut progress,
            failed: false,
        };
        let result = work(&mut session);
        extra_arenas = session.extra_arenas;
        (result.is_ok(), session.failed)
    };
    if !work_result
        || session_failed
        || (!limits.persistent
            && (report.operations_completed == 0 || report.queue_writes_completed == 0))
        || (report.operations_completed
            != report
                .queue_writes_completed
                .saturating_mul(report.batch_operations)
            && !(mode.is_native_q2()
                && report.operations_completed >= report.queue_writes_completed
                && report.operations_completed <= report.queue_writes_completed.saturating_mul(12)))
    {
        if !session_failed {
            report.queue.stage = "projection-caller-rejected-pinned";
        }
        return Ok(report);
    }
    if !limits.persistent && Instant::now() >= work_deadline {
        report.deadline_expired = true;
        report.queue.stage = "projection-work-expired-pinned";
        return Ok(report);
    }
    let extra_extents: [ExtraExtent; MAX_EXTRA_WEIGHT_ARENAS] =
        std::array::from_fn(|idx| extra_arenas[idx].as_extent());
    report.work_completed = true;
    report.queue = cleanup_extents(
        report.queue,
        &calls.cleanup_calls(),
        handle,
        queue,
        domain,
        fd,
        memory,
        allocation_bytes,
        &extra_extents[..extra_arena_count],
        &mut |queue| {
            let mut snapshot = report;
            snapshot.queue = *queue;
            progress.report(&snapshot);
        },
    );
    if Instant::now() >= deadline {
        report.deadline_expired = true;
    }
    progress.report(&report);
    Ok(report)
}

struct Session<'a, P> {
    report: &'a mut Q2ProjectionReport,
    queue_write: &'a WriteCall,
    queue_read: QueueRead,
    queue: *mut c_void,
    memory: *mut c_void,
    expected: QueueBuffer,
    extra_arenas: [ExtraWeightArena; MAX_EXTRA_WEIGHT_ARENAS],
    extra_arena_count: usize,
    mapper: Option<DomainMapper>,
    limits: Q2ProjectionLimits,
    mode: Mode,
    arch_profile: crate::HtpArchProfile,
    abi_version: crate::HtpAbiVersion,
    resident_weights: HmxQ2WeightRegistry,
    native_resident_weights: NativeQ2WeightRegistry,
    dirty_resident_weights: bool,
    lora_a_stage: native_q2::LoraAStageCache,
    work_deadline: Instant,
    progress: &'a mut P,
    failed: bool,
}

impl<P: ProgressSink> Session<'_, P> {
    fn fail(&mut self, stage: &'static str) -> Error {
        self.failed = true;
        self.report.queue.poisoned = true;
        self.report.queue.stage = stage;
        self.progress.report(self.report);
        Error::Contract
    }

    fn within_deadline(&mut self) -> bool {
        if self.limits.persistent || Instant::now() < self.work_deadline {
            return true;
        }
        self.report.deadline_expired = true;
        let _ = self.fail("projection-work-expired-pinned");
        false
    }

    fn extra_buffer_descs(
        &mut self,
    ) -> Result<[native_q2::HtpBufferDesc; MAX_EXTRA_WEIGHT_ARENAS], Error> {
        let mut descs = [native_q2::HtpBufferDesc {
            base: 0,
            size: 0,
            fd: 0,
        }; MAX_EXTRA_WEIGHT_ARENAS];
        for idx in 0..self.extra_arena_count {
            let arena = self.extra_arenas[idx];
            let Ok(base) = u64::try_from(arena.memory.addr()) else {
                return Err(self.fail("projection-address-refused-pinned"));
            };
            descs[idx] = native_q2::HtpBufferDesc {
                base,
                size: arena.allocation_bytes,
                fd: arena.fd_u32,
            };
        }
        Ok(descs)
    }

    fn flush_extra_arena(&mut self, arena_index: u16) -> Result<(), Error> {
        if arena_index == 0 {
            return Ok(());
        }
        let extra_idx = usize::from(arena_index - 1);
        if extra_idx >= self.extra_arena_count {
            return Err(self.fail("projection-input-refused-pinned"));
        }
        if !self.extra_arenas[extra_idx].dirty {
            return Ok(());
        }
        let arena = self.extra_arenas[extra_idx];
        if arena.dsp_mapped {
            // The supported clean-to-PoC operation below is valid only before
            // DSP import. Never turn later host writes into a falsely clean
            // cache entry or remap storage still imported by the DSP.
            return Err(self.fail("projection-resident-imported-arena-dirty-pinned"));
        }
        if let Some(mapper) = self.mapper {
            // SAFETY: this secondary weight arena has not yet been imported by the
            // DSP (`!arena.dsp_mapped`). Re-mapping its exact aligned FD/pointer/extent
            // after host `memcpy` cleans the CPU data cache to PoC before the first
            // `HAP_mmap2` on the CDSP, matching `ggml-hexagon` `mmap_tensor`.
            let unmap_res = unsafe {
                (mapper.unmap)(
                    mapper.domain,
                    arena.fd,
                    arena.memory,
                    arena.allocation_bytes,
                )
            };
            if unmap_res != 0 {
                return Err(self.fail("projection-fd-unmap-refused-pinned"));
            }
            // SAFETY: re-mapping the same `rpcmem` allocation and FD on the open
            // CDSP domain restores the domain mapping with a clean CPU cache view.
            let map_res = unsafe {
                (mapper.map)(
                    mapper.domain,
                    arena.fd,
                    arena.memory,
                    0,
                    arena.allocation_bytes,
                    2,
                )
            };
            if map_res != 0 {
                return Err(self.fail("projection-fd-map-refused-pinned"));
            }
        }
        self.extra_arenas[extra_idx].dirty = false;
        self.extra_arenas[extra_idx].dsp_mapped = true;
        Ok(())
    }

    fn seal_and_flush_resident_arenas(&mut self) -> Result<(), Error> {
        if self.failed {
            return Err(Error::Contract);
        }
        for extra_idx in 0..self.extra_arena_count {
            let arena_index = u16::try_from(extra_idx + 1).map_err(|_| Error::Contract)?;
            self.flush_extra_arena(arena_index)?;
        }
        if self.dirty_resident_weights
            && self.report.operations_submitted == 0
            && let Some(mapper) = self.mapper
        {
            let size = usize::try_from(self.expected.size).map_err(|_| Error::Contract)?;
            let fd_i32 = i32::try_from(self.expected.fd).map_err(|_| Error::Contract)?;
            // SAFETY: no queue packet has referenced arena 0 yet (`operations_submitted == 0`);
            // unmap/remap cleans its CPU data cache to PoC before Token 0 submission.
            let unmap_res = unsafe { (mapper.unmap)(mapper.domain, fd_i32, self.memory, size) };
            if unmap_res != 0 {
                return Err(self.fail("projection-fd-unmap-refused-pinned"));
            }
            // SAFETY: re-mapping the same `rpcmem` primary allocation restores the domain mapping.
            let map_res = unsafe { (mapper.map)(mapper.domain, fd_i32, self.memory, 0, size, 2) };
            if map_res != 0 {
                return Err(self.fail("projection-fd-map-refused-pinned"));
            }
            self.dirty_resident_weights = false;
        }
        Ok(())
    }

    fn read_resident_weight_bytes(
        &self,
        handle: &NativeQ2WeightHandle,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        if self.failed || !self.mode.is_native_q2() || dst.len() != handle.packed_bytes() {
            return Err(Error::Contract);
        }
        let range = self.native_resident_weights.range(handle)?;
        if handle.arena_index() == 0 {
            let working = self.mode.allocation_bytes(self.limits.rows);
            let start = working.checked_add(range.start).ok_or(Error::Contract)?;
            let end = working.checked_add(range.end).ok_or(Error::Contract)?;
            if u64::try_from(end).map_or(true, |end| end > u64::from(self.expected.size)) {
                return Err(Error::Contract);
            }
            // SAFETY: read-only slice over a validated, published resident extent in primary arena.
            let src = unsafe {
                std::slice::from_raw_parts(self.memory.cast::<u8>().wrapping_add(start), dst.len())
            };
            dst.copy_from_slice(src);
            Ok(())
        } else {
            let extra_idx = usize::from(handle.arena_index() - 1);
            if extra_idx >= self.extra_arena_count
                || range.end > self.extra_arenas[extra_idx].allocation_bytes
            {
                return Err(Error::Contract);
            }
            // SAFETY: read-only slice over a validated, published resident extent in secondary arena.
            let src = unsafe {
                std::slice::from_raw_parts(
                    self.extra_arenas[extra_idx]
                        .memory
                        .cast::<u8>()
                        .wrapping_add(range.start),
                    dst.len(),
                )
            };
            dst.copy_from_slice(src);
            Ok(())
        }
    }

    fn read(
        &mut self,
        sequence: u64,
        batch_operations: u32,
        n_bufs: u32,
        expected_size: u32,
    ) -> bool {
        self.read_counts(
            sequence,
            batch_operations,
            batch_operations * 3,
            n_bufs,
            expected_size,
        )
    }

    fn read_counts(
        &mut self,
        sequence: u64,
        operations: u32,
        tensors: u32,
        buffers: u32,
        expected_size: u32,
    ) -> bool {
        self.read_counts_with_chain_lora(
            sequence,
            operations,
            tensors,
            buffers,
            expected_size,
            false,
        )
    }

    fn read_counts_with_chain_lora(
        &mut self,
        sequence: u64,
        operations: u32,
        tensors: u32,
        buffers: u32,
        expected_size: u32,
        allow_chain_lora7: bool,
    ) -> bool {
        let started = Instant::now();
        let op_deadline = started + Duration::from_secs(3);
        let deadline = if self.limits.persistent {
            op_deadline
        } else {
            op_deadline.min(self.work_deadline)
        };
        let spin_deadline = match self.limits.poll_policy {
            crate::CompletionPollPolicy::Blocking => started,
            crate::CompletionPollPolicy::HybridMs(ms) => {
                (started + Duration::from_millis(u64::from(ms))).min(deadline)
            }
            crate::CompletionPollPolicy::FullSpin => deadline,
        };
        let mut spin_count = 0_u32;
        let mut spinning = true;
        loop {
            if !spinning || (spin_count & 63) == 0 {
                let now = Instant::now();
                if now >= deadline {
                    if !self.limits.persistent && now >= self.work_deadline {
                        self.report.deadline_expired = true;
                    }
                    let _ = self.fail("projection-read-expired-pinned");
                    return false;
                }
                spinning = now < spin_deadline;
            }
            let mut flags = u32::MAX;
            let mut count = u32::MAX;
            let mut bytes = u32::MAX;
            let mut descriptor = QueueBuffer {
                fd: u32::MAX,
                size: u32::MAX,
                offset: u32::MAX,
                flags: u32::MAX,
                pointer: null_mut(),
            };
            let mut reply = [0xa5; compute::COMPUTE_RESPONSE_BYTES];
            // SAFETY: exact checked no-block queue ABI; all writable outputs
            // have their full declared capacity and no callback accesses them.
            let result = unsafe {
                (self.queue_read)(
                    self.queue,
                    &raw mut flags,
                    1,
                    &raw mut count,
                    &raw mut descriptor,
                    88,
                    &raw mut bytes,
                    reply.as_mut_ptr(),
                )
            };
            self.report.queue.queue_read_result = Some(result);
            if result == 516 {
                if spinning {
                    spin_count = spin_count.wrapping_add(1);
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(Duration::from_millis(1));
                }
                continue;
            }
            self.report.queue.response_validated = result == 0
                && count == 1
                && bytes == 88
                && flags & 3 == 3
                && flags & !0x1f == 0
                && descriptor.fd == self.expected.fd
                && descriptor.size == expected_size
                && descriptor.offset == self.expected.offset
                && descriptor.flags == self.expected.flags
                && descriptor.pointer == self.expected.pointer
                && response_counts_valid_with_chain_lora(
                    &reply,
                    sequence,
                    operations,
                    tensors,
                    buffers,
                    allow_chain_lora7,
                );
            if !self.report.queue.response_validated {
                let _ = self.fail("projection-response-refused-pinned");
            }
            return self.report.queue.response_validated;
        }
    }
}

fn request_counts_with_chain_lora(
    sequence: u64,
    operations: u32,
    tensors: u32,
    buffers: u32,
    allow_chain_lora7: bool,
) -> Result<[u8; compute::COMPUTE_REQUEST_BYTES], Error> {
    if allow_chain_lora7 && (operations, tensors) == (7, 20) && (1..=4).contains(&buffers) {
        let mut result = projection::request(sequence);
        result[8..12].copy_from_slice(&buffers.to_le_bytes());
        result[12..16].copy_from_slice(&tensors.to_le_bytes());
        result[16..20].copy_from_slice(&operations.to_le_bytes());
        return Ok(result);
    }
    projection::request_counts(sequence, operations, tensors, buffers)
}

fn response_counts_valid_with_chain_lora(
    bytes: &[u8],
    sequence: u64,
    operations: u32,
    tensors: u32,
    buffers: u32,
    allow_chain_lora7: bool,
) -> bool {
    if allow_chain_lora7
        && (operations, tensors) == (7, 20)
        && (1..=4).contains(&buffers)
        && sequence != 0
        && bytes.len() == compute::COMPUTE_RESPONSE_BYTES
    {
        let mut fixed = [0; compute::COMPUTE_RESPONSE_BYTES];
        fixed.copy_from_slice(bytes);
        let correlated = fixed[..8] == sequence.to_le_bytes()
            && fixed[28..32] == buffers.to_le_bytes()
            && fixed[32..36] == tensors.to_le_bytes()
            && fixed[36..40] == operations.to_le_bytes();
        fixed[..8].copy_from_slice(&1_u64.to_le_bytes());
        fixed[28..32].copy_from_slice(&1_u32.to_le_bytes());
        fixed[32..36].copy_from_slice(&3_u32.to_le_bytes());
        fixed[36..40].copy_from_slice(&1_u32.to_le_bytes());
        return correlated && compute::response_valid(&fixed);
    }
    projection::response_counts_valid(bytes, sequence, operations, tensors, buffers)
}

#[derive(Clone, Copy)]
enum Activation<'a> {
    Guarded(&'a [[f32; 256]; 2]),
    Hmx(&'a [[f32; 128]; 8]),
    NativeQ2(&'a [f32]),
}

#[derive(Clone, Copy)]
enum Weights<'a> {
    Transient(&'a [u8]),
    Resident(&'a HmxQ2WeightHandle),
    NativeTransient {
        columns: usize,
        rows: usize,
        bytes: &'a [u8],
    },
    NativeResident(&'a NativeQ2WeightHandle),
}

#[derive(Clone, Copy)]
enum BatchWeights<'a, const B: usize> {
    Transient([&'a [u8]; B]),
    Resident([&'a HmxQ2WeightHandle; B]),
}

impl<P: ProgressSink> Session<'_, P> {
    #[expect(
        clippy::too_many_lines,
        reason = "Keep both transient and immutable arena validation beside the shared correlated native submission"
    )]
    fn submit_inner(
        &mut self,
        weights: Weights<'_>,
        activation: Activation<'_>,
        output: &mut [f32],
    ) -> Result<(), Error> {
        let result = (|| {
            if self.failed
                || self.report.operations_submitted >= self.limits.operations
                || self.report.queue_writes_submitted >= self.limits.operations
            {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            }
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let rows = match (weights, &activation, self.mode) {
                (Weights::Transient(weights), Activation::Guarded(values), Mode::Guarded) => {
                    projection::validate_inputs(self.limits.rows, weights, values, output.len())
                }
                (Weights::Transient(weights), Activation::Hmx(values), Mode::Hmx) => {
                    hmx_projection::validate_inputs(self.limits.rows, weights, values, output.len())
                }
                (Weights::Resident(handle), Activation::Hmx(values), Mode::Hmx) => self
                    .resident_weights
                    .range(handle)
                    .and_then(|_| {
                        hmx_projection::validate_activation(
                            self.limits.rows,
                            handle.rows(),
                            values,
                            output.len(),
                        )
                    })
                    .map(|()| handle.rows()),
                (
                    Weights::NativeTransient {
                        columns,
                        rows,
                        bytes,
                    },
                    Activation::NativeQ2(values),
                    Mode::NativeQ2 {
                        columns: max_columns,
                    },
                ) => native_q2::validate_inputs(
                    max_columns,
                    self.limits.rows,
                    columns,
                    rows,
                    bytes,
                    values,
                    output.len(),
                )
                .map(|()| rows),
                (
                    Weights::NativeResident(handle),
                    Activation::NativeQ2(values),
                    Mode::NativeQ2 {
                        columns: max_columns,
                    },
                ) => self
                    .native_resident_weights
                    .range(handle)
                    .and_then(|_| {
                        native_q2::validate_activation(
                            max_columns,
                            self.limits.rows,
                            handle.columns(),
                            handle.rows(),
                            values,
                            output.len(),
                        )
                    })
                    .map(|()| handle.rows()),
                _ => Err(Error::Contract),
            };
            let Ok(rows) = rows else {
                return Err(self.fail("projection-input-refused-pinned"));
            };
            if let Weights::NativeResident(handle) = weights {
                self.flush_extra_arena(handle.arena_index())?;
            }
            let extra_descs = self.extra_buffer_descs()?;
            let Ok(base) = u64::try_from(self.memory.addr()) else {
                return Err(self.fail("projection-address-refused-pinned"));
            };
            let Ok(allocation_bytes) = usize::try_from(self.expected.size) else {
                return Err(self.fail("projection-allocation-size-refused-pinned"));
            };
            let working_bytes = self.mode.allocation_bytes(self.limits.rows);
            // SAFETY: the single previous operation completed and cache invalidation
            // was validated before any allocation reuse. There is no DSP consumer
            // before the first write and no mutable view survives this preparation.
            let image = unsafe {
                std::slice::from_raw_parts_mut(self.memory.cast::<u8>(), allocation_bytes)
            };
            let active = match (weights, activation) {
                (Weights::Transient(weights), Activation::Guarded(values)) => projection::image(
                    &mut image[..working_bytes],
                    base,
                    self.expected.fd,
                    rows,
                    weights,
                    values,
                )
                .map(|layout| (layout.output, 1_u32)),
                (Weights::Transient(weights), Activation::Hmx(values)) => hmx_projection::image(
                    &mut image[..working_bytes],
                    base,
                    self.expected.fd,
                    rows,
                    weights,
                    values,
                )
                .map(|layout| (layout.output, 1_u32)),
                (Weights::Resident(handle), Activation::Hmx(values)) => {
                    hmx_projection::image_resident(
                        image,
                        base,
                        self.expected.fd,
                        working_bytes,
                        handle,
                        values,
                    )
                    .map(|layout| (layout.output, 1_u32))
                }
                (
                    Weights::NativeTransient {
                        columns,
                        rows: active_rows,
                        bytes,
                    },
                    Activation::NativeQ2(values),
                ) => native_q2::image_for_profile(
                    self.arch_profile,
                    self.abi_version,
                    &mut image[..working_bytes],
                    base,
                    self.expected.fd,
                    columns,
                    active_rows,
                    bytes,
                    values,
                )
                .map(|layout| (layout.output, 1_u32)),
                (Weights::NativeResident(handle), Activation::NativeQ2(values)) => {
                    native_q2::image_resident(
                        self.abi_version,
                        image,
                        base,
                        self.expected.fd,
                        working_bytes,
                        &extra_descs[..self.extra_arena_count],
                        handle,
                        values,
                    )
                    .map(|layout| (layout.output, layout.n_bufs))
                }
                _ => Err(Error::Contract),
            };
            let Ok((active_output, n_bufs)) = active else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            image[8..16].copy_from_slice(&u64::from(self.expected.size).to_le_bytes());
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            self.report.queue.response_validated = false;
            self.report.queue.numeric_validated = false;
            self.report.operations_submitted += 1;
            self.report.queue_writes_submitted += 1;
            if matches!(weights, Weights::Resident(_) | Weights::NativeResident(_)) {
                self.report.resident_submissions += 1;
            }
            self.report.queue.compute_submitted = true;
            let sequence = u64::from(self.report.queue_writes_submitted);
            let Ok(request) = projection::request_batch_buffers(sequence, 1, n_bufs) else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            let active_descriptor_size = match (&weights, self.dirty_resident_weights) {
                (Weights::NativeResident(_), false) => {
                    let Ok(prefix) =
                        u32::try_from((active_output + rows * 4).next_multiple_of(4096))
                    else {
                        return Err(self.fail("projection-allocation-size-refused-pinned"));
                    };
                    prefix.min(self.expected.size)
                }
                (Weights::NativeResident(_), true) => {
                    let dirty_end = working_bytes
                        .saturating_add(self.native_resident_weights.arena_used_bytes(0));
                    let Ok(prefix) = u32::try_from(dirty_end.next_multiple_of(4096)) else {
                        return Err(self.fail("projection-allocation-size-refused-pinned"));
                    };
                    prefix.min(self.expected.size)
                }
                _ => self.expected.size,
            };
            let mut descriptor = self.expected;
            descriptor.size = active_descriptor_size;
            entered(self.report, "projection-queue-write-entered", self.progress);
            let result = write_packet(self.queue_write, self.queue, &mut descriptor, &request);
            self.report.queue.queue_write_result = Some(result);
            if result != 0 {
                return Err(self.fail("projection-write-refused-pinned"));
            }
            entered(self.report, "projection-queue-read-entered", self.progress);
            if !self.read(sequence, 1, n_bufs, active_descriptor_size) {
                return Err(Error::Contract);
            }
            self.dirty_resident_weights = false;
            // SAFETY: exact correlated response validated same FD, full allocation,
            // pointer and cache flags. No asynchronous consumer remains, and only
            // the checked active output subsection is borrowed until copying ends.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    self.memory.cast::<u8>().wrapping_add(active_output),
                    size_of_val(output),
                )
            };
            if matches!(self.mode, Mode::NativeQ2 { .. }) {
                if !native_q2::copy_and_validate_output(bytes, output) {
                    return Err(self.fail("projection-numeric-refused-pinned"));
                }
                if !self.within_deadline() {
                    return Err(Error::Contract);
                }
            } else {
                let output_valid = match self.mode {
                    Mode::Guarded => projection::output_valid(bytes),
                    Mode::Hmx | Mode::HmxBatch4 | Mode::HmxBatch10 => {
                        hmx_projection::output_valid(bytes)
                    }
                    Mode::NativeQ2 { .. } => unreachable!(),
                };
                if !output_valid {
                    return Err(self.fail("projection-numeric-refused-pinned"));
                }
                if !self.within_deadline() {
                    return Err(Error::Contract);
                }
                let words = &bytes.as_chunks::<4>().0[..output.len()];
                for (destination, value) in output.iter_mut().zip(words) {
                    *destination = f32::from_le_bytes(*value);
                }
            }
            self.report.queue.numeric_validated = true;
            self.report.operations_completed += 1;
            self.report.queue_writes_completed += 1;
            entered(self.report, "projection-operation-complete", self.progress);
            Ok(())
        })();
        if result.is_err() {
            output.fill(f32::NAN);
        }
        result
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep batch capacity reservation, descriptor regeneration and full-batch output checks together"
    )]
    fn submit_batch_inner<const B: usize, const CMD_PAD: usize>(
        &mut self,
        expected_mode: Mode,
        weights: BatchWeights<'_, B>,
        activations: [&[[f32; 128]; 8]; B],
        mut outputs: [&mut [f32]; B],
    ) -> Result<(), Error> {
        for output in &mut outputs {
            output.fill(f32::NAN);
        }
        let Ok(batch_u32) = u32::try_from(B) else {
            return Err(self.fail("projection-session-bound-refused-pinned"));
        };
        let Some(next_operations) = self
            .report
            .operations_submitted
            .checked_add(batch_u32)
            .filter(|&next| !self.failed && next <= self.limits.operations)
        else {
            return Err(self.fail("projection-session-bound-refused-pinned"));
        };
        let Some(next_writes) = self
            .report
            .queue_writes_submitted
            .checked_add(1)
            .filter(|&next| next <= self.limits.operations)
        else {
            return Err(self.fail("projection-session-bound-refused-pinned"));
        };
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        if self.mode != expected_mode {
            return Err(self.fail("projection-input-refused-pinned"));
        }
        let output_lens = std::array::from_fn(|member| outputs[member].len());
        let rows = match weights {
            BatchWeights::Transient(weights) => hmx_projection::validate_batch_inputs::<B>(
                self.limits.rows,
                weights,
                activations,
                output_lens,
            ),
            BatchWeights::Resident(handles) => (|| {
                for handle in handles {
                    self.resident_weights.range(handle)?;
                }
                hmx_projection::validate_batch_resident::<B>(
                    self.limits.rows,
                    handles,
                    activations,
                    output_lens,
                )
            })(),
        };
        let Ok(rows) = rows else {
            return Err(self.fail("projection-input-refused-pinned"));
        };
        let Ok(base) = u64::try_from(self.memory.addr()) else {
            return Err(self.fail("projection-address-refused-pinned"));
        };
        let Ok(allocation_bytes) = usize::try_from(self.expected.size) else {
            return Err(self.fail("projection-allocation-size-refused-pinned"));
        };
        let working_bytes = self.mode.allocation_bytes(self.limits.rows);
        // SAFETY: the single previous batch completed and cache invalidation
        // was validated before any allocation reuse. There is no DSP consumer
        // before the write and no mutable view survives this preparation.
        let image =
            unsafe { std::slice::from_raw_parts_mut(self.memory.cast::<u8>(), allocation_bytes) };
        let active = match weights {
            BatchWeights::Transient(weights) => hmx_projection::image_batch::<B, CMD_PAD>(
                &mut image[..working_bytes],
                base,
                self.expected.fd,
                rows,
                weights,
                activations,
            ),
            BatchWeights::Resident(handles) => hmx_projection::image_batch_resident::<B, CMD_PAD>(
                image,
                base,
                self.expected.fd,
                working_bytes,
                handles,
                activations,
            ),
        };
        let Ok(active) = active else {
            return Err(self.fail("projection-frame-refused-pinned"));
        };
        image[8..16].copy_from_slice(&u64::from(self.expected.size).to_le_bytes());
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        let sequence = u64::from(next_writes);
        let Ok(request) = projection::request_batch(sequence, batch_u32) else {
            return Err(self.fail("projection-frame-refused-pinned"));
        };
        self.report.queue.response_validated = false;
        self.report.queue.numeric_validated = false;
        self.report.operations_submitted = next_operations;
        self.report.queue_writes_submitted = next_writes;
        if matches!(weights, BatchWeights::Resident(_)) {
            self.report.resident_submissions += batch_u32;
        }
        self.report.queue.compute_submitted = true;
        let mut descriptor = self.expected;
        entered(self.report, "projection-queue-write-entered", self.progress);
        let result = write_packet(self.queue_write, self.queue, &mut descriptor, &request);
        self.report.queue.queue_write_result = Some(result);
        if result != 0 {
            return Err(self.fail("projection-write-refused-pinned"));
        }
        entered(self.report, "projection-queue-read-entered", self.progress);
        if !self.read(sequence, batch_u32, 1, self.expected.size) {
            return Err(Error::Contract);
        }
        self.dirty_resident_weights = false;
        let member_bytes = rows * 32;
        let total_output_bytes = B * member_bytes;
        // SAFETY: exact correlated response validated same FD, full allocation,
        // pointer, n_tensors=3*B and n_ops=B. All B output regions are checked
        // before any member is copied to the caller.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.memory.cast::<u8>().wrapping_add(active.output),
                total_output_bytes,
            )
        };
        if !hmx_projection::output_valid(bytes) {
            return Err(self.fail("projection-numeric-refused-pinned"));
        }
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        for (member, output) in outputs.iter_mut().enumerate() {
            let slice = &bytes[member * member_bytes..(member + 1) * member_bytes];
            for (destination, value) in output.iter_mut().zip(slice.as_chunks::<4>().0) {
                *destination = f32::from_le_bytes(*value);
            }
        }
        self.report.queue.numeric_validated = true;
        self.report.operations_completed = next_operations;
        self.report.queue_writes_completed = next_writes;
        entered(self.report, "projection-operation-complete", self.progress);
        Ok(())
    }

    fn submit_native_resident_batch<const B: usize>(
        &mut self,
        handles: [&NativeQ2WeightHandle; B],
        activation: &[f32],
        outputs: [&mut [f32]; B],
    ) -> Result<(), Error> {
        self.submit_native_resident_multi::<B>(handles, [activation; B], outputs)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep resident native-Q2 multi-op validation, scoped flush size and output publication together"
    )]
    fn submit_native_resident_multi<const B: usize>(
        &mut self,
        handles: [&NativeQ2WeightHandle; B],
        activations: [&[f32]; B],
        mut outputs: [&mut [f32]; B],
    ) -> Result<(), Error> {
        let result = (|| {
            let Ok(batch_u32) = u32::try_from(B) else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            let Some(next_operations) = self
                .report
                .operations_submitted
                .checked_add(batch_u32)
                .filter(|&next| !self.failed && next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            let Some(next_writes) = self
                .report
                .queue_writes_submitted
                .checked_add(1)
                .filter(|&next| next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let Mode::NativeQ2 {
                columns: max_columns,
            } = self.mode
            else {
                return Err(self.fail("projection-input-refused-pinned"));
            };
            let columns = handles[0].columns();
            for (member, handle) in handles.into_iter().enumerate() {
                let activation = activations[member];
                if handle.columns() != columns
                    || self.native_resident_weights.range(handle).is_err()
                    || native_q2::validate_activation_dimensions(
                        max_columns,
                        self.limits.rows,
                        columns,
                        handle.rows(),
                        activation.len(),
                        outputs[member].len(),
                    )
                    .is_err()
                {
                    return Err(self.fail("projection-input-refused-pinned"));
                }
                let shared_prev = (0..member)
                    .any(|idx| std::ptr::eq(activations[idx].as_ptr(), activation.as_ptr()));
                if !shared_prev && !native_q2::is_finite_f32_slice(activation) {
                    return Err(self.fail("projection-input-refused-pinned"));
                }
            }
            // Import seals an arena. Validate the entire packet before any
            // earlier sibling can import its arena on a rejected request.
            for handle in handles {
                self.flush_extra_arena(handle.arena_index())?;
            }
            let extra_descs = self.extra_buffer_descs()?;
            let Ok(base) = u64::try_from(self.memory.addr()) else {
                return Err(self.fail("projection-address-refused-pinned"));
            };
            let Ok(allocation_bytes) = usize::try_from(self.expected.size) else {
                return Err(self.fail("projection-allocation-size-refused-pinned"));
            };
            let working_bytes = self.mode.allocation_bytes(self.limits.rows);
            // SAFETY: the single previous operation completed and cache invalidation
            // was validated before any allocation reuse.
            let image = unsafe {
                std::slice::from_raw_parts_mut(self.memory.cast::<u8>(), allocation_bytes)
            };
            let Ok(active) = native_q2::image_multi_resident::<B>(
                self.abi_version,
                image,
                base,
                self.expected.fd,
                working_bytes,
                &extra_descs[..self.extra_arena_count],
                handles,
                activations,
            ) else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            image[8..16].copy_from_slice(&u64::from(self.expected.size).to_le_bytes());
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let sequence = u64::from(next_writes);
            let Ok(request) = projection::request_batch_buffers(sequence, batch_u32, active.n_bufs)
            else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            let active_descriptor_size = if self.dirty_resident_weights {
                let dirty_end =
                    working_bytes.saturating_add(self.native_resident_weights.arena_used_bytes(0));
                let Ok(prefix) = u32::try_from(dirty_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            } else {
                let Ok(prefix) = u32::try_from(active.output_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            };
            self.report.queue.response_validated = false;
            self.report.queue.numeric_validated = false;
            self.report.operations_submitted = next_operations;
            self.report.queue_writes_submitted = next_writes;
            self.report.resident_submissions += batch_u32;
            self.report.queue.compute_submitted = true;
            let mut descriptor = self.expected;
            descriptor.size = active_descriptor_size;
            entered(self.report, "projection-queue-write-entered", self.progress);
            let result = write_packet(self.queue_write, self.queue, &mut descriptor, &request);
            self.report.queue.queue_write_result = Some(result);
            if result != 0 {
                return Err(self.fail("projection-write-refused-pinned"));
            }
            entered(self.report, "projection-queue-read-entered", self.progress);
            if !self.read(sequence, batch_u32, active.n_bufs, active_descriptor_size) {
                return Err(Error::Contract);
            }
            self.dirty_resident_weights = false;
            for (member, output) in outputs.iter_mut().enumerate() {
                let offset = active.output_offsets[member];
                let member_bytes = size_of_val(*output);
                // SAFETY: exact correlated response validated same FD, active prefix,
                // pointer, n_tensors=3*B and n_ops=B.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.memory.cast::<u8>().wrapping_add(offset),
                        member_bytes,
                    )
                };
                if !native_q2::copy_and_validate_output(bytes, output) {
                    return Err(self.fail("projection-numeric-refused-pinned"));
                }
            }
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            self.report.queue.numeric_validated = true;
            self.report.operations_completed = next_operations;
            self.report.queue_writes_completed = next_writes;
            entered(self.report, "projection-operation-complete", self.progress);
            Ok(())
        })();
        if result.is_err() {
            for output in &mut outputs {
                output.fill(f32::NAN);
            }
        }
        result
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep resident fused 3-op FFN SwiGLU validation, scoped flush size and output publication together"
    )]
    fn submit_native_resident_ffn_swiglu(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        let result = (|| {
            let batch_u32 = 3_u32;
            let Some(next_operations) = self
                .report
                .operations_submitted
                .checked_add(batch_u32)
                .filter(|&next| !self.failed && next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            let Some(next_writes) = self
                .report
                .queue_writes_submitted
                .checked_add(1)
                .filter(|&next| next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let Mode::NativeQ2 {
                columns: max_columns,
            } = self.mode
            else {
                return Err(self.fail("projection-input-refused-pinned"));
            };
            let columns = gate_handle.columns();
            let rows = gate_handle.rows();
            if up_handle.columns() != columns
                || up_handle.rows() != rows
                || self.native_resident_weights.range(gate_handle).is_err()
                || self.native_resident_weights.range(up_handle).is_err()
                || native_q2::validate_activation(
                    max_columns,
                    self.limits.rows,
                    columns,
                    rows,
                    activation,
                    output.len(),
                )
                .is_err()
            {
                return Err(self.fail("projection-input-refused-pinned"));
            }
            self.flush_extra_arena(gate_handle.arena_index())?;
            self.flush_extra_arena(up_handle.arena_index())?;
            let extra_descs = self.extra_buffer_descs()?;
            let Ok(base) = u64::try_from(self.memory.addr()) else {
                return Err(self.fail("projection-address-refused-pinned"));
            };
            let Ok(allocation_bytes) = usize::try_from(self.expected.size) else {
                return Err(self.fail("projection-allocation-size-refused-pinned"));
            };
            let working_bytes = self.mode.allocation_bytes(self.limits.rows);
            // SAFETY: the single previous operation completed and cache invalidation
            // was validated before any allocation reuse.
            let image = unsafe {
                std::slice::from_raw_parts_mut(self.memory.cast::<u8>(), allocation_bytes)
            };
            let Ok(active) = native_q2::image_ffn_swiglu_resident_for_profile(
                self.arch_profile,
                self.abi_version,
                image,
                base,
                self.expected.fd,
                working_bytes,
                &extra_descs[..self.extra_arena_count],
                gate_handle,
                up_handle,
                activation,
            ) else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            image[8..16].copy_from_slice(&u64::from(self.expected.size).to_le_bytes());
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let sequence = u64::from(next_writes);
            let Ok(request) = projection::request_batch_buffers(sequence, batch_u32, active.n_bufs)
            else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            let active_descriptor_size = if self.dirty_resident_weights {
                let dirty_end =
                    working_bytes.saturating_add(self.native_resident_weights.arena_used_bytes(0));
                let Ok(prefix) = u32::try_from(dirty_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            } else {
                let Ok(prefix) = u32::try_from(active.output_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            };
            self.report.queue.response_validated = false;
            self.report.queue.numeric_validated = false;
            self.report.operations_submitted = next_operations;
            self.report.queue_writes_submitted = next_writes;
            self.report.resident_submissions += 2;
            self.report.queue.compute_submitted = true;
            let mut descriptor = self.expected;
            descriptor.size = active_descriptor_size;
            entered(self.report, "projection-queue-write-entered", self.progress);
            let result = write_packet(self.queue_write, self.queue, &mut descriptor, &request);
            self.report.queue.queue_write_result = Some(result);
            if result != 0 {
                return Err(self.fail("projection-write-refused-pinned"));
            }
            entered(self.report, "projection-queue-read-entered", self.progress);
            if !self.read(sequence, batch_u32, active.n_bufs, active_descriptor_size) {
                return Err(Error::Contract);
            }
            self.dirty_resident_weights = false;
            let member_bytes = size_of_val(output);
            // SAFETY: exact correlated response validated same FD, active prefix,
            // pointer, n_tensors=9 and n_ops=3.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    self.memory.cast::<u8>().wrapping_add(active.output_offset),
                    member_bytes,
                )
            };
            if !native_q2::copy_and_validate_output(bytes, output) {
                return Err(self.fail("projection-numeric-refused-pinned"));
            }
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            self.report.queue.numeric_validated = true;
            self.report.operations_completed = next_operations;
            self.report.queue_writes_completed = next_writes;
            entered(self.report, "projection-operation-complete", self.progress);
            Ok(())
        })();
        if result.is_err() {
            output.fill(f32::NAN);
        }
        result
    }

    fn submit_native_resident_ffn_chain(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_native_resident_ffn_chain_inner(
            handles,
            activation,
            residual,
            hadamard_block_size,
            None,
            &mut [],
            output,
        )?;
        Ok(())
    }

    fn submit_native_resident_ffn_chain_lora(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a: &[f32],
        output: &mut [f32],
    ) -> Result<f32, Error> {
        let mut dot = [f32::NAN; 1];
        self.submit_native_resident_ffn_chain_inner(
            handles,
            activation,
            residual,
            hadamard_block_size,
            Some(&[lora_a]),
            &mut dot,
            output,
        )?;
        Ok(dot[0])
    }

    fn submit_native_resident_ffn_chain_multi_lora(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a_rows: &[&[f32]],
        lora_dots: &mut [f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        if lora_a_rows.is_empty()
            || lora_a_rows.len() > native_q2::NATIVE_Q2_MAX_FFN_LORA_RANK
            || lora_dots.len() != lora_a_rows.len()
        {
            lora_dots.fill(f32::NAN);
            output.fill(f32::NAN);
            return Err(self.fail("projection-input-refused-pinned"));
        }
        self.submit_native_resident_ffn_chain_inner(
            handles,
            activation,
            residual,
            hadamard_block_size,
            Some(lora_a_rows),
            lora_dots,
            output,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Keep resident full FFN chain validation, optional multi-rank LoRA side-branch, scoped flush size and output publication together"
    )]
    fn submit_native_resident_ffn_chain_inner(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a_rows: Option<&[&[f32]]>,
        lora_dots: &mut [f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        let result = (|| {
            let has_lora = lora_a_rows.is_some();
            let batch_u32 = 4_u32
                + u32::from(has_lora)
                + u32::from(hadamard_block_size.is_some())
                + u32::from(residual.is_some());
            let [gate_handle, up_handle, down_handle] = handles;
            let Some(next_operations) = self
                .report
                .operations_submitted
                .checked_add(batch_u32)
                .filter(|&next| !self.failed && next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            let Some(next_writes) = self
                .report
                .queue_writes_submitted
                .checked_add(1)
                .filter(|&next| next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let Mode::NativeQ2 {
                columns: max_columns,
            } = self.mode
            else {
                return Err(self.fail("projection-input-refused-pinned"));
            };
            let columns = gate_handle.columns();
            let rows = gate_handle.rows();
            if up_handle.columns() != columns
                || up_handle.rows() != rows
                || down_handle.columns() != rows
                || down_handle.rows() != columns
                || columns > max_columns
                || rows > max_columns
                || columns > self.limits.rows
                || rows > self.limits.rows
                || output.len() != columns
            {
                return Err(self.fail("projection-input-refused-pinned"));
            }
            let inputs = match lora_a_rows {
                None => native_q2::FfnChainInputs::new(gate_handle, [activation], [residual], None),
                Some(rows_slice) if rows_slice.len() == 1 => {
                    native_q2::FfnChainInputs::new(
                        gate_handle,
                        [activation],
                        [residual],
                        Some(rows_slice[0]),
                    )
                }
                Some(rows_slice) => native_q2::FfnChainInputs::new_multi_lora(
                    gate_handle,
                    [activation],
                    [residual],
                    rows_slice,
                ),
            }
            .map_err(|_| self.fail("projection-input-refused-pinned"))?;
            if let Some(rows_slice) = lora_a_rows
                && lora_dots.len() != rows_slice.len()
            {
                return Err(self.fail("projection-input-refused-pinned"));
            }
            for handle in handles {
                if self.native_resident_weights.range(handle).is_err() {
                    return Err(self.fail("projection-input-refused-pinned"));
                }
            }
            for handle in handles {
                self.flush_extra_arena(handle.arena_index())?;
            }
            let extra_descs = self.extra_buffer_descs()?;
            let Ok(base) = u64::try_from(self.memory.addr()) else {
                return Err(self.fail("projection-address-refused-pinned"));
            };
            let Ok(allocation_bytes) = usize::try_from(self.expected.size) else {
                return Err(self.fail("projection-allocation-size-refused-pinned"));
            };
            let working_bytes = self.mode.allocation_bytes(self.limits.rows);
            // SAFETY: the single previous operation completed and cache invalidation
            // was validated before any allocation reuse.
            let image = unsafe {
                std::slice::from_raw_parts_mut(self.memory.cast::<u8>(), allocation_bytes)
            };
            let Ok(active) = native_q2::image_ffn_full_chain_resident_batch_staged(
                self.arch_profile,
                self.abi_version,
                image,
                base,
                self.expected.fd,
                working_bytes,
                &extra_descs[..self.extra_arena_count],
                handles,
                &inputs,
                hadamard_block_size,
                has_lora.then_some(&mut self.lora_a_stage),
            ) else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            if active.n_ops != batch_u32 {
                return Err(self.fail("projection-frame-refused-pinned"));
            }
            image[8..16].copy_from_slice(&u64::from(self.expected.size).to_le_bytes());
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let sequence = u64::from(next_writes);
            let allow_chain_lora7 = has_lora;
            let Ok(request) = request_counts_with_chain_lora(
                sequence,
                active.n_ops,
                active.n_tensors,
                active.n_bufs,
                allow_chain_lora7,
            ) else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            let active_descriptor_size = if self.dirty_resident_weights {
                let dirty_end =
                    working_bytes.saturating_add(self.native_resident_weights.arena_used_bytes(0));
                let Ok(prefix) = u32::try_from(dirty_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            } else {
                let Ok(prefix) = u32::try_from(active.flush_end().next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            };
            self.report.queue.response_validated = false;
            self.report.queue.numeric_validated = false;
            self.report.operations_submitted = next_operations;
            self.report.queue_writes_submitted = next_writes;
            self.report.resident_submissions += 3;
            self.report.queue.compute_submitted = true;
            let mut descriptor = self.expected;
            descriptor.size = active_descriptor_size;
            entered(self.report, "projection-queue-write-entered", self.progress);
            let result = write_packet(self.queue_write, self.queue, &mut descriptor, &request);
            self.report.queue.queue_write_result = Some(result);
            if result != 0 {
                return Err(self.fail("projection-write-refused-pinned"));
            }
            entered(self.report, "projection-queue-read-entered", self.progress);
            if !self.read_counts_with_chain_lora(
                sequence,
                active.n_ops,
                active.n_tensors,
                active.n_bufs,
                active_descriptor_size,
                allow_chain_lora7,
            ) {
                return Err(Error::Contract);
            }
            self.dirty_resident_weights = false;
            let member_bytes = size_of_val(output);
            // SAFETY: exact correlated response validated same FD, active prefix,
            // pointer and the exact 12..=20-tensor, 4..=7-op chain geometry.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    self.memory
                        .cast::<u8>()
                        .wrapping_add(active.output_offsets[0]),
                    member_bytes,
                )
            };
            if !native_q2::copy_and_validate_output(bytes, output) {
                return Err(self.fail("projection-numeric-refused-pinned"));
            }
            if let Some(lora_off) = active.lora_out_offsets[0]
                && !lora_dots.is_empty()
            {
                let lora_bytes_len = size_of_val(lora_dots);
                // SAFETY: exact correlated response validated same FD, active prefix,
                // pointer and the LoRA side-branch `lora_out[0]` offset inside `output_end`.
                let lora_bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.memory.cast::<u8>().wrapping_add(lora_off),
                        lora_bytes_len,
                    )
                };
                if !native_q2::copy_and_validate_output(lora_bytes, lora_dots) {
                    return Err(self.fail("projection-numeric-refused-pinned"));
                }
            }
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            self.report.queue.numeric_validated = true;
            self.report.operations_completed = next_operations;
            self.report.queue_writes_completed = next_writes;
            entered(self.report, "projection-operation-complete", self.progress);
            Ok(())
        })();
        if result.is_err() {
            lora_dots.fill(f32::NAN);
            output.fill(f32::NAN);
        }
        result
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep two-token full-chain admission, transport, correlation and atomic output validation together"
    )]
    fn submit_native_resident_ffn_chain_multi2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activations: [&[f32]; 2],
        residuals: [Option<&[f32]>; 2],
        hadamard_block_size: Option<u32>,
        mut outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        let result = (|| {
            let batch_u32 = 2
                * (4_u32
                    + u32::from(hadamard_block_size.is_some())
                    + u32::from(residuals[0].is_some()));
            let [gate_handle, up_handle, down_handle] = handles;
            let Some(next_operations) = self
                .report
                .operations_submitted
                .checked_add(batch_u32)
                .filter(|&next| !self.failed && next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            let Some(next_writes) = self
                .report
                .queue_writes_submitted
                .checked_add(1)
                .filter(|&next| next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let Mode::NativeQ2 {
                columns: max_columns,
            } = self.mode
            else {
                return Err(self.fail("projection-input-refused-pinned"));
            };
            let columns = gate_handle.columns();
            let rows = gate_handle.rows();
            if up_handle.columns() != columns
                || up_handle.rows() != rows
                || down_handle.columns() != rows
                || down_handle.rows() != columns
                || columns > max_columns
                || rows > max_columns
                || columns > self.limits.rows
                || rows > self.limits.rows
                || outputs.iter().any(|values| values.len() != columns)
            {
                return Err(self.fail("projection-input-refused-pinned"));
            }
            let Ok(inputs) =
                native_q2::FfnChainInputs::new(gate_handle, activations, residuals, None)
            else {
                return Err(self.fail("projection-input-refused-pinned"));
            };
            for handle in handles {
                if self.native_resident_weights.range(handle).is_err() {
                    return Err(self.fail("projection-input-refused-pinned"));
                }
            }
            for handle in handles {
                self.flush_extra_arena(handle.arena_index())?;
            }
            let extra_descs = self.extra_buffer_descs()?;
            let Ok(base) = u64::try_from(self.memory.addr()) else {
                return Err(self.fail("projection-address-refused-pinned"));
            };
            let Ok(allocation_bytes) = usize::try_from(self.expected.size) else {
                return Err(self.fail("projection-allocation-size-refused-pinned"));
            };
            let working_bytes = self.mode.allocation_bytes(self.limits.rows);
            // SAFETY: the single previous operation completed and cache invalidation
            // was validated before any allocation reuse.
            let image = unsafe {
                std::slice::from_raw_parts_mut(self.memory.cast::<u8>(), allocation_bytes)
            };
            let Ok(active) = native_q2::image_ffn_full_chain_resident_batch_staged(
                self.arch_profile,
                self.abi_version,
                image,
                base,
                self.expected.fd,
                working_bytes,
                &extra_descs[..self.extra_arena_count],
                handles,
                &inputs,
                hadamard_block_size,
                has_lora.then_some(&mut self.lora_a_stage),
            ) else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            if active.n_ops != batch_u32 {
                return Err(self.fail("projection-frame-refused-pinned"));
            }
            image[8..16].copy_from_slice(&u64::from(self.expected.size).to_le_bytes());
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let sequence = u64::from(next_writes);
            let Ok(request) =
                projection::request_counts(sequence, active.n_ops, active.n_tensors, active.n_bufs)
            else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            let active_descriptor_size = if self.dirty_resident_weights {
                let dirty_end =
                    working_bytes.saturating_add(self.native_resident_weights.arena_used_bytes(0));
                let Ok(prefix) = u32::try_from(dirty_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            } else {
                let Ok(prefix) = u32::try_from(active.output_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            };
            self.report.queue.response_validated = false;
            self.report.queue.numeric_validated = false;
            self.report.operations_submitted = next_operations;
            self.report.queue_writes_submitted = next_writes;
            self.report.resident_submissions += 6;
            self.report.queue.compute_submitted = true;
            let mut descriptor = self.expected;
            descriptor.size = active_descriptor_size;
            entered(self.report, "projection-queue-write-entered", self.progress);
            let result = write_packet(self.queue_write, self.queue, &mut descriptor, &request);
            self.report.queue.queue_write_result = Some(result);
            if result != 0 {
                return Err(self.fail("projection-write-refused-pinned"));
            }
            entered(self.report, "projection-queue-read-entered", self.progress);
            if !self.read_counts(
                sequence,
                active.n_ops,
                active.n_tensors,
                active.n_bufs,
                active_descriptor_size,
            ) {
                return Err(Error::Contract);
            }
            self.dirty_resident_weights = false;
            // Both destinations stay exclusively borrowed until this packet
            // completes. A failure below poisons both before returning.
            for (member, output) in outputs.iter_mut().enumerate() {
                let member_bytes = size_of_val(*output);
                // SAFETY: the correlated response validated this exact complete
                // two-chain packet and its active mapped prefix before reading.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.memory
                            .cast::<u8>()
                            .wrapping_add(active.output_offsets[member]),
                        member_bytes,
                    )
                };
                if !native_q2::copy_and_validate_output(bytes, output) {
                    return Err(self.fail("projection-numeric-refused-pinned"));
                }
            }
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            self.report.queue.numeric_validated = true;
            self.report.operations_completed = next_operations;
            self.report.queue_writes_completed = next_writes;
            entered(self.report, "projection-operation-complete", self.progress);
            Ok(())
        })();
        if result.is_err() {
            for output in outputs {
                output.fill(f32::NAN);
            }
        }
        result
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep resident fused 2-token 6-op FFN SwiGLU validation, scoped flush size and output publication together"
    )]
    fn submit_native_resident_ffn_swiglu_multi2(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activations: [&[f32]; 2],
        mut outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        let result = (|| {
            let batch_u32 = 6_u32;
            let Some(next_operations) = self
                .report
                .operations_submitted
                .checked_add(batch_u32)
                .filter(|&next| !self.failed && next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            let Some(next_writes) = self
                .report
                .queue_writes_submitted
                .checked_add(1)
                .filter(|&next| next <= self.limits.operations)
            else {
                return Err(self.fail("projection-session-bound-refused-pinned"));
            };
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let Mode::NativeQ2 {
                columns: max_columns,
            } = self.mode
            else {
                return Err(self.fail("projection-input-refused-pinned"));
            };
            let columns = gate_handle.columns();
            let rows = gate_handle.rows();
            if up_handle.columns() != columns
                || up_handle.rows() != rows
                || self.native_resident_weights.range(gate_handle).is_err()
                || self.native_resident_weights.range(up_handle).is_err()
            {
                return Err(self.fail("projection-input-refused-pinned"));
            }
            for token in 0..2 {
                if native_q2::validate_activation(
                    max_columns,
                    self.limits.rows,
                    columns,
                    rows,
                    activations[token],
                    outputs[token].len(),
                )
                .is_err()
                {
                    return Err(self.fail("projection-input-refused-pinned"));
                }
            }
            self.flush_extra_arena(gate_handle.arena_index())?;
            self.flush_extra_arena(up_handle.arena_index())?;
            let extra_descs = self.extra_buffer_descs()?;
            let Ok(base) = u64::try_from(self.memory.addr()) else {
                return Err(self.fail("projection-address-refused-pinned"));
            };
            let Ok(allocation_bytes) = usize::try_from(self.expected.size) else {
                return Err(self.fail("projection-allocation-size-refused-pinned"));
            };
            let working_bytes = self.mode.allocation_bytes(self.limits.rows);
            // SAFETY: the single previous operation completed and cache invalidation
            // was validated before any allocation reuse.
            let image = unsafe {
                std::slice::from_raw_parts_mut(self.memory.cast::<u8>(), allocation_bytes)
            };
            let Ok(active) = native_q2::image_ffn_swiglu_multi2_resident_for_profile(
                self.arch_profile,
                self.abi_version,
                image,
                base,
                self.expected.fd,
                working_bytes,
                &extra_descs[..self.extra_arena_count],
                gate_handle,
                up_handle,
                activations,
            ) else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            image[8..16].copy_from_slice(&u64::from(self.expected.size).to_le_bytes());
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            let sequence = u64::from(next_writes);
            let Ok(request) = projection::request_batch_buffers(sequence, batch_u32, active.n_bufs)
            else {
                return Err(self.fail("projection-frame-refused-pinned"));
            };
            let active_descriptor_size = if self.dirty_resident_weights {
                let dirty_end =
                    working_bytes.saturating_add(self.native_resident_weights.arena_used_bytes(0));
                let Ok(prefix) = u32::try_from(dirty_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            } else {
                let Ok(prefix) = u32::try_from(active.output_end.next_multiple_of(4096)) else {
                    return Err(self.fail("projection-allocation-size-refused-pinned"));
                };
                prefix.min(self.expected.size)
            };
            self.report.queue.response_validated = false;
            self.report.queue.numeric_validated = false;
            self.report.operations_submitted = next_operations;
            self.report.queue_writes_submitted = next_writes;
            self.report.resident_submissions += 4;
            self.report.queue.compute_submitted = true;
            let mut descriptor = self.expected;
            descriptor.size = active_descriptor_size;
            entered(self.report, "projection-queue-write-entered", self.progress);
            let result = write_packet(self.queue_write, self.queue, &mut descriptor, &request);
            self.report.queue.queue_write_result = Some(result);
            if result != 0 {
                return Err(self.fail("projection-write-refused-pinned"));
            }
            entered(self.report, "projection-queue-read-entered", self.progress);
            if !self.read(sequence, batch_u32, active.n_bufs, active_descriptor_size) {
                return Err(Error::Contract);
            }
            self.dirty_resident_weights = false;
            for (token, output) in outputs.iter_mut().enumerate() {
                let member_bytes = size_of_val(*output);
                // SAFETY: exact correlated response validated same FD, active prefix,
                // pointer, n_tensors=18 and n_ops=6.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.memory
                            .cast::<u8>()
                            .wrapping_add(active.output_offsets[token]),
                        member_bytes,
                    )
                };
                if !native_q2::copy_and_validate_output(bytes, output) {
                    return Err(self.fail("projection-numeric-refused-pinned"));
                }
            }
            if !self.within_deadline() {
                return Err(Error::Contract);
            }
            self.report.queue.numeric_validated = true;
            self.report.operations_completed = next_operations;
            self.report.queue_writes_completed = next_writes;
            entered(self.report, "projection-operation-complete", self.progress);
            Ok(())
        })();
        if result.is_err() {
            for output in &mut outputs {
                output.fill(f32::NAN);
            }
        }
        result
    }
}

impl<P: ProgressSink> GuardedQ2Submitter for Session<'_, P> {
    fn remaining_operations(&self) -> Option<u64> {
        Some(if self.failed {
            0
        } else {
            u64::from(
                self.limits
                    .operations
                    .saturating_sub(self.report.operations_submitted),
            )
        })
    }

    fn submit(
        &mut self,
        weights: &[u8],
        activation: &[[f32; 256]; 2],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_inner(
            Weights::Transient(weights),
            Activation::Guarded(activation),
            output,
        )
    }
}

impl<P: ProgressSink> HmxQ2Submitter for Session<'_, P> {
    fn remaining_operations(&self) -> Option<u64> {
        Some(if self.failed {
            0
        } else {
            u64::from(
                self.limits
                    .operations
                    .saturating_sub(self.report.operations_submitted),
            )
        })
    }

    fn submit(
        &mut self,
        weights: &[u8],
        activation: &[[f32; 128]; 8],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_inner(
            Weights::Transient(weights),
            Activation::Hmx(activation),
            output,
        )
    }

    fn residency_capacity_bytes(&self) -> usize {
        if self.failed || !self.mode.is_hmx() {
            0
        } else {
            self.resident_weights.remaining_bytes()
        }
    }

    fn prepare_weights(&mut self, weights: &[u8]) -> Result<Option<HmxQ2WeightHandle>, Error> {
        if self.failed || !self.mode.is_hmx() {
            return Err(self.fail("projection-resident-owner-refused-pinned"));
        }
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        let rows = weights.len() / 36;
        if hmx_projection::validate_inputs(self.limits.rows, weights, &[[0.0; 128]; 8], rows * 8)
            .is_err()
        {
            return Err(self.fail("projection-resident-input-refused-pinned"));
        }
        let handle = match self.resident_weights.prepare(weights) {
            Ok(Some(handle)) => handle,
            Ok(None) => return Ok(None),
            Err(_) => return Err(self.fail("projection-resident-reservation-refused-pinned")),
        };
        let range = self.resident_weights.range(&handle)?;
        let offset = self.mode.allocation_bytes(self.limits.rows) + range.start;
        // SAFETY: this fresh append-only reservation is inside the explicitly
        // admitted allocation. No queued consumer remains after a validated
        // previous operation. No existing immutable reservation is overwritten,
        // and the temporary exclusive slice ends before exposing its handle.
        let destination = unsafe {
            std::slice::from_raw_parts_mut(
                self.memory.cast::<u8>().wrapping_add(offset),
                weights.len(),
            )
        };
        destination.copy_from_slice(weights);
        self.dirty_resident_weights = true;
        self.report.resident_weight_bytes_prepared += weights.len();
        self.report.resident_weight_preparations += 1;
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        Ok(Some(handle))
    }

    fn submit_resident(
        &mut self,
        handle: &HmxQ2WeightHandle,
        activation: &[[f32; 128]; 8],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_inner(
            Weights::Resident(handle),
            Activation::Hmx(activation),
            output,
        )
    }

    fn submit_batch4(
        &mut self,
        weights: [&[u8]; HMX_Q2_BATCH_OPERATIONS],
        activations: [&[[f32; 128]; 8]; HMX_Q2_BATCH_OPERATIONS],
        outputs: [&mut [f32]; HMX_Q2_BATCH_OPERATIONS],
    ) -> Result<(), Error> {
        self.submit_batch_inner::<HMX_Q2_BATCH_OPERATIONS, 2048>(
            Mode::HmxBatch4,
            BatchWeights::Transient(weights),
            activations,
            outputs,
        )
    }

    fn submit_resident_batch4(
        &mut self,
        handles: [&HmxQ2WeightHandle; HMX_Q2_BATCH_OPERATIONS],
        activations: [&[[f32; 128]; 8]; HMX_Q2_BATCH_OPERATIONS],
        outputs: [&mut [f32]; HMX_Q2_BATCH_OPERATIONS],
    ) -> Result<(), Error> {
        self.submit_batch_inner::<HMX_Q2_BATCH_OPERATIONS, 2048>(
            Mode::HmxBatch4,
            BatchWeights::Resident(handles),
            activations,
            outputs,
        )
    }

    fn submit_batch10(
        &mut self,
        weights: [&[u8]; HMX_Q2_BATCH10_OPERATIONS],
        activations: [&[[f32; 128]; 8]; HMX_Q2_BATCH10_OPERATIONS],
        outputs: [&mut [f32]; HMX_Q2_BATCH10_OPERATIONS],
    ) -> Result<(), Error> {
        self.submit_batch_inner::<HMX_Q2_BATCH10_OPERATIONS, 8192>(
            Mode::HmxBatch10,
            BatchWeights::Transient(weights),
            activations,
            outputs,
        )
    }

    fn submit_resident_batch10(
        &mut self,
        handles: [&HmxQ2WeightHandle; HMX_Q2_BATCH10_OPERATIONS],
        activations: [&[[f32; 128]; 8]; HMX_Q2_BATCH10_OPERATIONS],
        outputs: [&mut [f32]; HMX_Q2_BATCH10_OPERATIONS],
    ) -> Result<(), Error> {
        self.submit_batch_inner::<HMX_Q2_BATCH10_OPERATIONS, 8192>(
            Mode::HmxBatch10,
            BatchWeights::Resident(handles),
            activations,
            outputs,
        )
    }
}

impl<P: ProgressSink> Session<'_, P> {
    fn initialize_native_weights(
        &mut self,
        columns: usize,
        rows: usize,
        initialize: &mut (impl FnMut(&mut [u8]) -> Result<(), Error> + ?Sized),
        validate_initialized: bool,
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        let Mode::NativeQ2 {
            columns: max_columns,
        } = self.mode
        else {
            return Err(self.fail("projection-resident-owner-refused-pinned"));
        };
        if self.failed {
            return Err(self.fail("projection-resident-owner-refused-pinned"));
        }
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        let Ok(weight_bytes) =
            native_q2::packed_weight_bytes(max_columns, self.limits.rows, columns, rows)
        else {
            return Err(self.fail("projection-resident-input-refused-pinned"));
        };
        // Keep the prospective registry private until the complete extent is valid.
        // A callback error or unwind publishes neither a handle nor a reservation.
        let mut pending_registry = self.native_resident_weights;
        let handle = match pending_registry.prepare_validated(columns, rows, weight_bytes) {
            Ok(Some(handle)) => handle,
            Ok(None) => return Ok(None),
            Err(_) => return Err(self.fail("projection-resident-reservation-refused-pinned")),
        };
        let range = pending_registry.range(&handle)?;
        let destination = if handle.arena_index() == 0 {
            let working = self.mode.allocation_bytes(self.limits.rows);
            let Some(offset) = working.checked_add(range.start) else {
                return Err(self.fail("projection-resident-reservation-refused-pinned"));
            };
            let Some(end) = working.checked_add(range.end) else {
                return Err(self.fail("projection-resident-reservation-refused-pinned"));
            };
            if u64::try_from(end).map_or(true, |end| end > u64::from(self.expected.size)) {
                return Err(self.fail("projection-resident-reservation-refused-pinned"));
            }
            // SAFETY: this fresh append-only reservation is inside the explicitly
            // admitted initialized primary allocation; no handle or DSP consumer
            // can refer to it before validation and publication below.
            unsafe {
                std::slice::from_raw_parts_mut(
                    self.memory.cast::<u8>().wrapping_add(offset),
                    weight_bytes,
                )
            }
        } else {
            let extra_idx = usize::from(handle.arena_index() - 1);
            if extra_idx >= self.extra_arena_count
                || range.end > self.extra_arenas[extra_idx].allocation_bytes
            {
                return Err(self.fail("projection-resident-reservation-refused-pinned"));
            }
            if self.extra_arenas[extra_idx].dsp_mapped {
                // Secondary arenas must be completely prepared before their
                // first DSP import. There is no supported later cache-clean
                // fence for these persistent imported mappings. Refuse before
                // invoking the writer or publishing the pending reservation.
                return Err(self.fail("projection-resident-imported-arena-sealed-pinned"));
            }
            let arena_ptr = self.extra_arenas[extra_idx].memory;
            // SAFETY: this fresh append-only reservation is inside the explicitly
            // admitted initialized secondary arena, disjoint from every published
            // handle. The callback borrow ends before any handle publication.
            unsafe {
                std::slice::from_raw_parts_mut(
                    arena_ptr.cast::<u8>().wrapping_add(range.start),
                    weight_bytes,
                )
            }
        };
        if initialize(destination).is_err()
            || (validate_initialized
                && native_q2::validate_weights(
                    max_columns,
                    self.limits.rows,
                    columns,
                    rows,
                    destination,
                )
                .is_err())
        {
            return Err(self.fail("projection-resident-input-refused-pinned"));
        }
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        self.native_resident_weights = pending_registry;
        if handle.arena_index() == 0 {
            self.dirty_resident_weights = true;
        } else {
            let extra_idx = usize::from(handle.arena_index() - 1);
            self.extra_arenas[extra_idx].dirty = true;
        }
        self.report.resident_weight_bytes_prepared += weight_bytes;
        self.report.resident_weight_preparations += 1;
        Ok(Some(handle))
    }
}

impl<P: ProgressSink> NativeQ2Submitter for Session<'_, P> {
    fn htp_architecture(&self) -> u32 {
        self.arch_profile.architecture
    }

    fn set_abi_version(&mut self, abi_version: crate::HtpAbiVersion) -> Result<(), Error> {
        if self.report.operations_submitted != 0 || self.failed {
            return Err(Error::Contract);
        }
        abi_version.require_signed_native_q2()
    }

    fn remaining_operations(&self) -> Option<u64> {
        if self.failed {
            Some(0)
        } else if self.limits.persistent {
            None
        } else {
            Some(u64::from(
                self.limits
                    .operations
                    .saturating_sub(self.report.operations_submitted),
            ))
        }
    }

    fn residency_capacity_bytes(&self) -> usize {
        if self.failed || !self.mode.is_native_q2() {
            0
        } else {
            self.native_resident_weights.remaining_bytes()
        }
    }

    fn can_reserve_chunks(&self, chunk_byte_sizes: &[usize]) -> bool {
        if self.failed || !self.mode.is_native_q2() {
            false
        } else {
            self.native_resident_weights
                .can_reserve_chunks(chunk_byte_sizes)
        }
    }

    fn prepare_weights(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        let Mode::NativeQ2 {
            columns: max_columns,
        } = self.mode
        else {
            return Err(self.fail("projection-resident-owner-refused-pinned"));
        };
        if self.failed {
            return Err(self.fail("projection-resident-owner-refused-pinned"));
        }
        if !self.within_deadline() {
            return Err(Error::Contract);
        }
        if native_q2::validate_weights(max_columns, self.limits.rows, columns, rows, weights)
            .is_err()
        {
            return Err(self.fail("projection-resident-input-refused-pinned"));
        }
        self.initialize_native_weights(
            columns,
            rows,
            &mut |destination| {
                destination.copy_from_slice(weights);
                Ok(())
            },
            false,
        )
    }

    fn supports_in_place_weight_preparation(&self) -> bool {
        !self.failed && self.mode.is_native_q2()
    }

    fn prepare_weights_in_place(
        &mut self,
        columns: usize,
        rows: usize,
        initialize: &mut dyn FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        self.initialize_native_weights(columns, rows, initialize, true)
    }
    fn submit_resident(
        &mut self,
        handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_inner(
            Weights::NativeResident(handle),
            Activation::NativeQ2(activation),
            output,
        )
    }

    fn submit_resident_validated<'a>(
        &mut self,
        handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &'a mut [f32],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 1>, Error> {
        NativeQ2Submitter::submit_resident(self, handle, activation, output)?;
        Ok(NativeQ2ValidatedOutputs::from_validated([output]))
    }

    fn submit_resident_batch2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activation: &[f32],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        self.submit_native_resident_batch::<2>(handles, activation, outputs)
    }

    fn submit_resident_batch2_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activation: &[f32],
        outputs: [&'a mut [f32]; 2],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 2>, Error> {
        let [out0, out1] = outputs;
        self.submit_resident_batch2(handles, activation, [&mut *out0, &mut *out1])?;
        Ok(NativeQ2ValidatedOutputs::from_validated([out0, out1]))
    }

    fn submit_resident_batch3(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        self.submit_native_resident_batch::<3>(handles, activation, outputs)
    }

    fn submit_resident_batch3_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        outputs: [&'a mut [f32]; 3],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 3>, Error> {
        let [out0, out1, out2] = outputs;
        self.submit_resident_batch3(handles, activation, [&mut *out0, &mut *out1, &mut *out2])?;
        Ok(NativeQ2ValidatedOutputs::from_validated([out0, out1, out2]))
    }

    fn maximum_resident_token_batch(&self) -> usize {
        if !self.failed
            && let Mode::NativeQ2 { columns } = self.mode
        {
            native_q2::resident_packet_limit(columns, self.limits.rows)
        } else {
            1
        }
    }

    fn submit_resident_multi2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activations: [&[f32]; 2],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        self.submit_native_resident_multi::<2>(handles, activations, outputs)
    }

    fn submit_resident_multi3(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activations: [&[f32]; 3],
        outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        self.submit_native_resident_multi::<3>(handles, activations, outputs)
    }

    fn submit_resident_multi4(
        &mut self,
        handles: [&NativeQ2WeightHandle; 4],
        activations: [&[f32]; 4],
        outputs: [&mut [f32]; 4],
    ) -> Result<(), Error> {
        self.submit_native_resident_multi::<4>(handles, activations, outputs)
    }

    fn submit_resident_multi6(
        &mut self,
        handles: [&NativeQ2WeightHandle; 6],
        activations: [&[f32]; 6],
        outputs: [&mut [f32]; 6],
    ) -> Result<(), Error> {
        self.submit_native_resident_multi(handles, activations, outputs)
    }

    fn submit_resident_multi10(
        &mut self,
        handles: [&NativeQ2WeightHandle; 10],
        activations: [&[f32]; 10],
        outputs: [&mut [f32]; 10],
    ) -> Result<(), Error> {
        self.submit_native_resident_multi(handles, activations, outputs)
    }

    fn submit_resident_multi8(
        &mut self,
        handles: [&NativeQ2WeightHandle; 8],
        activations: [&[f32]; 8],
        outputs: [&mut [f32]; 8],
    ) -> Result<(), Error> {
        self.submit_native_resident_multi::<8>(handles, activations, outputs)
    }

    fn submit_resident_ffn_swiglu(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_native_resident_ffn_swiglu(gate_handle, up_handle, activation, output)
    }

    fn submit_resident_ffn_chain(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_native_resident_ffn_chain(
            handles,
            activation,
            residual,
            hadamard_block_size,
            output,
        )
    }

    fn supports_ffn_chain_multi2(&self) -> bool {
        !self.failed && self.mode.is_native_q2()
    }

    fn supports_ffn_chain_lora(&self) -> bool {
        !self.failed && self.mode.is_native_q2()
    }

    fn supports_ffn_chain_multi_lora(&self, max_rank: usize) -> bool {
        !self.failed
            && self.mode.is_native_q2()
            && (1..=native_q2::NATIVE_Q2_MAX_FFN_LORA_RANK).contains(&max_rank)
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
        self.submit_native_resident_ffn_chain_lora(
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
        self.submit_native_resident_ffn_chain_multi_lora(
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
        self.submit_native_resident_ffn_chain_multi2(
            handles,
            activations,
            residuals,
            hadamard_block_size,
            outputs,
        )
    }

    fn submit_resident_ffn_swiglu_multi2(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activations: [&[f32]; 2],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        self.submit_native_resident_ffn_swiglu_multi2(gate_handle, up_handle, activations, outputs)
    }

    fn seal_and_flush_resident_arenas(&mut self) -> Result<(), Error> {
        self.seal_and_flush_resident_arenas()
    }

    fn read_resident_weight_bytes(
        &self,
        handle: &NativeQ2WeightHandle,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        self.read_resident_weight_bytes(handle, dst)
    }

    fn submit(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.submit_inner(
            Weights::NativeTransient {
                columns,
                rows,
                bytes: weights,
            },
            Activation::NativeQ2(activation),
            output,
        )
    }
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Safe crate root wraps the native session handle."
)]
pub(crate) struct NativeQ2Session {
    handle: u64,
    domain: i32,
    calls: super::Calls,
    fd: i32,
    allocation_bytes: usize,
    extra_arenas: [ExtraWeightArena; MAX_EXTRA_WEIGHT_ARENAS],
    extra_arena_count: usize,
    queue: *mut c_void,
    memory: *mut c_void,
    expected: QueueBuffer,
    limits: Q2ProjectionLimits,
    columns: usize,
    arch_profile: crate::HtpArchProfile,
    abi_version: crate::HtpAbiVersion,
    resident_weights: HmxQ2WeightRegistry,
    native_resident_weights: NativeQ2WeightRegistry,
    dirty_resident_weights: bool,
    lora_a_stage: native_q2::LoraAStageCache,
    work_deadline: Instant,
    report: Q2ProjectionReport,
    failed: bool,
}

struct NativeQ2OpenRollback {
    handle: u64,
    domain: i32,
    calls: Option<super::Calls>,
    primary: Option<(*mut c_void, i32, usize)>,
    extra_arenas: [ExtraWeightArena; MAX_EXTRA_WEIGHT_ARENAS],
    extra_arena_count: usize,
    queue: *mut c_void,
    cdsp_started: bool,
}

impl NativeQ2OpenRollback {
    const fn new(handle: u64, domain: i32, calls: super::Calls) -> Self {
        Self {
            handle,
            domain,
            calls: Some(calls),
            primary: None,
            extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
            extra_arena_count: 0,
            queue: null_mut(),
            cdsp_started: false,
        }
    }

    fn disarm(
        mut self,
    ) -> Result<
        (
            super::Calls,
            [ExtraWeightArena; MAX_EXTRA_WEIGHT_ARENAS],
            usize,
        ),
        Error,
    > {
        let calls = self.calls.take().ok_or(Error::Contract)?;
        Ok((calls, self.extra_arenas, self.extra_arena_count))
    }
}

impl Drop for NativeQ2OpenRollback {
    fn drop(&mut self) {
        let Some(calls) = self.calls.take() else {
            return;
        };
        if self.cdsp_started {
            // SAFETY: Rollback after CDSP start; stop remote thread before closing queue or unmapping.
            let stop = unsafe { (calls.invoke)(self.handle, compute::STOP_SCALARS, null_mut()) };
            if stop != 0 {
                return;
            }
        }
        if !self.queue.is_null() {
            // SAFETY: Queue was created on `self.domain` and CDSP thread is stopped or never started.
            let qclose = unsafe { (calls.queue_close)(self.queue) };
            if qclose != 0 {
                return;
            }
        }
        for idx in (0..self.extra_arena_count).rev() {
            let arena = self.extra_arenas[idx];
            // SAFETY: Secondary arena was mapped in `self.domain` and queue is closed or never created.
            let unmap = unsafe {
                (calls.unmap)(self.domain, arena.fd, arena.memory, arena.allocation_bytes)
            };
            if unmap != 0 {
                return;
            }
        }
        if let Some((memory, fd, allocation_bytes)) = self.primary {
            // SAFETY: Primary arena was mapped in `self.domain` and queue is closed or never created.
            let unmap = unsafe { (calls.unmap)(self.domain, fd, memory, allocation_bytes) };
            if unmap != 0 {
                return;
            }
        }
        // SAFETY: Queue is closed and all mapped extents in `self.domain` are unmapped.
        let close = unsafe { (calls.close)(self.handle) };
        if close != 0 {
            return;
        }
        for idx in (0..self.extra_arena_count).rev() {
            // SAFETY: Module closed and all domain mappings unmapped; no consumer remains.
            unsafe {
                (calls.free)(self.extra_arenas[idx].memory);
            }
        }
        if let Some((memory, _, _)) = self.primary {
            // SAFETY: Module closed and all domain mappings unmapped; no consumer remains.
            unsafe {
                (calls.free)(memory);
            }
        }
    }
}

fn register_primary_and_push(
    rollback: &mut NativeQ2OpenRollback,
    mapped_stack: &mut MappedArenaStack,
    memory: *mut c_void,
    fd: i32,
    allocation_bytes: usize,
) -> Result<(), Error> {
    rollback.primary = Some((memory, fd, allocation_bytes));
    mapped_stack.push(MappedArenaExtent {
        fd,
        base_addr: memory.addr(),
        allocation_bytes,
    })
}

fn register_extra_and_push(
    rollback: &mut NativeQ2OpenRollback,
    mapped_stack: &mut MappedArenaStack,
    extra_idx: usize,
    arena: ExtraWeightArena,
) -> Result<(), Error> {
    rollback.extra_arenas[extra_idx] = arena;
    rollback.extra_arena_count = extra_idx + 1;
    mapped_stack.push(MappedArenaExtent {
        fd: arena.fd,
        base_addr: arena.memory.addr(),
        allocation_bytes: arena.allocation_bytes,
    })
}

fn map_with_retry(
    map_fn: Map,
    domain: i32,
    fd: i32,
    memory: *mut c_void,
    allocation_bytes: usize,
    max_retries: u8,
) -> i32 {
    let mut status = 0;
    for attempt in 0..=max_retries {
        // SAFETY: caller owns aligned pointer/FD/extent in `domain`.
        status = unsafe { map_fn(domain, fd, memory, 0, allocation_bytes, 2) };
        if status == 0 || attempt == max_retries {
            break;
        }
        std::hint::spin_loop();
    }
    status
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep module open, FastRPC mapping, queue startup and session construction auditable together"
)]
pub(super) fn open_native_q2(
    driver: Driver,
    package: &Path,
    limits: NativeQ2ProjectionLimits,
) -> Result<NativeQ2Session, Error> {
    let started = Instant::now();
    let work_deadline = started
        + limits
            .common
            .duration
            .checked_sub(Duration::from_secs(3))
            .ok_or(Error::Contract)?;
    let mode = Mode::NativeQ2 {
        columns: limits.columns,
    };
    let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0));
    report.batch_operations = mode.batch_operations();
    let (queue_report, opened) = open_module_with_discovery(
        driver,
        package,
        &mut |queue| {
            report.queue = *queue;
        },
        compute::ComputeFixture::GuardedQ2NoBlock,
        crate::HtpLibraryDiscovery::AbsoluteUriThenEnv,
    )?;
    report.queue = queue_report;
    let (handle, domain, calls, arch_profile) = opened.ok_or(Error::Contract)?;
    let mut rollback = NativeQ2OpenRollback::new(handle, domain, calls);
    let Some(calls_ref) = rollback.calls.as_ref() else {
        return Err(Error::Contract);
    };
    let alloc_fn = calls_ref.alloc;
    let free_fn = calls_ref.free;
    let to_fd_fn = calls_ref.to_fd;
    let map_fn = calls_ref.map;
    let queue_create_fn = calls_ref.queue_create;
    let queue_export_fn = calls_ref.queue_export;
    let invoke_fn = calls_ref.invoke;

    if !limits.common.persistent && Instant::now() >= work_deadline {
        return Err(Error::Contract);
    }
    let resident_weights = HmxQ2WeightRegistry::new(0)?;
    let (arena_allocations, arena_count) = native_q2::arena_allocation_bytes(
        limits.columns,
        limits.common.rows,
        limits.resident_weight_bytes,
    )?;
    let (arena_capacities, cap_count) =
        native_q2::arena_capacities(limits.resident_weight_bytes).ok_or(Error::Contract)?;
    if cap_count != arena_count {
        return Err(Error::Contract);
    }
    let allocation_bytes =
        crate::htp_ops::padded_ddr_allocation_bytes(arena_allocations[0], limits.ddr_guard_page)?;
    let allocator_request = i32::try_from(allocation_bytes).map_err(|_| Error::Contract)?;
    let descriptor_size = u32::try_from(allocation_bytes).map_err(|_| Error::Contract)?;
    // SAFETY: one explicitly bounded cached system-heap allocation, under i32 limits.
    let memory = unsafe { alloc_fn(25, 1, allocator_request) };
    if memory.is_null() || !memory.addr().is_multiple_of(4096) {
        if !memory.is_null() {
            // SAFETY: unaligned pointer came directly from alloc_fn above and is unmapped.
            unsafe {
                free_fn(memory);
            }
        }
        return Err(Error::Contract);
    }
    // Zero only the working/header prefix and any alignment/DDR-guard tail;
    // avoid zero-filling gigabytes of weight payload space that will be overwritten.
    let working_zero = allocation_bytes
        .min(native_q2::working_allocation(limits.columns, limits.common.rows));
    // SAFETY: fresh, exclusive, correctly aligned allocator-owned extent.
    unsafe {
        std::ptr::write_bytes(memory.cast::<u8>(), 0, working_zero);
        if allocation_bytes > arena_allocations[0] {
            std::ptr::write_bytes(
                memory.cast::<u8>().wrapping_add(arena_allocations[0]),
                0,
                allocation_bytes - arena_allocations[0],
            );
        }
    }
    // SAFETY: only this driver's fresh allocator-owned pointer is passed back.
    let fd = unsafe { to_fd_fn(memory) };
    let Ok(fd_u32) = u32::try_from(fd) else {
        // SAFETY: primary pointer failed FD conversion before mapping.
        unsafe {
            free_fn(memory);
        }
        return Err(Error::Contract);
    };
    // SAFETY: exact aligned pointer/FD/length and original validated effective domain.
    let result = unsafe { map_fn(domain, fd, memory, 0, allocation_bytes, 2) };
    report.queue.mapping_result = Some(result);
    if result != 0 {
        // SAFETY: primary pointer failed DSP mapping before session ownership.
        unsafe {
            free_fn(memory);
        }
        return Err(Error::Contract);
    }
    let mut mapped_stack = MappedArenaStack::new();
    register_primary_and_push(
        &mut rollback,
        &mut mapped_stack,
        memory,
        fd,
        allocation_bytes,
    )?;
    let mut mapped_capacities = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
    mapped_capacities[0] = arena_capacities[0];
    let allow_partial = limits.allows_partial_secondary_arenas();
    let secondary_retries = limits.mmap_retry_policy.max_retries();
    for (extra_idx, &extra_base_bytes) in arena_allocations[1..arena_count].iter().enumerate() {
        let extra_bytes =
            crate::htp_ops::padded_ddr_allocation_bytes(extra_base_bytes, limits.ddr_guard_page)?;
        let extra_req = i32::try_from(extra_bytes).map_err(|_| Error::Contract)?;
        // SAFETY: each secondary weight arena is bounded by 480 MiB (< i32::MAX).
        let extra_mem = unsafe { alloc_fn(25, 1, extra_req) };
        if extra_mem.is_null() || !extra_mem.addr().is_multiple_of(4096) {
            if !extra_mem.is_null() {
                // SAFETY: unaligned secondary pointer is unmapped and not retained.
                unsafe {
                    free_fn(extra_mem);
                }
            }
            if allow_partial {
                break;
            }
            return Err(Error::Contract);
        }
        // Zero only alignment/DDR-guard padding tail; avoid zero-filling up to 480 MiB
        // per secondary arena before immediately writing packed weights.
        if extra_bytes > extra_base_bytes {
            // SAFETY: fresh, exclusive, page-aligned allocator-owned secondary arena tail.
            unsafe {
                std::ptr::write_bytes(
                    extra_mem.cast::<u8>().wrapping_add(extra_base_bytes),
                    0,
                    extra_bytes - extra_base_bytes,
                );
            }
        }
        // SAFETY: only this driver's fresh allocator-owned pointer is passed back.
        let extra_fd = unsafe { to_fd_fn(extra_mem) };
        let Ok(extra_fd_u32) = u32::try_from(extra_fd) else {
            // SAFETY: fresh secondary pointer failed FD conversion before mapping.
            unsafe {
                free_fn(extra_mem);
            }
            if allow_partial {
                break;
            }
            return Err(Error::Contract);
        };
        let map_status = map_with_retry(
            map_fn,
            domain,
            extra_fd,
            extra_mem,
            extra_bytes,
            secondary_retries,
        );
        if map_status != 0 {
            // SAFETY: fresh secondary pointer failed DSP mapping and is not retained.
            unsafe {
                free_fn(extra_mem);
            }
            if allow_partial {
                break;
            }
            return Err(Error::Contract);
        }
        register_extra_and_push(
            &mut rollback,
            &mut mapped_stack,
            extra_idx,
            ExtraWeightArena {
                memory: extra_mem,
                fd: extra_fd,
                fd_u32: extra_fd_u32,
                allocation_bytes: extra_bytes,
                dirty: false,
                dsp_mapped: false,
            },
        )?;
        mapped_capacities[1 + extra_idx] = arena_capacities[1 + extra_idx];
    }
    let total_mapped_bytes = mapped_stack.total_mapped_bytes();
    report.queue.allocation_succeeded = true;
    report.mapped_allocation_bytes = total_mapped_bytes;
    let native_resident_weights = NativeQ2WeightRegistry::from_arena_capacities_for_profile(
        mapped_capacities,
        1 + rollback.extra_arena_count,
        arch_profile,
    )?;
    let mut queue = null_mut();
    // SAFETY: fixed bounded queues, no callbacks/context; exact checked public ABI.
    let result = unsafe {
        queue_create_fn(
            domain,
            0,
            4096,
            4096,
            None,
            None,
            null_mut(),
            &raw mut queue,
        )
    };
    report.queue.queue_create_result = Some(result);
    if result != 0 || queue.is_null() {
        return Err(Error::Contract);
    }
    rollback.queue = queue;
    let mut queue_id = u64::MAX;
    // SAFETY: one live driver-owned queue and poisoned writable u64 export ID.
    let result = unsafe { queue_export_fn(queue, &raw mut queue_id) };
    report.queue.queue_export_result = Some(result);
    if result != 0 || queue_id == u64::MAX {
        return Err(Error::Contract);
    }
    let mut start = native_q2::start_wire_for_profile(arch_profile, queue_id, total_mapped_bytes)?;
    let mut argument = RemoteBuffer {
        pointer: start.as_mut_ptr().cast(),
        bytes: start.len(),
    };
    // SAFETY: same independently checked 48-byte seven-argument start frame.
    let result = unsafe { invoke_fn(handle, compute::START_SCALARS, &raw mut argument) };
    report.queue.queue_start_result = Some(result);
    if result != 0 {
        return Err(Error::Contract);
    }
    rollback.cdsp_started = true;
    let expected = QueueBuffer {
        fd: fd_u32,
        size: descriptor_size,
        offset: 0,
        flags: 0x90,
        pointer: memory,
    };
    let (calls, extra_arenas, extra_arena_count) = rollback.disarm()?;
    Ok(NativeQ2Session {
        handle,
        domain,
        calls,
        fd,
        allocation_bytes,
        extra_arenas,
        extra_arena_count,
        queue,
        memory,
        expected,
        limits: limits.common,
        columns: limits.columns,
        arch_profile,
        abi_version: crate::HtpAbiVersion::V1GenieX010,
        resident_weights,
        native_resident_weights,
        dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
        work_deadline,
        report,
        failed: false,
    })
}

struct SessionUnwindLatch<'a> {
    failed: &'a mut bool,
    disarmed: bool,
}

impl Drop for SessionUnwindLatch<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            *self.failed = true;
        }
    }
}

impl NativeQ2Session {
    fn with_session<R>(&mut self, f: impl FnOnce(&mut Session<'_, NoopProgress>) -> R) -> R {
        let mut progress = NoopProgress;
        let mapper = Some(DomainMapper {
            domain: self.domain,
            map: self.calls.map,
            unmap: self.calls.unmap,
        });
        let mut unwind_latch = SessionUnwindLatch {
            failed: &mut self.failed,
            disarmed: false,
        };
        let mut session = Session {
            report: &mut self.report,
            queue_write: &self.calls.queue_write,
            queue_read: self.calls.queue_read,
            queue: self.queue,
            memory: self.memory,
            expected: self.expected,
            extra_arenas: self.extra_arenas,
            extra_arena_count: self.extra_arena_count,
            mapper,
            limits: self.limits,
            mode: Mode::NativeQ2 {
                columns: self.columns,
            },
            arch_profile: self.arch_profile,
            abi_version: self.abi_version,
            resident_weights: self.resident_weights,
            native_resident_weights: self.native_resident_weights,
            dirty_resident_weights: self.dirty_resident_weights,
            lora_a_stage: self.lora_a_stage,
            work_deadline: self.work_deadline,
            progress: &mut progress,
            failed: *unwind_latch.failed,
        };
        let out = f(&mut session);
        self.extra_arenas = session.extra_arenas;
        self.native_resident_weights = session.native_resident_weights;
        self.dirty_resident_weights = session.dirty_resident_weights;
        self.lora_a_stage = session.lora_a_stage;
        *unwind_latch.failed = session.failed;
        unwind_latch.disarmed = true;
        out
    }
}

impl NativeQ2Submitter for NativeQ2Session {
    fn set_abi_version(&mut self, abi_version: crate::HtpAbiVersion) -> Result<(), Error> {
        if self.report.operations_submitted != 0 || self.failed {
            return Err(Error::Contract);
        }
        abi_version.require_signed_native_q2()
    }

    fn htp_architecture(&self) -> u32 {
        self.arch_profile.architecture
    }

    fn seal_and_flush_resident_arenas(&mut self) -> Result<(), Error> {
        self.with_session(|session| session.seal_and_flush_resident_arenas())
    }

    fn read_resident_weight_bytes(
        &self,
        handle: &NativeQ2WeightHandle,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        if self.failed || dst.len() != handle.packed_bytes() {
            return Err(Error::Contract);
        }
        let range = self.native_resident_weights.range(handle)?;
        if handle.arena_index() == 0 {
            let working = Mode::NativeQ2 {
                columns: self.columns,
            }
            .allocation_bytes(self.limits.rows);
            let start = working.checked_add(range.start).ok_or(Error::Contract)?;
            let end = working.checked_add(range.end).ok_or(Error::Contract)?;
            if u64::try_from(end).map_or(true, |end| end > u64::from(self.expected.size)) {
                return Err(Error::Contract);
            }
            // SAFETY: read-only slice over a validated, published resident extent in primary arena.
            let src = unsafe {
                std::slice::from_raw_parts(self.memory.cast::<u8>().wrapping_add(start), dst.len())
            };
            dst.copy_from_slice(src);
            Ok(())
        } else {
            let extra_idx = usize::from(handle.arena_index() - 1);
            if extra_idx >= self.extra_arena_count
                || range.end > self.extra_arenas[extra_idx].allocation_bytes
            {
                return Err(Error::Contract);
            }
            // SAFETY: read-only slice over a validated, published resident extent in secondary arena.
            let src = unsafe {
                std::slice::from_raw_parts(
                    self.extra_arenas[extra_idx]
                        .memory
                        .cast::<u8>()
                        .wrapping_add(range.start),
                    dst.len(),
                )
            };
            dst.copy_from_slice(src);
            Ok(())
        }
    }

    fn remaining_operations(&self) -> Option<u64> {
        if self.failed {
            Some(0)
        } else if self.limits.persistent {
            None
        } else {
            Some(u64::from(
                self.limits
                    .operations
                    .saturating_sub(self.report.operations_submitted),
            ))
        }
    }

    fn residency_capacity_bytes(&self) -> usize {
        if self.failed {
            0
        } else {
            self.native_resident_weights.remaining_bytes()
        }
    }

    fn can_reserve_chunks(&self, chunk_byte_sizes: &[usize]) -> bool {
        if self.failed {
            false
        } else {
            self.native_resident_weights
                .can_reserve_chunks(chunk_byte_sizes)
        }
    }

    fn prepare_weights(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        self.with_session(|session| {
            NativeQ2Submitter::prepare_weights(session, columns, rows, weights)
        })
    }

    fn supports_in_place_weight_preparation(&self) -> bool {
        !self.failed
    }

    fn prepare_weights_in_place(
        &mut self,
        columns: usize,
        rows: usize,
        initialize: &mut dyn FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<Option<NativeQ2WeightHandle>, Error> {
        self.with_session(|session| {
            NativeQ2Submitter::prepare_weights_in_place(session, columns, rows, initialize)
        })
    }

    fn submit_resident(
        &mut self,
        handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident(session, handle, activation, output)
        })
    }

    fn submit_resident_validated<'a>(
        &mut self,
        handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &'a mut [f32],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 1>, Error> {
        self.submit_resident(handle, activation, output)?;
        Ok(NativeQ2ValidatedOutputs::from_validated([output]))
    }

    fn submit_resident_batch2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activation: &[f32],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_batch2(session, handles, activation, outputs)
        })
    }

    fn submit_resident_batch2_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activation: &[f32],
        outputs: [&'a mut [f32]; 2],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 2>, Error> {
        let [out0, out1] = outputs;
        self.submit_resident_batch2(handles, activation, [&mut *out0, &mut *out1])?;
        Ok(NativeQ2ValidatedOutputs::from_validated([out0, out1]))
    }

    fn submit_resident_batch3(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_batch3(session, handles, activation, outputs)
        })
    }

    fn submit_resident_batch3_validated<'a>(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        outputs: [&'a mut [f32]; 3],
    ) -> Result<NativeQ2ValidatedOutputs<'a, 3>, Error> {
        let [out0, out1, out2] = outputs;
        self.submit_resident_batch3(handles, activation, [&mut *out0, &mut *out1, &mut *out2])?;
        Ok(NativeQ2ValidatedOutputs::from_validated([out0, out1, out2]))
    }

    fn maximum_resident_token_batch(&self) -> usize {
        if self.failed {
            1
        } else {
            native_q2::resident_packet_limit(self.columns, self.limits.rows)
        }
    }

    fn submit_resident_multi2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 2],
        activations: [&[f32]; 2],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_multi2(session, handles, activations, outputs)
        })
    }

    fn submit_resident_multi3(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activations: [&[f32]; 3],
        outputs: [&mut [f32]; 3],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_multi3(session, handles, activations, outputs)
        })
    }

    fn submit_resident_multi4(
        &mut self,
        handles: [&NativeQ2WeightHandle; 4],
        activations: [&[f32]; 4],
        outputs: [&mut [f32]; 4],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_multi4(session, handles, activations, outputs)
        })
    }

    fn submit_resident_multi6(
        &mut self,
        handles: [&NativeQ2WeightHandle; 6],
        activations: [&[f32]; 6],
        outputs: [&mut [f32]; 6],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_multi6(session, handles, activations, outputs)
        })
    }

    fn submit_resident_multi10(
        &mut self,
        handles: [&NativeQ2WeightHandle; 10],
        activations: [&[f32]; 10],
        outputs: [&mut [f32]; 10],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_multi10(session, handles, activations, outputs)
        })
    }

    fn submit_resident_multi8(
        &mut self,
        handles: [&NativeQ2WeightHandle; 8],
        activations: [&[f32]; 8],
        outputs: [&mut [f32]; 8],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_multi8(session, handles, activations, outputs)
        })
    }

    fn submit_resident_ffn_swiglu(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_ffn_swiglu(
                session,
                gate_handle,
                up_handle,
                activation,
                output,
            )
        })
    }

    fn submit_resident_ffn_chain(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_ffn_chain(
                session,
                handles,
                activation,
                residual,
                hadamard_block_size,
                output,
            )
        })
    }

    fn supports_ffn_chain_multi2(&self) -> bool {
        !self.failed
    }

    fn supports_ffn_chain_lora(&self) -> bool {
        !self.failed
    }

    fn supports_ffn_chain_multi_lora(&self, max_rank: usize) -> bool {
        !self.failed && (1..=native_q2::NATIVE_Q2_MAX_FFN_LORA_RANK).contains(&max_rank)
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
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_ffn_chain_lora(
                session,
                handles,
                activation,
                residual,
                hadamard_block_size,
                lora_a,
                output,
            )
        })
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
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_ffn_chain_multi_lora(
                session,
                handles,
                activation,
                residual,
                hadamard_block_size,
                lora_a_rows,
                lora_dots,
                output,
            )
        })
    }

    fn submit_resident_ffn_chain_multi2(
        &mut self,
        handles: [&NativeQ2WeightHandle; 3],
        activations: [&[f32]; 2],
        residuals: [Option<&[f32]>; 2],
        hadamard_block_size: Option<u32>,
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_ffn_chain_multi2(
                session,
                handles,
                activations,
                residuals,
                hadamard_block_size,
                outputs,
            )
        })
    }

    fn submit_resident_ffn_swiglu_multi2(
        &mut self,
        gate_handle: &NativeQ2WeightHandle,
        up_handle: &NativeQ2WeightHandle,
        activations: [&[f32]; 2],
        outputs: [&mut [f32]; 2],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit_resident_ffn_swiglu_multi2(
                session,
                gate_handle,
                up_handle,
                activations,
                outputs,
            )
        })
    }

    fn submit(
        &mut self,
        columns: usize,
        rows: usize,
        weights: &[u8],
        activation: &[f32],
        output: &mut [f32],
    ) -> Result<(), Error> {
        self.with_session(|session| {
            NativeQ2Submitter::submit(session, columns, rows, weights, activation, output)
        })
    }
}

impl Drop for NativeQ2Session {
    fn drop(&mut self) {
        if !self.failed {
            let extra_extents: [ExtraExtent; MAX_EXTRA_WEIGHT_ARENAS] =
                std::array::from_fn(|idx| self.extra_arenas[idx].as_extent());
            let _ = cleanup_extents(
                self.report.queue,
                &self.calls.cleanup_calls(),
                self.handle,
                self.queue,
                self.domain,
                self.fd,
                self.memory,
                self.allocation_bytes,
                &extra_extents[..self.extra_arena_count],
                &mut |_| {},
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, atomic::Ordering};

    static OPEN_ROLLBACK_SERIAL: Mutex<()> = Mutex::new(());
    static OPEN_ROLLBACK_EVENTS: Mutex<Vec<(&'static str, usize)>> = Mutex::new(Vec::new());
    static FAIL_STOP: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    static FAIL_QCLOSE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    static FAIL_UNMAP_ADDR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static FAIL_CLOSE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

    fn push_open_event(tag: &'static str, addr: usize) {
        if let Ok(mut log) = OPEN_ROLLBACK_EVENTS.lock() {
            log.push((tag, addr));
        }
    }

    unsafe extern "C" fn mock_rb_open(_: *const std::ffi::c_char, _: *mut u64) -> i32 {
        0
    }
    unsafe extern "C" fn mock_rb_close(handle: u64) -> i32 {
        let addr = usize::try_from(handle).unwrap_or(0);
        push_open_event("close", addr);
        FAIL_CLOSE.load(Ordering::Relaxed)
    }
    unsafe extern "C" fn mock_rb_invoke(_: u64, scalar: u32, _: *mut RemoteBuffer) -> i32 {
        push_open_event("stop", usize::try_from(scalar).unwrap_or(0));
        FAIL_STOP.load(Ordering::Relaxed)
    }
    unsafe extern "C" fn mock_rb_alloc(_: i32, _: u32, _: i32) -> *mut c_void {
        null_mut()
    }
    unsafe extern "C" fn mock_rb_free(ptr: *mut c_void) {
        push_open_event("free", ptr.addr());
    }
    unsafe extern "C" fn mock_rb_to_fd(_: *mut c_void) -> i32 {
        -1
    }
    unsafe extern "C" fn mock_rb_map(
        _: i32,
        _: i32,
        _: *mut c_void,
        _: i32,
        _: usize,
        _: i32,
    ) -> i32 {
        -1
    }
    unsafe extern "C" fn mock_rb_unmap(_: i32, _: i32, ptr: *mut c_void, _: usize) -> i32 {
        let addr = ptr.addr();
        push_open_event("unmap", addr);
        if FAIL_UNMAP_ADDR.load(Ordering::Relaxed) == addr {
            -1
        } else {
            0
        }
    }
    unsafe extern "C" fn mock_rb_qcreate(
        _: i32,
        _: u32,
        _: u32,
        _: u32,
        _: super::super::Callback,
        _: super::super::Callback,
        _: *mut c_void,
        _: *mut *mut c_void,
    ) -> i32 {
        -1
    }
    unsafe extern "C" fn mock_rb_qexport(_: *mut c_void, _: *mut u64) -> i32 {
        -1
    }
    unsafe extern "C" fn mock_rb_qclose(queue: *mut c_void) -> i32 {
        push_open_event("qclose", queue.addr());
        FAIL_QCLOSE.load(Ordering::Relaxed)
    }
    unsafe extern "C" fn mock_rb_qwrite(
        _: *mut c_void,
        _: u32,
        _: u32,
        _: *mut QueueBuffer,
        _: u32,
        _: *const u8,
    ) -> i32 {
        -1
    }
    unsafe extern "C" fn mock_rb_qread(
        _: *mut c_void,
        _: *mut u32,
        _: u32,
        _: *mut u32,
        _: *mut QueueBuffer,
        _: u32,
        _: *mut u32,
        _: *mut u8,
    ) -> i32 {
        -1
    }

    fn mock_rollback_calls() -> super::super::Calls {
        super::super::Calls {
            open: mock_rb_open,
            close: mock_rb_close,
            invoke: mock_rb_invoke,
            alloc: mock_rb_alloc,
            free: mock_rb_free,
            to_fd: mock_rb_to_fd,
            map: mock_rb_map,
            unmap: mock_rb_unmap,
            queue_create: mock_rb_qcreate,
            queue_export: mock_rb_qexport,
            queue_close: mock_rb_qclose,
            queue_write: WriteCall::Nonblocking(mock_rb_qwrite),
            queue_read: mock_rb_qread,
        }
    }

    fn take_open_events() -> Vec<(&'static str, usize)> {
        OPEN_ROLLBACK_EVENTS
            .lock()
            .map_or_else(|_| Vec::new(), |mut g| std::mem::take(&mut *g))
    }

    fn populated_open_rollback() -> NativeQ2OpenRollback {
        let mut rb = NativeQ2OpenRollback::new(7, 3, mock_rollback_calls());
        rb.primary = Some((std::ptr::without_provenance_mut(0x1000), 11, 4096));
        rb.extra_arenas[0] = ExtraWeightArena {
            memory: std::ptr::without_provenance_mut(0x2000),
            fd: 12,
            fd_u32: 12,
            allocation_bytes: 4096,
            dirty: false,
            dsp_mapped: false,
        };
        rb.extra_arena_count = 1;
        rb.queue = std::ptr::without_provenance_mut(0x9000);
        rb.cdsp_started = true;
        rb
    }

    #[test]
    fn open_rollback_disarm_partial_and_early_bail_guards_prevent_uaf() -> Result<(), Error> {
        let _guard = OPEN_ROLLBACK_SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        FAIL_STOP.store(0, Ordering::Relaxed);
        FAIL_QCLOSE.store(0, Ordering::Relaxed);
        FAIL_UNMAP_ADDR.store(0, Ordering::Relaxed);
        FAIL_CLOSE.store(0, Ordering::Relaxed);
        let _ = take_open_events();

        // Disarm performs zero cleanup calls.
        let _ = populated_open_rollback().disarm()?;
        assert_eq!(take_open_events(), []);

        // Early bail at STOP_SCALARS skips queue_close, unmap, close, and free.
        FAIL_STOP.store(-1, Ordering::Relaxed);
        drop(populated_open_rollback());
        let events = take_open_events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "stop");
        FAIL_STOP.store(0, Ordering::Relaxed);

        // Early bail at queue_close skips unmap, close, and free.
        FAIL_QCLOSE.store(-1, Ordering::Relaxed);
        drop(populated_open_rollback());
        assert_eq!(take_open_events().len(), 2);
        FAIL_QCLOSE.store(0, Ordering::Relaxed);

        // Early bail at extra arena unmap skips primary unmap, close, and free.
        FAIL_UNMAP_ADDR.store(0x2000, Ordering::Relaxed);
        drop(populated_open_rollback());
        let stop_scalar = usize::try_from(compute::STOP_SCALARS).unwrap_or(0);
        assert_eq!(
            take_open_events(),
            vec![("stop", stop_scalar), ("qclose", 0x9000), ("unmap", 0x2000),]
        );
        // Early bail at primary unmap skips close and free.
        FAIL_UNMAP_ADDR.store(0x1000, Ordering::Relaxed);
        drop(populated_open_rollback());
        assert_eq!(take_open_events().len(), 4);
        FAIL_UNMAP_ADDR.store(0, Ordering::Relaxed);

        // Early bail at close skips free.
        FAIL_CLOSE.store(-1, Ordering::Relaxed);
        drop(populated_open_rollback());
        assert_eq!(take_open_events().len(), 5);
        FAIL_CLOSE.store(0, Ordering::Relaxed);

        // Full unwind cleans extra then primary in reverse acquisition order.
        drop(populated_open_rollback());
        assert_eq!(
            take_open_events(),
            vec![
                ("stop", stop_scalar),
                ("qclose", 0x9000),
                ("unmap", 0x2000),
                ("unmap", 0x1000),
                ("close", 7),
                ("free", 0x2000),
                ("free", 0x1000),
            ]
        );
        Ok(())
    }

    #[test]
    fn native_q2_session_with_session_latches_failed_on_panic_and_skips_drop_cleanup()
    -> Result<(), Error> {
        let _guard = OPEN_ROLLBACK_SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = take_open_events();
        let limits = NativeQ2ProjectionLimits::new(128, 128, 256, Duration::from_secs(10))?;
        let mut session = NativeQ2Session {
            handle: 7,
            domain: 3,
            calls: mock_rollback_calls(),
            fd: 11,
            allocation_bytes: 4096,
            extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
            extra_arena_count: 0,
            queue: std::ptr::without_provenance_mut(0x9000),
            memory: std::ptr::without_provenance_mut(0x1000),
            expected: QueueBuffer {
                fd: 11,
                size: 4096,
                offset: 0,
                flags: 0x90,
                pointer: std::ptr::without_provenance_mut(0x1000),
            },
            limits: limits.common,
            columns: limits.columns,
            arch_profile: crate::HtpArchProfile::v81(),
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            resident_weights: HmxQ2WeightRegistry::new(0)?,
            native_resident_weights: NativeQ2WeightRegistry::new(4096)?,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            work_deadline: Instant::now() + Duration::from_secs(10),
            report: Q2ProjectionReport::new(SessionPreparationReport::new(0)),
            failed: false,
        };
        let panicking = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            session.with_session(|_| {
                let trigger = std::hint::black_box(true);
                assert!(!trigger, "simulated callback unwind inside NativeQ2Session");
            });
        }));
        assert!(panicking.is_err());
        assert!(session.failed);
        assert!(!NativeQ2Submitter::can_reserve_chunks(&session, &[128]));
        assert_eq!(NativeQ2Submitter::residency_capacity_bytes(&session), 0);
        drop(session);
        assert_eq!(take_open_events(), []);
        Ok(())
    }

    #[expect(
        clippy::struct_excessive_bools,
        reason = "The queue mock independently controls submission status, reply delay and sequence, and output validity"
    )]
    struct MockState {
        writes: u32,
        sequence: u64,
        batch_operations: u32,
        n_bufs: u32,
        n_tensors: u32,
        descriptor: [u32; 4],
        pointer: usize,
        write_error: bool,
        reply_delay: bool,
        replies: u32,
        stale_reply: bool,
        bad_numeric: bool,
        bad_member: Option<usize>,
    }

    static SERIAL: Mutex<()> = Mutex::new(());
    static STATE: Mutex<MockState> = Mutex::new(MockState {
        writes: 0,
        sequence: 0,
        batch_operations: 1,
        n_bufs: 1,
        n_tensors: 3,
        descriptor: [0; 4],
        pointer: 0,
        write_error: false,
        reply_delay: false,
        replies: 0,
        stale_reply: false,
        bad_numeric: false,
        bad_member: None,
    });

    unsafe extern "C" fn write(
        _queue: *mut c_void,
        _flags: u32,
        _count: u32,
        descriptor: *mut QueueBuffer,
        _bytes: u32,
        message: *const u8,
    ) -> i32 {
        let Ok(mut state) = STATE.lock() else {
            return -77;
        };
        state.writes += 1;
        // SAFETY: only the session test calls this mock, with its live full
        // descriptor and exact 24-byte request, as checked by the safe submitter.
        let descriptor = unsafe { *descriptor };
        // SAFETY: the request has the full fixed public request extent.
        let request = unsafe { std::slice::from_raw_parts(message, 24) };
        let Ok(sequence) = request[..8].try_into() else {
            return -77;
        };
        let Ok(n_bufs) = request[8..12].try_into() else {
            return -77;
        };
        let Ok(n_tensors) = request[12..16].try_into() else {
            return -77;
        };
        let n_tensors = u32::from_le_bytes(n_tensors);
        let Ok(n_ops) = request[16..20].try_into() else {
            return -77;
        };
        let n_bufs = u32::from_le_bytes(n_bufs);
        let n_ops = u32::from_le_bytes(n_ops);
        state.sequence = u64::from_le_bytes(sequence);
        state.batch_operations = n_ops;
        state.n_bufs = n_bufs;
        state.n_tensors = n_tensors;
        state.descriptor = [
            descriptor.fd,
            descriptor.size,
            descriptor.offset,
            descriptor.flags,
        ];
        state.pointer = descriptor.pointer.expose_provenance();
        let Ok(allocation_bytes) = usize::try_from(descriptor.size) else {
            return -77;
        };
        // SAFETY: the test's unique Vec owns this exact allocation; submit has
        // relinquished its mutable preparation slice before mock consumption.
        let memory = unsafe {
            std::slice::from_raw_parts_mut(descriptor.pointer.cast::<u8>(), allocation_bytes)
        };
        let Ok(n_bufs_usize) = usize::try_from(n_bufs) else {
            return -77;
        };
        let Ok(members) = usize::try_from(n_ops) else {
            return -77;
        };
        let Ok(tensor_count) = usize::try_from(n_tensors) else {
            return -77;
        };
        let tensors_base = 24 * n_bufs_usize;
        let ops_base = tensors_base + tensor_count * 56;
        for member in 0..members {
            let output_index = ops_base + member * 232 + 220;
            let Ok(output_index) = memory[output_index..output_index + 2].try_into() else {
                return -77;
            };
            let output_index = usize::from(u16::from_le_bytes(output_index));
            let desc_base = tensors_base + output_index * 56;
            let Ok(offset) = memory[desc_base..desc_base + 8].try_into() else {
                return -77;
            };
            let Ok(offset) = usize::try_from(u64::from_le_bytes(offset)) else {
                return -77;
            };
            let Ok(output_bytes) = memory[desc_base + 8..desc_base + 12].try_into() else {
                return -77;
            };
            let Ok(output_bytes) = usize::try_from(u32::from_le_bytes(output_bytes)) else {
                return -77;
            };
            let value = if state.bad_numeric || state.bad_member == Some(member) {
                f32::NAN
            } else {
                let Ok(step) = u8::try_from(member) else {
                    return -77;
                };
                7.0_f32 + f32::from(step)
            };
            for slot in memory[offset..offset + output_bytes].as_chunks_mut::<4>().0 {
                *slot = value.to_le_bytes();
            }
        }
        if state.write_error { 14 } else { 0 }
    }

    unsafe extern "C" fn read(
        _queue: *mut c_void,
        flags: *mut u32,
        _capacity: u32,
        count: *mut u32,
        descriptor: *mut QueueBuffer,
        _maximum: u32,
        bytes: *mut u32,
        reply: *mut u8,
    ) -> i32 {
        let Ok(mut state) = STATE.lock() else {
            return -77;
        };
        if std::mem::take(&mut state.reply_delay) {
            // The device has written a plausible payload but its completion
            // packet is still pending. The host must poll before consuming it.
            return 516;
        }
        state.replies = state.replies.saturating_add(1);
        let [fd, size, offset, buffer_flags] = state.descriptor;
        let mut response = [0; 88];
        let sequence = if state.stale_reply {
            state.sequence - 1
        } else {
            state.sequence
        };
        let n_ops = state.batch_operations.max(1);
        let n_bufs = state.n_bufs.max(1);
        let n_tensors = state.n_tensors;
        response[..8].copy_from_slice(&sequence.to_le_bytes());
        for (offset, value) in [(24, 1_u32), (28, n_bufs), (32, n_tensors), (36, n_ops)] {
            response[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        // SAFETY: safe session supplies writable capacities for each output;
        // the pointer was originally recorded from that test-owned allocation.
        unsafe {
            *flags = 3;
        }
        // SAFETY: safe session supplies one writable u32 count.
        unsafe {
            *count = 1;
        }
        // SAFETY: safe session supplies one writable u32 byte extent.
        unsafe {
            *bytes = 88;
        }
        // SAFETY: safe session supplies one writable complete descriptor.
        unsafe {
            *descriptor = QueueBuffer {
                fd,
                size,
                offset,
                flags: buffer_flags,
                pointer: std::ptr::with_exposed_provenance_mut(state.pointer),
            };
        }
        // SAFETY: safe session supplies a nonoverlapping writable 88-byte reply.
        unsafe {
            std::ptr::copy_nonoverlapping(response.as_ptr(), reply, 88);
        }
        0
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Keep correlated single-op session assertions and queue-write checks together"
    )]
    fn actual_session_reuses_only_correlated_results_and_never_retries_failure() -> Result<(), Error>
    {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let fixed = compute::q2_fixture_image(0, 7);
        let weights = &fixed[1024..3328];
        let mut activation = [[0.0; 256]; 2];
        for (index, value) in activation.iter_mut().flatten().enumerate() {
            *value = f32::from_le_bytes(
                fixed[5120 + index * 4..5124 + index * 4]
                    .try_into()
                    .map_err(|_| Error::Contract)?,
            );
        }
        for case in 0..5 {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.sequence = 0;
                state.batch_operations = 1;
                state.n_bufs = 1;
                state.write_error = case == 1;
                state.reply_delay = matches!(case, 0 | 2);
                state.replies = 0;
                state.stale_reply = case == 2;
                state.bad_numeric = case == 3;
                state.bad_member = None;
            }
            let limits = Q2ProjectionLimits::new(32, 24_000, Duration::from_secs(4))?;
            let mut memory = vec![0; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            // Seed prior accepted work to exercise the real 24,000-write edge
            // without submitting a diagnostic-sized workload in a unit test.
            report.operations_submitted = 23_998;
            report.operations_completed = 23_998;
            report.queue_writes_submitted = 23_998;
            report.queue_writes_completed = 23_998;
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits,
                mode: Mode::Guarded,
                resident_weights: HmxQ2WeightRegistry::new(0)?,
                native_resident_weights: NativeQ2WeightRegistry::new(0)?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: if case == 4 {
                    Instant::now()
                } else {
                    Instant::now() + Duration::from_secs(1)
                },
                progress: &mut progress,
                failed: false,
            };
            let mut output = [99.0; 64];
            assert_eq!(GuardedQ2Submitter::remaining_operations(&session), Some(2));
            let first = GuardedQ2Submitter::submit(&mut session, weights, &activation, &mut output);
            if case == 0 {
                assert!(first.is_ok());
                assert_eq!(GuardedQ2Submitter::remaining_operations(&session), Some(1));
                assert_eq!(output, [7.0; 64]);
                assert!(
                    GuardedQ2Submitter::submit(&mut session, weights, &activation, &mut output)
                        .is_ok()
                );
                assert_eq!(session.report.operations_completed, 24_000);
                assert_eq!(session.report.operations_submitted, 24_000);
                assert_eq!(GuardedQ2Submitter::remaining_operations(&session), Some(0));
                assert!(
                    GuardedQ2Submitter::submit(&mut session, weights, &activation, &mut output)
                        .is_err()
                );
                assert!(session.failed);
                assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 2);
            } else {
                assert!(first.is_err());
                assert_eq!(GuardedQ2Submitter::remaining_operations(&session), Some(0));
                assert!(output.iter().all(|value| value.is_nan()));
                assert!(
                    GuardedQ2Submitter::submit(&mut session, weights, &activation, &mut output)
                        .is_err()
                );
                assert_eq!(session.report.operations_completed, 23_998);
                assert_eq!(
                    session.report.operations_submitted,
                    23_998 + u32::from(case != 4)
                );
                assert_eq!(
                    STATE.lock().map_err(|_| Error::Contract)?.writes,
                    u32::from(case != 4)
                );
            }
            assert_eq!(
                STATE.lock().map_err(|_| Error::Contract)?.replies,
                match case {
                    0 => 2,
                    2 | 3 => 1,
                    _ => 0,
                }
            );
            assert!(session.report.queue.poisoned);
            assert_eq!(session.report.queue.queue_stop_result, None);
            assert_eq!(session.report.queue.unmapping_result, None);
            assert!(!session.report.completed_cycle());
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Keep eight-plane HMX session assertions and queue-write checks together"
    )]
    fn hmx_session_checks_all_eight_planes_and_retains_uncertain_owners() -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let mut weights = vec![0x55; 1152];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = [0, 0x3c];
            }
        }
        let activation = [[1.0; 128]; 8];
        for case in 0..5 {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.sequence = 0;
                state.batch_operations = 1;
                state.n_bufs = 1;
                state.write_error = case == 1;
                state.stale_reply = case == 2;
                state.bad_numeric = case == 3;
                state.bad_member = None;
            }
            let limits = HmxQ2ProjectionLimits::new(32, 24_000, Duration::from_secs(4))?;
            let mut memory = vec![0; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            report.queue.hmx_bitplane = true;
            report.operations_submitted = 23_998;
            report.operations_completed = 23_998;
            report.queue_writes_submitted = 23_998;
            report.queue_writes_completed = 23_998;
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::Hmx,
                resident_weights: HmxQ2WeightRegistry::new(0)?,
                native_resident_weights: NativeQ2WeightRegistry::new(0)?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: if case == 4 {
                    Instant::now()
                } else {
                    Instant::now() + Duration::from_secs(1)
                },
                progress: &mut progress,
                failed: false,
            };
            let mut output = [99.0; 256];
            assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(2));
            let first = HmxQ2Submitter::submit(&mut session, &weights, &activation, &mut output);
            if case == 0 {
                assert!(first.is_ok());
                assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(1));
                assert_eq!(output, [7.0; 256]);
                assert!(
                    HmxQ2Submitter::submit(&mut session, &weights, &activation, &mut output)
                        .is_ok()
                );
                assert_eq!(session.report.operations_completed, 24_000);
                assert_eq!(session.report.operations_submitted, 24_000);
                assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(0));
                assert!(
                    HmxQ2Submitter::submit(&mut session, &weights, &activation, &mut output)
                        .is_err()
                );
                assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 2);
            } else {
                assert!(first.is_err());
                assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(0));
                assert!(output.iter().all(|value| value.is_nan()));
                assert!(
                    HmxQ2Submitter::submit(&mut session, &weights, &activation, &mut output)
                        .is_err()
                );
                assert_eq!(session.report.operations_completed, 23_998);
                assert_eq!(
                    session.report.operations_submitted,
                    23_998 + u32::from(case != 4)
                );
                assert_eq!(
                    STATE.lock().map_err(|_| Error::Contract)?.writes,
                    u32::from(case != 4)
                );
            }
            assert!(session.report.is_hmx_bitplane_control());
            assert!(!session.report.queue.is_guarded_q2_control());
            assert!(session.report.queue.is_nonblocking_write_control());
            assert!(session.report.queue.poisoned);
            assert_eq!(session.report.queue.queue_stop_result, None);
            assert_eq!(session.report.queue.unmapping_result, None);
            assert!(!session.report.completed_cycle());
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercise one complete native owner across independent queue and identity failure cases"
    )]
    fn resident_hmx_reuses_immutable_arena_and_never_reuses_a_faulted_owner() -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let mut weights = vec![0x55; 1152];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = [0, 0x3c];
            }
        }
        let activation = [[1.0; 128]; 8];
        for case in 0..6 {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.sequence = 0;
                state.batch_operations = 1;
                state.n_bufs = 1;
                state.write_error = case == 1;
                state.stale_reply = case == 2;
                state.bad_numeric = case == 3;
                state.bad_member = None;
            }
            let limits = HmxQ2ProjectionLimits::new(32, 3, Duration::from_secs(4))?
                .with_resident_weights(2304)?;
            let mut memory = vec![0; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            report.queue.hmx_bitplane = true;
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::Hmx,
                resident_weights: HmxQ2WeightRegistry::new(limits.resident_weight_bytes())?,
                native_resident_weights: NativeQ2WeightRegistry::new(0)?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: if case == 4 {
                    Instant::now()
                } else {
                    Instant::now() + Duration::from_secs(1)
                },
                progress: &mut progress,
                failed: false,
            };
            if case == 4 {
                assert!(HmxQ2Submitter::prepare_weights(&mut session, &weights).is_err());
                assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(0));
                assert_eq!(HmxQ2Submitter::residency_capacity_bytes(&session), 0);
                assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 0);
                continue;
            }
            let first =
                HmxQ2Submitter::prepare_weights(&mut session, &weights)?.ok_or(Error::Contract)?;
            let second =
                HmxQ2Submitter::prepare_weights(&mut session, &weights)?.ok_or(Error::Contract)?;
            assert!(HmxQ2Submitter::prepare_weights(&mut session, &weights)?.is_none());
            assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(3));
            assert_eq!(HmxQ2Submitter::residency_capacity_bytes(&session), 0);
            let arena = hmx_projection::layout(32).allocation;
            assert_eq!(&memory[arena..arena + 1152], &weights);
            assert_eq!(&memory[arena + 1152..arena + 2304], &weights);
            let mut foreign = HmxQ2WeightRegistry::new(1152)?;
            let foreign = foreign.prepare(&weights)?.ok_or(Error::Contract)?;
            let handle = if case == 5 { &foreign } else { &first };
            let mut output = [99.0; 256];
            let result =
                HmxQ2Submitter::submit_resident(&mut session, handle, &activation, &mut output);
            if case == 0 {
                assert!(result.is_ok());
                assert_eq!(output, [7.0; 256]);
                HmxQ2Submitter::submit(&mut session, &weights, &activation, &mut output)?;
                HmxQ2Submitter::submit_resident(&mut session, &second, &activation, &mut output)?;
                assert_eq!(session.report.operations_completed, 3);
                assert_eq!(&memory[arena..arena + 1152], &weights);
                assert_eq!(&memory[arena + 1152..arena + 2304], &weights);
                assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 3);
                assert!(
                    HmxQ2Submitter::submit_resident(&mut session, &first, &activation, &mut output)
                        .is_err()
                );
            } else {
                assert!(result.is_err());
                assert!(output.iter().all(|value| value.is_nan()));
                assert_eq!(session.report.operations_completed, 0);
                assert!(
                    HmxQ2Submitter::submit_resident(&mut session, &first, &activation, &mut output)
                        .is_err()
                );
                assert!(HmxQ2Submitter::prepare_weights(&mut session, &weights).is_err());
                assert_eq!(
                    STATE.lock().map_err(|_| Error::Contract)?.writes,
                    u32::from(case != 5)
                );
            }
            assert!(session.failed);
            assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(0));
            assert!(session.report.queue.poisoned);
            assert_eq!(session.report.queue.queue_stop_result, None);
            assert_eq!(session.report.queue.unmapping_result, None);
            assert!(!session.report.completed_cycle());
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercise batch-four streaming, resident, capacity, and per-member failure cases on one mock queue"
    )]
    fn batch4_hmx_session_checks_all_twelve_tensors_four_outputs_and_capacity() -> Result<(), Error>
    {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let mut weights = vec![0x55; 1152];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = [0, 0x3c];
            }
        }
        let activation = [[1.0; 128]; 8];
        for case in 0..8 {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.sequence = 0;
                state.batch_operations = 4;
                state.n_bufs = 1;
                state.write_error = case == 1;
                state.stale_reply = case == 2;
                state.bad_numeric = false;
                state.bad_member = if (3..7).contains(&case) {
                    Some(case - 3)
                } else {
                    None
                };
            }
            let limits = HmxQ2ProjectionLimits::new(32, 24_000, Duration::from_secs(4))?
                .with_batch_four()?
                .with_resident_weights(4 * 1152)?;
            let mut memory = vec![0; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            report.queue.hmx_bitplane = true;
            report.batch_operations = 4;
            report.operations_submitted = if case == 7 { 23_998 } else { 23_992 };
            report.operations_completed = report.operations_submitted;
            report.queue_writes_submitted = report.operations_submitted / 4;
            report.queue_writes_completed = report.operations_completed / 4;
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::HmxBatch4,
                resident_weights: HmxQ2WeightRegistry::new(limits.resident_weight_bytes())?,
                native_resident_weights: NativeQ2WeightRegistry::new(0)?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: Instant::now() + Duration::from_secs(1),
                progress: &mut progress,
                failed: false,
            };
            let first =
                HmxQ2Submitter::prepare_weights(&mut session, &weights)?.ok_or(Error::Contract)?;
            let second =
                HmxQ2Submitter::prepare_weights(&mut session, &weights)?.ok_or(Error::Contract)?;
            let third =
                HmxQ2Submitter::prepare_weights(&mut session, &weights)?.ok_or(Error::Contract)?;
            let fourth =
                HmxQ2Submitter::prepare_weights(&mut session, &weights)?.ok_or(Error::Contract)?;
            let mut out0 = [99.0; 256];
            let mut out1 = [99.0; 256];
            let mut out2 = [99.0; 256];
            let mut out3 = [99.0; 256];
            let res = HmxQ2Submitter::submit_batch4(
                &mut session,
                [&weights, &weights, &weights, &weights],
                [&activation, &activation, &activation, &activation],
                [&mut out0, &mut out1, &mut out2, &mut out3],
            );
            if case == 0 {
                assert!(res.is_ok());
                assert_eq!(out0, [7.0; 256]);
                assert_eq!(out1, [8.0; 256]);
                assert_eq!(out2, [9.0; 256]);
                assert_eq!(out3, [10.0; 256]);
                assert_eq!(session.report.operations_submitted, 23_996);
                assert_eq!(session.report.operations_completed, 23_996);
                assert_eq!(session.report.queue_writes_submitted, 5999);
                assert_eq!(session.report.queue_writes_completed, 5999);
                let res2 = HmxQ2Submitter::submit_resident_batch4(
                    &mut session,
                    [&first, &second, &third, &fourth],
                    [&activation, &activation, &activation, &activation],
                    [&mut out0, &mut out1, &mut out2, &mut out3],
                );
                assert!(res2.is_ok());
                assert_eq!(session.report.operations_submitted, 24_000);
                assert_eq!(session.report.operations_completed, 24_000);
                assert_eq!(session.report.queue_writes_submitted, 6000);
                assert_eq!(session.report.queue_writes_completed, 6000);
                assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(0));
                assert!(
                    HmxQ2Submitter::submit_resident_batch4(
                        &mut session,
                        [&first, &second, &third, &fourth],
                        [&activation, &activation, &activation, &activation],
                        [&mut out0, &mut out1, &mut out2, &mut out3],
                    )
                    .is_err()
                );
                assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 2);
            } else {
                assert!(res.is_err());
                assert!(out0.iter().all(|value| value.is_nan()));
                assert!(out1.iter().all(|value| value.is_nan()));
                assert!(out2.iter().all(|value| value.is_nan()));
                assert!(out3.iter().all(|value| value.is_nan()));
                assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(0));
                assert_eq!(
                    STATE.lock().map_err(|_| Error::Contract)?.writes,
                    u32::from(case != 7)
                );
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercise batch-ten streaming, resident, capacity, and per-member failure cases on one mock queue"
    )]
    fn batch10_hmx_session_checks_all_thirty_tensors_ten_outputs_and_capacity() -> Result<(), Error>
    {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let mut weights = vec![0x55; 1152];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = [0, 0x3c];
            }
        }
        let activation = [[1.0; 128]; 8];
        for case in 0..4 {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.sequence = 0;
                state.batch_operations = 10;
                state.n_bufs = 1;
                state.write_error = case == 1;
                state.stale_reply = false;
                state.bad_numeric = false;
                state.bad_member = if case == 2 { Some(9) } else { None };
            }
            let limits = HmxQ2ProjectionLimits::new(32, 24_000, Duration::from_secs(4))?
                .with_batch_ten()?
                .with_resident_weights(10 * 1152)?;
            let mut memory = vec![0; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            report.queue.hmx_bitplane = true;
            report.batch_operations = 10;
            report.operations_submitted = if case == 3 { 23_995 } else { 23_980 };
            report.operations_completed = report.operations_submitted;
            report.queue_writes_submitted = report.operations_submitted / 10;
            report.queue_writes_completed = report.operations_completed / 10;
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::HmxBatch10,
                resident_weights: HmxQ2WeightRegistry::new(limits.resident_weight_bytes())?,
                native_resident_weights: NativeQ2WeightRegistry::new(0)?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: Instant::now() + Duration::from_secs(1),
                progress: &mut progress,
                failed: false,
            };
            let mut handles = Vec::new();
            for _ in 0..10 {
                handles.push(
                    HmxQ2Submitter::prepare_weights(&mut session, &weights)?
                        .ok_or(Error::Contract)?,
                );
            }
            let handle_refs: [&HmxQ2WeightHandle; 10] =
                std::array::from_fn(|member| &handles[member]);
            let mut outs = [[99.0_f32; 256]; 10];
            let res = {
                let out_refs: [&mut [f32]; 10] = outs.each_mut().map(<[f32; 256]>::as_mut_slice);
                HmxQ2Submitter::submit_batch10(
                    &mut session,
                    [&weights; 10],
                    [&activation; 10],
                    out_refs,
                )
            };
            if case == 0 {
                assert!(res.is_ok());
                for (member, out) in outs.iter().enumerate() {
                    let step = u8::try_from(member).map_err(|_| Error::Contract)?;
                    assert_eq!(*out, [7.0 + f32::from(step); 256]);
                }
                assert_eq!(session.report.operations_submitted, 23_990);
                assert_eq!(session.report.operations_completed, 23_990);
                assert_eq!(session.report.queue_writes_submitted, 2399);
                assert_eq!(session.report.queue_writes_completed, 2399);
                let res2 = {
                    let out_refs: [&mut [f32]; 10] =
                        outs.each_mut().map(<[f32; 256]>::as_mut_slice);
                    HmxQ2Submitter::submit_resident_batch10(
                        &mut session,
                        handle_refs,
                        [&activation; 10],
                        out_refs,
                    )
                };
                assert!(res2.is_ok());
                assert_eq!(session.report.operations_submitted, 24_000);
                assert_eq!(session.report.operations_completed, 24_000);
                assert_eq!(session.report.queue_writes_submitted, 2400);
                assert_eq!(session.report.queue_writes_completed, 2400);
            } else {
                assert!(res.is_err());
                for out in &outs {
                    assert!(out.iter().all(|value| value.is_nan()));
                }
            }
            assert_eq!(HmxQ2Submitter::remaining_operations(&session), Some(0));
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "One fake-arena lifecycle compares direct and copied preparation and all pre-publication failures."
    )]
    fn native_q2_in_place_preparation_preserves_extents_and_atomic_publication() -> Result<(), Error>
    {
        let mut weights = vec![0x55_u8; 1152];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = 0x3800_u16.to_le_bytes();
            }
        }
        for case in 0..7 {
            let capacity = if case == 4 { 1152 } else { 4096 };
            let limits = NativeQ2ProjectionLimits::new(128, 32, 4, Duration::from_secs(4))?
                .with_resident_weights(capacity)?;
            let mut memory = vec![0xa5_u8; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = NoopProgress;
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::NativeQ2 { columns: 128 },
                resident_weights: HmxQ2WeightRegistry::new(0)?,
                native_resident_weights: NativeQ2WeightRegistry::new(capacity)?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: Instant::now() + Duration::from_secs(4),
                progress: &mut progress,
                failed: false,
            };
            assert!(session.supports_in_place_weight_preparation());
            let copied = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights)?
                .ok_or(Error::Contract)?;
            let copied_range = session.native_resident_weights.range(&copied)?;
            assert_eq!(copied_range, 0..1152);
            let mut called = false;
            let mut initialize = |destination: &mut [u8]| {
                called = true;
                assert_eq!(destination.len(), weights.len());
                destination.copy_from_slice(&weights);
                if case == 1 {
                    destination.fill(0x33);
                    return Err(Error::Contract);
                }
                if case == 2 {
                    destination[512..514].copy_from_slice(&0x7e00_u16.to_le_bytes());
                }
                if case == 5 {
                    std::panic::resume_unwind(Box::new(()));
                }
                Ok(())
            };
            let columns = if case == 3 { usize::MAX } else { 128 };
            let result = if case == 5 {
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        session.prepare_weights_in_place(columns, 32, &mut initialize)
                    }))
                    .is_err()
                );
                // An unwound callback never publishes a handle or registry growth.
                assert_eq!(session.native_resident_weights.used_bytes(), 1152);
                session.prepare_weights_in_place(128, 32, &mut |destination| {
                    destination.copy_from_slice(&weights);
                    Ok(())
                })
            } else {
                if case == 6 {
                    session.work_deadline = Instant::now();
                }
                session.prepare_weights_in_place(columns, 32, &mut initialize)
            };
            if matches!(case, 0 | 5) {
                let direct = result?.ok_or(Error::Contract)?;
                assert_eq!(direct.columns(), copied.columns());
                assert_eq!(direct.rows(), copied.rows());
                assert_eq!(direct.packed_bytes(), copied.packed_bytes());
                assert_eq!(session.native_resident_weights.range(&direct)?, 1152..2304);
                assert_eq!(session.report.resident_weight_preparations, 2);
            } else {
                if case == 4 {
                    assert!(result?.is_none());
                } else {
                    assert!(result.is_err());
                    assert!(session.failed);
                }
                assert_eq!(session.native_resident_weights.used_bytes(), 1152);
                assert_eq!(session.report.resident_weight_preparations, 1);
            }
            assert_eq!(called, matches!(case, 0 | 1 | 2 | 5));
            let start = Mode::NativeQ2 { columns: 128 }.allocation_bytes(32);
            assert_eq!(&memory[start..start + weights.len()], weights);
            if matches!(case, 0 | 5) {
                assert_eq!(&memory[start + 1152..start + 2304], weights);
            }
            assert!(memory[..start].iter().all(|&byte| byte == 0xa5));
            assert!(memory[start + 2304..].iter().all(|&byte| byte == 0xa5));
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Keep the complete fake native session, scoped flush and finite evidence failure lifecycle together"
    )]
    fn resident_native_q2_scopes_queue_buffer_flush_after_initial_dirty_submission()
    -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let mut weights = vec![0x55_u8; 1152];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = [0, 0x3c];
            }
        }
        let activation = [1.0_f32; 128];
        {
            let mut state = STATE.lock().map_err(|_| Error::Contract)?;
            state.writes = 0;
            state.sequence = 0;
            state.batch_operations = 1;
            state.n_bufs = 1;
            state.write_error = false;
            state.stale_reply = false;
            state.bad_numeric = false;
            state.bad_member = None;
        }
        let limits = NativeQ2ProjectionLimits::new(128, 32, 4, Duration::from_secs(4))?
            .with_resident_weights(16_384)?;
        let mut memory = vec![0_u8; limits.allocation_bytes()];
        let pointer = memory.as_mut_ptr().cast::<c_void>();
        let full_size = u32::try_from(memory.len()).map_err(|_| Error::Contract)?;
        // Paired-chain scratch precedes the resident arena even for this single
        // projection. Flush only prepared weights, then only the active output;
        // neither prefix includes unused resident capacity.
        let working_bytes = Mode::NativeQ2 { columns: 128 }.allocation_bytes(32);
        let dirty_flush_size =
            u32::try_from((working_bytes + weights.len()).next_multiple_of(4096))
                .map_err(|_| Error::Contract)?;
        let active = native_q2::layout(128, 32);
        let warm_flush_size =
            u32::try_from((active.output + 32 * size_of::<f32>()).next_multiple_of(4096))
                .map_err(|_| Error::Contract)?;
        assert!(warm_flush_size < dirty_flush_size);
        assert!(dirty_flush_size < full_size);
        let expected = QueueBuffer {
            fd: 7,
            size: full_size,
            offset: 0,
            flags: 0x90,
            pointer,
        };
        let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
        report.queue.poisoned = true;
        let queue_write = WriteCall::Nonblocking(write);
        let mut progress = |_: &Q2ProjectionReport| {};
        let mut session = Session {
            report: &mut report,
            queue_write: &queue_write,
            queue_read: read,
            queue: null_mut(),
            memory: pointer,
            expected,
            extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
            extra_arena_count: 0,
            mapper: None,
            limits: limits.common,
            mode: Mode::NativeQ2 { columns: 128 },
            resident_weights: HmxQ2WeightRegistry::new(0)?,
            native_resident_weights: NativeQ2WeightRegistry::new(limits.resident_weight_bytes())?,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            arch_profile: crate::HtpArchProfile::v81(),
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            work_deadline: Instant::now() + Duration::from_secs(1),
            progress: &mut progress,
            failed: false,
        };
        let handle = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights)?
            .ok_or(Error::Contract)?;
        assert!(session.dirty_resident_weights);
        let mut output = [99.0_f32; 32];
        let destination = (output.as_ptr(), output.len());
        NativeQ2Submitter::submit_resident_validated(
            &mut session,
            &handle,
            &activation,
            &mut output,
        )?
        .validate_destinations([destination])?;
        assert_eq!(output, [7.0_f32; 32]);
        assert!(!session.dirty_resident_weights);
        assert_eq!(
            STATE.lock().map_err(|_| Error::Contract)?.descriptor[1],
            dirty_flush_size
        );

        output.fill(99.0);
        let destination = (output.as_ptr(), output.len());
        NativeQ2Submitter::submit_resident_validated(
            &mut session,
            &handle,
            &activation,
            &mut output,
        )?
        .validate_destinations([destination])?;
        assert_eq!(output, [7.0_f32; 32]);
        assert_eq!(
            STATE.lock().map_err(|_| Error::Contract)?.descriptor[1],
            warm_flush_size
        );
        // Preparing more weights after a warm submission must restore the
        // primary arena's upload dependency. Append enough to cross a page so
        // a cached warm descriptor cannot accidentally pass this control.
        for _ in 0..3 {
            let _ = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights)?
                .ok_or(Error::Contract)?;
        }
        let appended = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights)?
            .ok_or(Error::Contract)?;
        let appended_flush_size = u32::try_from(
            (working_bytes + session.native_resident_weights.arena_used_bytes(0))
                .next_multiple_of(4096),
        )
        .map_err(|_| Error::Contract)?;
        assert!(appended_flush_size > dirty_flush_size);
        assert!(session.dirty_resident_weights);
        NativeQ2Submitter::submit_resident(&mut session, &appended, &activation, &mut output)?;
        assert_eq!(output, [7.0_f32; 32]);
        assert!(!session.dirty_resident_weights);
        assert_eq!(
            STATE.lock().map_err(|_| Error::Contract)?.descriptor[1],
            appended_flush_size
        );
        STATE.lock().map_err(|_| Error::Contract)?.bad_numeric = true;
        assert!(
            NativeQ2Submitter::submit_resident_validated(
                &mut session,
                &handle,
                &activation,
                &mut output,
            )
            .is_err()
        );
        assert!(output.iter().all(|value| value.is_nan()));
        assert!(session.failed);
        assert_eq!(session.report.operations_completed, 3);
        assert_eq!(session.report.queue_writes_completed, 3);
        assert!(
            NativeQ2Submitter::submit_resident_validated(
                &mut session,
                &handle,
                &activation,
                &mut output,
            )
            .is_err()
        );
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 4);
        assert_eq!(
            &memory[working_bytes..working_bytes + weights.len()],
            weights
        );
        Ok(())
    }

    fn resident_native_q2_weights_32() -> Vec<u8> {
        let mut weights = vec![0x55_u8; 1152];
        for tile in weights.as_chunks_mut::<576>().0 {
            for scale in tile[512..].as_chunks_mut::<2>().0 {
                *scale = [0, 0x3c];
            }
        }
        weights
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercise every optional chain shape through the actual borrowed session, including warm flushes and complete resource accounting"
    )]
    fn resident_native_q2_full_ffn_chain_executes_all_optional_shapes_and_reuses_flush()
    -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let weights = resident_native_q2_weights_32().repeat(4);
        let activation = [1.0_f32; 128];
        let residual = [2.0_f32; 128];
        for (hadamard, add, operations, tensors) in [
            (None, false, 4_u32, 12_u32),
            (Some(64), false, 5, 14),
            (None, true, 5, 15),
            (Some(64), true, 6, 17),
        ] {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.write_error = false;
                state.stale_reply = false;
                state.bad_numeric = false;
                state.bad_member = None;
            }
            let limits = NativeQ2ProjectionLimits::new(128, 128, 16, Duration::from_secs(4))?
                .with_resident_weights(16_384)?;
            let mut memory = vec![0_u8; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::NativeQ2 { columns: 128 },
                resident_weights: HmxQ2WeightRegistry::new(0)?,
                native_resident_weights: NativeQ2WeightRegistry::new(
                    limits.resident_weight_bytes(),
                )?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: Instant::now() + Duration::from_secs(1),
                progress: &mut progress,
                failed: false,
            };
            let handle = NativeQ2Submitter::prepare_weights(&mut session, 128, 128, &weights)?
                .ok_or(Error::Contract)?;
            let mut output = [99.0_f32; 128];
            let selected_residual = add.then_some(residual.as_slice());
            session.submit_resident_ffn_chain(
                [&handle; 3],
                &activation,
                selected_residual,
                hadamard,
                &mut output,
            )?;
            let expected_value =
                7.0 + f32::from(u8::try_from(operations - 1).map_err(|_| Error::Contract)?);
            assert_eq!(output, [expected_value; 128]);
            assert_eq!(session.report.operations_completed, operations);
            assert_eq!(session.report.resident_submissions, 3);
            assert_eq!(session.report.queue_writes_completed, 1);
            assert!(!session.dirty_resident_weights);
            {
                let state = STATE.lock().map_err(|_| Error::Contract)?;
                assert_eq!(state.n_tensors, tensors);
                assert_eq!(state.batch_operations, operations);
                assert_eq!(
                    state.descriptor[1],
                    u32::try_from(
                        (Mode::NativeQ2 { columns: 128 }.allocation_bytes(128) + weights.len())
                            .next_multiple_of(4096)
                    )
                    .map_err(|_| Error::Contract)?
                );
            }
            session.submit_resident_ffn_chain(
                [&handle; 3],
                &activation,
                selected_residual,
                hadamard,
                &mut output,
            )?;
            assert_eq!(output, [expected_value; 128]);
            assert_eq!(session.report.operations_completed, operations * 2);
            assert_eq!(session.report.operations_submitted, operations * 2);
            assert_eq!(session.report.resident_submissions, 6);
            assert_eq!(session.report.queue_writes_completed, 2);
            assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 2);
            let warm_size = STATE.lock().map_err(|_| Error::Contract)?.descriptor[1];
            assert!(warm_size < expected.size);
            assert!(!session.failed);
            let arena_start = Mode::NativeQ2 { columns: 128 }.allocation_bytes(128);
            assert_eq!(&memory[arena_start..arena_start + weights.len()], weights);
        }
        Ok(())
    }

    unsafe extern "C" fn read_wrong_tensor_count(
        queue: *mut c_void,
        flags: *mut u32,
        capacity: u32,
        count: *mut u32,
        descriptor: *mut QueueBuffer,
        maximum: u32,
        bytes: *mut u32,
        reply: *mut u8,
    ) -> i32 {
        // SAFETY: forwarded directly from the safe session with unchanged exact capacities.
        let result = unsafe {
            read(
                queue, flags, capacity, count, descriptor, maximum, bytes, reply,
            )
        };
        // SAFETY: the session lends a complete 88-byte response; corrupt only its tensor count.
        unsafe { reply.wrapping_add(32).write(18) };
        result
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercise all paired FFN chain packet shapes and terminal failures through the real native submission boundary"
    )]
    fn resident_native_q2_two_ffn_chains_are_one_atomic_correlated_packet() -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let weights = resident_native_q2_weights_32().repeat(4);
        let activation = [1.0_f32; 128];
        let residual = [2.0_f32; 128];
        for (hadamard, add, member_ops, member_tensors) in [
            (None, false, 4_u32, 12_u32),
            (Some(64), false, 5, 14),
            (None, true, 5, 15),
            (Some(64), true, 6, 17),
        ] {
            for case in 0..7 {
                {
                    let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                    state.writes = 0;
                    state.write_error = case == 1;
                    state.stale_reply = case == 2;
                    state.bad_numeric = false;
                    state.bad_member = if case == 3 {
                        Some(usize::try_from(member_ops * 2 - 1).map_err(|_| Error::Contract)?)
                    } else {
                        None
                    };
                }
                let limits = NativeQ2ProjectionLimits::new(128, 128, 24, Duration::from_secs(4))?
                    .with_resident_weights(16_384)?;
                let mut memory = vec![0_u8; limits.allocation_bytes()];
                let pointer = memory.as_mut_ptr().cast::<c_void>();
                let expected = QueueBuffer {
                    fd: 7,
                    size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                    offset: 0,
                    flags: 0x90,
                    pointer,
                };
                let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
                report.queue.poisoned = true;
                let queue_write = WriteCall::Nonblocking(write);
                let mut progress = |_: &Q2ProjectionReport| {};
                let mut session = Session {
                    report: &mut report,
                    queue_write: &queue_write,
                    queue_read: if case == 4 {
                        read_wrong_tensor_count
                    } else {
                        read
                    },
                    queue: null_mut(),
                    memory: pointer,
                    expected,
                    extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                    extra_arena_count: 0,
                    mapper: None,
                    limits: limits.common,
                    mode: Mode::NativeQ2 { columns: 128 },
                    resident_weights: HmxQ2WeightRegistry::new(0)?,
                    native_resident_weights: NativeQ2WeightRegistry::new(
                        limits.resident_weight_bytes(),
                    )?,
                    dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                    arch_profile: crate::HtpArchProfile::v81(),
                    abi_version: crate::HtpAbiVersion::V1GenieX010,
                    work_deadline: Instant::now() + Duration::from_secs(1),
                    progress: &mut progress,
                    failed: false,
                };
                let handle = NativeQ2Submitter::prepare_weights(&mut session, 128, 128, &weights)?
                    .ok_or(Error::Contract)?;
                if case == 5 {
                    session.limits.operations = member_ops * 2 - 1;
                }
                let mut second_activation = activation;
                if case == 6 {
                    second_activation[127] = f32::NAN;
                }
                let mut outputs = [[99.0_f32; 128]; 2];
                let result = session.submit_resident_ffn_chain_multi2(
                    [&handle; 3],
                    [&activation, &second_activation],
                    [add.then_some(residual.as_slice()); 2],
                    hadamard,
                    outputs.each_mut().map(<[f32; 128]>::as_mut_slice),
                );
                let writes = STATE.lock().map_err(|_| Error::Contract)?.writes;
                if case == 0 {
                    result?;
                    assert_eq!(writes, 1);
                    assert_eq!(
                        outputs[0],
                        [7.0 + f32::from(
                            u8::try_from(member_ops - 1).map_err(|_| Error::Contract)?
                        ); 128]
                    );
                    assert_eq!(
                        outputs[1],
                        [7.0 + f32::from(
                            u8::try_from(member_ops * 2 - 1).map_err(|_| Error::Contract)?
                        ); 128]
                    );
                    assert_eq!(session.report.operations_completed, member_ops * 2);
                    assert_eq!(session.report.resident_submissions, 6);
                    assert_eq!(session.report.queue_writes_completed, 1);
                    assert_eq!(
                        STATE.lock().map_err(|_| Error::Contract)?.n_tensors,
                        member_tensors * 2
                    );
                    assert!(!session.failed);
                } else {
                    assert!(result.is_err());
                    assert!(outputs.iter().flatten().all(|value| value.is_nan()));
                    assert_eq!(session.report.operations_completed, 0);
                    assert_eq!(session.report.queue_writes_completed, 0);
                    assert_eq!(writes, u32::from(case < 5));
                    assert!(session.failed);
                    assert_eq!(NativeQ2Submitter::remaining_operations(&session), Some(0));
                    assert!(
                        session
                            .submit_resident_ffn_chain_multi2(
                                [&handle; 3],
                                [&activation; 2],
                                [None; 2],
                                None,
                                outputs.each_mut().map(<[f32; 128]>::as_mut_slice),
                            )
                            .is_err()
                    );
                    assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, writes);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Retain all pre-submit and post-write chain refusals under the real terminal ownership path"
    )]
    fn resident_native_q2_full_ffn_chain_failures_are_terminal_without_replay() -> Result<(), Error>
    {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let weights = resident_native_q2_weights_32().repeat(4);
        for case in 0..12 {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.write_error = case == 0;
                state.stale_reply = case == 1;
                state.bad_numeric = case == 2;
                state.bad_member = None;
            }
            let limits = NativeQ2ProjectionLimits::new(128, 128, 16, Duration::from_secs(4))?
                .with_resident_weights(16_384)?;
            let mut memory = vec![0_u8; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: if case == 3 {
                    read_wrong_tensor_count
                } else {
                    read
                },
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::NativeQ2 { columns: 128 },
                resident_weights: HmxQ2WeightRegistry::new(0)?,
                native_resident_weights: NativeQ2WeightRegistry::new(
                    limits.resident_weight_bytes(),
                )?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: Instant::now() + Duration::from_secs(1),
                progress: &mut progress,
                failed: false,
            };
            let handle = NativeQ2Submitter::prepare_weights(&mut session, 128, 128, &weights)?
                .ok_or(Error::Contract)?;
            let mut foreign = NativeQ2WeightRegistry::new(weights.len())?;
            let foreign = foreign
                .prepare(128, 128, &weights)?
                .ok_or(Error::Contract)?;
            let mismatched =
                NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights[..1152])?
                    .ok_or(Error::Contract)?;
            let down = if case == 4 {
                &foreign
            } else if case == 10 {
                &mismatched
            } else {
                &handle
            };
            if case == 5 {
                session.work_deadline = Instant::now();
            }
            if case == 6 {
                session.limits.operations = 3;
            }
            let mut activation = [1.0_f32; 128];
            if case == 9 {
                activation[127] = f32::INFINITY;
            }
            let residual = [1.0_f32; 128];
            let residual = if case == 7 {
                &residual[..127]
            } else {
                &residual[..]
            };
            let block = if case == 8 { 63 } else { 64 };
            let mut output = [99.0_f32; 128];
            let selected_output = if case == 11 {
                &mut output[..127]
            } else {
                &mut output[..]
            };
            assert!(
                session
                    .submit_resident_ffn_chain(
                        [&handle, &handle, down],
                        &activation,
                        Some(residual),
                        Some(block),
                        selected_output
                    )
                    .is_err()
            );
            assert!(selected_output.iter().all(|value| value.is_nan()));
            assert!(session.failed);
            assert_eq!(session.report.operations_completed, 0);
            assert_eq!(session.report.queue_writes_completed, 0);
            assert_eq!(NativeQ2Submitter::remaining_operations(&session), Some(0));
            assert_eq!(
                session.report.operations_submitted,
                if case < 4 { 6 } else { 0 }
            );
            assert_eq!(
                STATE.lock().map_err(|_| Error::Contract)?.writes,
                u32::from(case < 4)
            );
            assert!(
                session
                    .submit_resident_ffn_chain([&handle; 3], &activation, None, None, &mut output)
                    .is_err()
            );
            assert!(output.iter().all(|value| value.is_nan()));
            assert_eq!(
                STATE.lock().map_err(|_| Error::Contract)?.writes,
                u32::from(case < 4)
            );
            assert_eq!(session.report.queue.queue_stop_result, None);
            assert_eq!(session.report.queue.unmapping_result, None);
            assert!(!session.report.completed_cycle());
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Keep the complete mixed-row fake session, sibling evidence and final-member numeric failure together"
    )]
    fn resident_native_q2_batch2_and_batch3_share_activation_and_validate_mixed_rows()
    -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let weights_32 = resident_native_q2_weights_32();
        let weights_64 = weights_32.repeat(2);
        let activation = [1.0_f32; 128];
        {
            let mut state = STATE.lock().map_err(|_| Error::Contract)?;
            state.writes = 0;
            state.sequence = 0;
            state.batch_operations = 1;
            state.n_bufs = 1;
            state.write_error = false;
            state.stale_reply = false;
            state.bad_numeric = false;
            state.bad_member = None;
        }
        let limits = NativeQ2ProjectionLimits::new(128, 64, 8, Duration::from_secs(4))?
            .with_resident_weights(16_384)?;
        let mut memory = vec![0_u8; limits.allocation_bytes()];
        let pointer = memory.as_mut_ptr().cast::<c_void>();
        let full_size = u32::try_from(memory.len()).map_err(|_| Error::Contract)?;
        let expected = QueueBuffer {
            fd: 7,
            size: full_size,
            offset: 0,
            flags: 0x90,
            pointer,
        };
        let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
        report.queue.poisoned = true;
        let queue_write = WriteCall::Nonblocking(write);
        let mut progress = |_: &Q2ProjectionReport| {};
        let mut session = Session {
            report: &mut report,
            queue_write: &queue_write,
            queue_read: read,
            queue: null_mut(),
            memory: pointer,
            expected,
            extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
            extra_arena_count: 0,
            mapper: None,
            limits: limits.common,
            mode: Mode::NativeQ2 { columns: 128 },
            resident_weights: HmxQ2WeightRegistry::new(0)?,
            native_resident_weights: NativeQ2WeightRegistry::new(limits.resident_weight_bytes())?,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            arch_profile: crate::HtpArchProfile::v81(),
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            work_deadline: Instant::now() + Duration::from_secs(1),
            progress: &mut progress,
            failed: false,
        };
        let h_32 = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights_32)?
            .ok_or(Error::Contract)?;
        let h_64 = NativeQ2Submitter::prepare_weights(&mut session, 128, 64, &weights_64)?
            .ok_or(Error::Contract)?;
        let mut out_a = [99.0_f32; 32];
        let mut out_b = [99.0_f32; 64];
        let destinations = [(out_a.as_ptr(), out_a.len()), (out_b.as_ptr(), out_b.len())];
        NativeQ2Submitter::submit_resident_batch2_validated(
            &mut session,
            [&h_32, &h_64],
            &activation,
            [&mut out_a, &mut out_b],
        )?
        .validate_destinations(destinations)?;
        assert_eq!(out_a, [7.0_f32; 32]);
        assert_eq!(out_b, [8.0_f32; 64]);
        assert_eq!(session.report.operations_completed, 2);
        assert_eq!(session.report.queue_writes_completed, 1);
        assert_eq!(session.report.resident_submissions, 2);

        let mut out_c = [99.0_f32; 32];
        let destinations = [
            (out_b.as_ptr(), out_b.len()),
            (out_a.as_ptr(), out_a.len()),
            (out_c.as_ptr(), out_c.len()),
        ];
        NativeQ2Submitter::submit_resident_batch3_validated(
            &mut session,
            [&h_64, &h_32, &h_32],
            &activation,
            [&mut out_b, &mut out_a, &mut out_c],
        )?
        .validate_destinations(destinations)?;
        assert_eq!(out_b, [7.0_f32; 64]);
        assert_eq!(out_a, [8.0_f32; 32]);
        assert_eq!(out_c, [9.0_f32; 32]);
        assert_eq!(session.report.operations_completed, 5);
        assert_eq!(session.report.queue_writes_completed, 2);
        assert_eq!(session.report.resident_submissions, 5);
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 2);
        STATE.lock().map_err(|_| Error::Contract)?.bad_member = Some(2);
        assert!(
            NativeQ2Submitter::submit_resident_batch3_validated(
                &mut session,
                [&h_64, &h_32, &h_32],
                &activation,
                [&mut out_b, &mut out_a, &mut out_c],
            )
            .is_err()
        );
        assert!(
            out_a
                .iter()
                .chain(&out_b)
                .chain(&out_c)
                .all(|value| value.is_nan())
        );
        assert!(session.failed);
        assert_eq!(session.report.operations_completed, 5);
        assert_eq!(session.report.queue_writes_completed, 2);
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 3);
        Ok(())
    }

    #[test]
    fn resident_native_q2_multi_arena_populates_secondary_buffer_and_batches_across_arenas()
    -> Result<(), Error> {
        resident_native_q2_multi_arena(false)
    }

    #[test]
    fn resident_native_q2_multi_rejects_late_input_before_any_secondary_import() -> Result<(), Error>
    {
        resident_native_q2_multi_arena(true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep unused-arena, import sealing and prepared-view batch lifecycle in the same native session"
    )]
    fn resident_native_q2_multi_arena(reject_late_input: bool) -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let weights_32 = resident_native_q2_weights_32();
        let activation = [1.0_f32; 128];
        {
            let mut state = STATE.lock().map_err(|_| Error::Contract)?;
            state.writes = 0;
            state.sequence = 0;
            state.batch_operations = 1;
            state.n_bufs = 1;
            state.write_error = false;
            state.stale_reply = false;
            state.bad_numeric = false;
            state.bad_member = None;
        }
        let limits = NativeQ2ProjectionLimits::new(128, 32, 6, Duration::from_secs(4))?
            .with_resident_weights(962_887_680)?;
        let mut memory = vec![0_u8; 32_768];
        let mut extra_memory = vec![0_u8; 16_384];
        let pointer = memory.as_mut_ptr().cast::<c_void>();
        let extra_pointer = extra_memory.as_mut_ptr().cast::<c_void>();
        let expected = QueueBuffer {
            fd: 7,
            size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
            offset: 0,
            flags: 0x90,
            pointer,
        };
        let mut extra_arenas = [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS];
        extra_arenas[0] = ExtraWeightArena {
            memory: extra_pointer,
            fd: 9,
            fd_u32: 9,
            allocation_bytes: extra_memory.len(),
            dirty: false,
            dsp_mapped: false,
        };
        let mut registry = NativeQ2WeightRegistry::new(962_887_680)?;
        let primary = registry
            .prepare(128, 32, &weights_32)?
            .ok_or(Error::Contract)?;
        let working_bytes = Mode::NativeQ2 { columns: 128 }.allocation_bytes(32);
        memory[working_bytes..working_bytes + weights_32.len()].copy_from_slice(&weights_32);
        // Advance Arena 0 to full capacity (502,824,960 bytes) so the next prepare_weights lands in Arena 1.
        let _ = registry
            .prepare_validated(5120, 17_408, 502_824_960 - weights_32.len())?
            .ok_or(Error::Contract)?;
        let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
        report.queue.poisoned = true;
        let queue_write = WriteCall::Nonblocking(write);
        let mut progress = |_: &Q2ProjectionReport| {};
        let mut session = Session {
            report: &mut report,
            queue_write: &queue_write,
            queue_read: read,
            queue: null_mut(),
            memory: pointer,
            expected,
            extra_arenas,
            extra_arena_count: 1,
            mapper: None,
            limits: limits.common,
            mode: Mode::NativeQ2 { columns: 128 },
            resident_weights: HmxQ2WeightRegistry::new(0)?,
            native_resident_weights: registry,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            arch_profile: crate::HtpArchProfile::v81(),
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            work_deadline: Instant::now() + Duration::from_secs(1),
            progress: &mut progress,
            failed: false,
        };
        let h_a = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights_32)?
            .ok_or(Error::Contract)?;
        let h_b = session
            .prepare_weights_in_place(128, 32, &mut |destination| {
                assert_eq!(destination.len(), weights_32.len());
                destination.copy_from_slice(&weights_32);
                Ok(())
            })?
            .ok_or(Error::Contract)?;
        assert_eq!(h_a.arena_index(), 1);
        assert_eq!(h_b.arena_index(), 1);
        assert!(session.extra_arenas[0].dirty);
        assert_eq!(&extra_memory[..1152], &weights_32);
        assert_eq!(&extra_memory[1152..2304], &weights_32);
        assert!(extra_memory[2304..].iter().all(|&byte| byte == 0));

        let mut out_a = [99.0_f32; 32];
        let mut out_b = [99.0_f32; 32];
        if reject_late_input {
            let mut invalid_activation = activation;
            invalid_activation[127] = f32::INFINITY;
            assert!(
                session
                    .submit_resident_multi2(
                        [&h_a, &h_b],
                        [&activation, &invalid_activation],
                        [&mut out_a, &mut out_b],
                    )
                    .is_err()
            );
            assert!(session.extra_arenas[0].dirty);
            assert!(!session.extra_arenas[0].dsp_mapped);
            assert!(session.failed);
            assert!(out_a.iter().chain(&out_b).all(|value| value.is_nan()));
            assert_eq!(session.report.operations_submitted, 0);
            assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 0);
            return Ok(());
        }
        // The unrelated primary projection must not import or mark clean an
        // unread secondary arena merely because its host bytes are prepared.
        NativeQ2Submitter::submit_resident(&mut session, &primary, &activation, &mut out_a)?;
        assert_eq!(out_a, [7.0_f32; 32]);
        assert!(session.extra_arenas[0].dirty);
        assert!(!session.extra_arenas[0].dsp_mapped);
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.n_bufs, 1);
        NativeQ2Submitter::submit_resident(&mut session, &h_a, &activation, &mut out_a)?;
        assert_eq!(out_a, [7.0_f32; 32]);
        assert!(!session.extra_arenas[0].dirty);
        assert!(session.extra_arenas[0].dsp_mapped);
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.n_bufs, 2);

        NativeQ2Submitter::submit_resident_batch2(
            &mut session,
            [&h_a, &h_b],
            &activation,
            [&mut out_a, &mut out_b],
        )?;
        assert_eq!(out_a, [7.0_f32; 32]);
        assert_eq!(out_b, [8.0_f32; 32]);
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.n_bufs, 2);
        assert_eq!(session.report.operations_completed, 4);
        assert_eq!(session.report.queue_writes_completed, 3);

        // An imported secondary arena is immutable. A late writer must not
        // publish a new handle whose host bytes have no cache-clean fence.
        let used_before = session.native_resident_weights.used_bytes();
        let prepared_before = session.report.resident_weight_preparations;
        let ranges_before = [
            session.native_resident_weights.range(&h_a)?,
            session.native_resident_weights.range(&h_b)?,
        ];
        assert_eq!(ranges_before, [0..1152, 1152..2304]);
        let snapshot = extra_memory.clone();
        let mut initializer_called = false;
        assert!(
            session
                .prepare_weights_in_place(128, 32, &mut |destination| {
                    initializer_called = true;
                    destination.fill(0xa5);
                    Ok(())
                })
                .is_err()
        );
        assert!(!initializer_called);
        assert_eq!(
            session.report.queue.stage,
            "projection-resident-imported-arena-sealed-pinned"
        );
        assert_eq!(extra_memory, snapshot);
        assert_eq!(session.native_resident_weights.used_bytes(), used_before);
        assert_eq!(session.report.resident_weight_preparations, prepared_before);
        assert_eq!(
            [
                session.native_resident_weights.range(&h_a)?,
                session.native_resident_weights.range(&h_b)?,
            ],
            ranges_before
        );
        assert!(session.failed);
        assert_eq!(NativeQ2Submitter::remaining_operations(&session), Some(0));
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 3);
        assert!(NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights_32).is_err());
        assert_eq!(extra_memory, snapshot);
        assert!(
            NativeQ2Submitter::submit_resident(&mut session, &h_a, &activation, &mut out_a)
                .is_err()
        );
        assert!(out_a.iter().all(|value| value.is_nan()));
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, 3);
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Keep the native packet widths, fused chains and complete packet-cap refusal together"
    )]
    fn resident_native_q2_multi4_executes_four_operations_in_single_queue_write()
    -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let weights_32 = resident_native_q2_weights_32();
        let act0 = [1.0_f32; 128];
        let act1 = [2.0_f32; 128];
        {
            let mut state = STATE.lock().map_err(|_| Error::Contract)?;
            state.writes = 0;
            state.sequence = 0;
            state.batch_operations = 1;
            state.n_bufs = 1;
            state.write_error = false;
            state.stale_reply = false;
            state.bad_numeric = false;
            state.bad_member = None;
        }
        let limits = NativeQ2ProjectionLimits::new(256, 32, 34, Duration::from_secs(4))?
            .with_resident_weights(4096)?;
        let mut memory = vec![0_u8; limits.allocation_bytes()];
        let pointer = memory.as_mut_ptr().cast::<c_void>();
        let expected = QueueBuffer {
            fd: 7,
            size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
            offset: 0,
            flags: 0x90,
            pointer,
        };
        let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
        report.queue.poisoned = true;
        let queue_write = WriteCall::Nonblocking(write);
        let mut progress = |_: &Q2ProjectionReport| {};
        let mut session = Session {
            report: &mut report,
            queue_write: &queue_write,
            queue_read: read,
            queue: null_mut(),
            memory: pointer,
            expected,
            extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
            extra_arena_count: 0,
            mapper: None,
            limits: limits.common,
            mode: Mode::NativeQ2 { columns: 256 },
            resident_weights: HmxQ2WeightRegistry::new(0)?,
            native_resident_weights: NativeQ2WeightRegistry::new(limits.resident_weight_bytes())?,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            arch_profile: crate::HtpArchProfile::v81(),
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            work_deadline: Instant::now() + Duration::from_secs(1),
            progress: &mut progress,
            failed: false,
        };
        let h_a = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights_32)?
            .ok_or(Error::Contract)?;
        let h_b = NativeQ2Submitter::prepare_weights(&mut session, 128, 32, &weights_32)?
            .ok_or(Error::Contract)?;
        let mut out0 = [99.0_f32; 32];
        let mut out1 = [99.0_f32; 32];
        let mut out2 = [99.0_f32; 32];
        let mut out3 = [99.0_f32; 32];
        NativeQ2Submitter::submit_resident_multi4(
            &mut session,
            [&h_a, &h_b, &h_a, &h_b],
            [&act0, &act0, &act1, &act1],
            [&mut out0, &mut out1, &mut out2, &mut out3],
        )?;
        assert_eq!(out0, [7.0_f32; 32]);
        assert_eq!(out1, [8.0_f32; 32]);
        assert_eq!(out2, [9.0_f32; 32]);
        assert_eq!(out3, [10.0_f32; 32]);
        assert_eq!(session.report.operations_completed, 4);
        assert_eq!(session.report.queue_writes_completed, 1);
        assert_eq!(session.report.resident_submissions, 4);

        let mut swiglu0 = [99.0_f32; 32];
        let mut swiglu1 = [99.0_f32; 32];
        NativeQ2Submitter::submit_resident_ffn_swiglu_multi2(
            &mut session,
            &h_a,
            &h_b,
            [&act0, &act1],
            [&mut swiglu0, &mut swiglu1],
        )?;
        // Token 0 GluSwiglu is Op 2 (tensor 8 -> 7.0 + 2.0 = 9.0); Token 1 GluSwiglu is Op 5 (tensor 17 -> 7.0 + 5.0 = 12.0).
        assert_eq!(swiglu0, [9.0_f32; 32]);
        assert_eq!(swiglu1, [12.0_f32; 32]);
        assert_eq!(session.report.operations_completed, 10);
        assert_eq!(session.report.queue_writes_completed, 2);
        assert_eq!(session.report.resident_submissions, 8);
        assert_eq!(
            NativeQ2Submitter::maximum_resident_token_batch(&session),
            10
        );
        let activations = [&act0, &act1, &act0, &act1, &act0, &act1, &act0, &act1];
        let mut outputs = [[99.0_f32; 32]; 8];
        NativeQ2Submitter::submit_resident_multi8(
            &mut session,
            [&h_a; 8],
            activations.map(<[f32; 128]>::as_slice),
            outputs.each_mut().map(<[f32; 32]>::as_mut_slice),
        )?;
        for (member, output) in outputs.iter().enumerate() {
            let step = u8::try_from(member).map_err(|_| Error::Contract)?;
            assert_eq!(*output, [7.0 + f32::from(step); 32]);
        }
        assert_eq!(session.report.operations_completed, 18);
        assert_eq!(session.report.queue_writes_completed, 3);
        let mut six = [[f32::NAN; 32]; 6];
        NativeQ2Submitter::submit_resident_multi6(
            &mut session,
            [&h_a, &h_b, &h_a, &h_b, &h_a, &h_b],
            [&act0, &act0, &act1, &act1, &act0, &act0],
            six.each_mut().map(<[f32; 32]>::as_mut_slice),
        )?;
        let mut ten = [[f32::NAN; 32]; 10];
        NativeQ2Submitter::submit_resident_multi10(
            &mut session,
            [&h_b; 10],
            [&act1; 10],
            ten.each_mut().map(<[f32; 32]>::as_mut_slice),
        )?;
        for packet in [six.as_slice(), ten.as_slice()] {
            for (member, output) in packet.iter().enumerate() {
                let step = u8::try_from(member).map_err(|_| Error::Contract)?;
                assert_eq!(*output, [7.0 + f32::from(step); 32]);
            }
        }
        assert_eq!(session.report.operations_completed, 34);
        assert_eq!(session.report.queue_writes_completed, 5);
        let writes = STATE.lock().map_err(|_| Error::Contract)?.writes;
        assert!(
            NativeQ2Submitter::submit_resident_multi8(
                &mut session,
                [&h_a; 8],
                activations.map(<[f32; 128]>::as_slice),
                outputs.each_mut().map(<[f32; 32]>::as_mut_slice),
            )
            .is_err()
        );
        assert!(outputs.iter().flatten().all(|value| value.is_nan()));
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.writes, writes);
        assert_eq!(session.report.operations_completed, 34);
        assert_eq!(NativeQ2Submitter::maximum_resident_token_batch(&session), 1);
        Ok(())
    }

    #[test]
    fn v73_native_q2_session_reports_arch_73_and_partial_two_arena_registry() -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let limits = NativeQ2ProjectionLimits::new(128, 32, 4, Duration::from_secs(4))?
            .with_resident_weights(962_887_680)?
            .with_partial_secondary_arenas();
        assert!(limits.allows_partial_secondary_arenas());
        let mut memory = vec![0_u8; 32_768];
        let pointer = memory.as_mut_ptr().cast::<c_void>();
        let expected = QueueBuffer {
            fd: 7,
            size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
            offset: 0,
            flags: 0x90,
            pointer,
        };
        let mut partial_caps = [0_usize; NATIVE_Q2_MAX_WEIGHT_ARENAS];
        partial_caps[0] = native_q2::NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES;
        partial_caps[1] = native_q2::NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES;
        let v73 = crate::HtpArchProfile::v73_default();
        assert_eq!(v73.architecture, 73);
        assert_eq!(v73.hvx_workers, 4);
        assert_eq!(v73.vtcm_bytes, 2 * 1024 * 1024);
        let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(73));
        report.queue.poisoned = true;
        let queue_write = WriteCall::Nonblocking(write);
        let mut progress = |_: &Q2ProjectionReport| {};
        let session = Session {
            report: &mut report,
            queue_write: &queue_write,
            queue_read: read,
            queue: null_mut(),
            memory: pointer,
            expected,
            extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
            extra_arena_count: 1,
            mapper: None,
            limits: limits.common,
            mode: Mode::NativeQ2 { columns: 128 },
            arch_profile: v73,
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            resident_weights: HmxQ2WeightRegistry::new(0)?,
            native_resident_weights: NativeQ2WeightRegistry::from_arena_capacities_for_profile(
                partial_caps,
                2,
                v73,
            )?,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            work_deadline: Instant::now() + Duration::from_secs(1),
            progress: &mut progress,
            failed: false,
        };
        assert_eq!(NativeQ2Submitter::htp_architecture(&session), 73);
        assert_eq!(
            NativeQ2Submitter::residency_capacity_bytes(&session),
            native_q2::NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES
                + native_q2::NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES
        );
        Ok(())
    }

    #[test]
    fn resident_native_q2_ffn_chain_lora_validates_scalar_dot_and_latches_bad_lora_out()
    -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let weights = resident_native_q2_weights_32().repeat(4);
        let activation = [1.0_f32; 128];
        let residual = [2.0_f32; 128];
        let lora_a = [0.5_f32; 128];
        for (hadamard, add, operations, tensors) in [
            (None, false, 5_u32, 15_u32),
            (Some(64), false, 6, 17),
            (None, true, 6, 18),
            (Some(64), true, 7, 20),
        ] {
            {
                let mut state = STATE.lock().map_err(|_| Error::Contract)?;
                state.writes = 0;
                state.write_error = false;
                state.stale_reply = false;
                state.bad_numeric = false;
                state.bad_member = None;
            }
            let limits = NativeQ2ProjectionLimits::new(128, 128, 16, Duration::from_secs(4))?
                .with_resident_weights(16_384)?;
            let mut memory = vec![0_u8; limits.allocation_bytes()];
            let pointer = memory.as_mut_ptr().cast::<c_void>();
            let expected = QueueBuffer {
                fd: 7,
                size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
                offset: 0,
                flags: 0x90,
                pointer,
            };
            let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
            report.queue.poisoned = true;
            let queue_write = WriteCall::Nonblocking(write);
            let mut progress = |_: &Q2ProjectionReport| {};
            let mut session = Session {
                report: &mut report,
                queue_write: &queue_write,
                queue_read: read,
                queue: null_mut(),
                memory: pointer,
                expected,
                extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
                extra_arena_count: 0,
                mapper: None,
                limits: limits.common,
                mode: Mode::NativeQ2 { columns: 128 },
                resident_weights: HmxQ2WeightRegistry::new(0)?,
                native_resident_weights: NativeQ2WeightRegistry::new(
                    limits.resident_weight_bytes(),
                )?,
                dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
                arch_profile: crate::HtpArchProfile::v81(),
                abi_version: crate::HtpAbiVersion::V1GenieX010,
                work_deadline: Instant::now() + Duration::from_secs(1),
                progress: &mut progress,
                failed: false,
            };
            assert!(NativeQ2Submitter::supports_ffn_chain_lora(&session));
            let handle = NativeQ2Submitter::prepare_weights(&mut session, 128, 128, &weights)?
                .ok_or(Error::Contract)?;
            let mut output = [99.0_f32; 128];
            let dot = NativeQ2Submitter::submit_resident_ffn_chain_lora(
                &mut session,
                [&handle; 3],
                &activation,
                add.then_some(residual.as_slice()),
                hadamard,
                &lora_a,
                &mut output,
            )?;
            // Op 3 is the LoRA F32 MUL_MAT -> mock writes 7.0 + 3 = 10.0 into lora_out.
            assert_eq!(dot, 10.0);
            let expected_value =
                7.0 + f32::from(u8::try_from(operations - 1).map_err(|_| Error::Contract)?);
            assert_eq!(output, [expected_value; 128]);
            assert_eq!(session.report.operations_completed, operations);
            assert_eq!(session.report.resident_submissions, 3);
            {
                let state = STATE.lock().map_err(|_| Error::Contract)?;
                assert_eq!(state.n_tensors, tensors);
                assert_eq!(state.batch_operations, operations);
            }

            // Poisoning Op 3 (lora_out) with NaN must reject and clear output to NaN.
            STATE.lock().map_err(|_| Error::Contract)?.bad_member = Some(3);
            assert!(
                NativeQ2Submitter::submit_resident_ffn_chain_lora(
                    &mut session,
                    [&handle; 3],
                    &activation,
                    add.then_some(residual.as_slice()),
                    hadamard,
                    &lora_a,
                    &mut output,
                )
                .is_err()
            );
            assert!(output.iter().all(|v| v.is_nan()));
            assert!(session.failed);
            assert!(!NativeQ2Submitter::supports_ffn_chain_lora(&session));
        }
        Ok(())
    }

    #[test]
    fn session_unwind_latch_marks_failed_on_panic_and_preserves_false_when_disarmed() {
        let mut failed_ok = false;
        {
            let mut latch = SessionUnwindLatch {
                failed: &mut failed_ok,
                disarmed: false,
            };
            latch.disarmed = true;
        }
        assert!(!failed_ok);

        let mut failed_unwind = false;
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _latch = SessionUnwindLatch {
                failed: &mut failed_unwind,
                disarmed: false,
            };
            let trigger = std::hint::black_box(true);
            assert!(!trigger, "simulated callback unwind");
        }));
        assert!(caught.is_err());
        assert!(failed_unwind);
    }

    static ROLLBACK_LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

    fn push_rollback_event(event: &'static str) {
        if let Ok(mut log) = ROLLBACK_LOG.lock() {
            log.push(event);
        }
    }

    unsafe extern "C" fn rollback_mock_open(_: *const std::ffi::c_char, _: *mut u64) -> i32 {
        0
    }
    unsafe extern "C" fn rollback_mock_close(_: u64) -> i32 {
        push_rollback_event("close");
        0
    }
    unsafe extern "C" fn rollback_mock_invoke(_: u64, _: u32, _: *mut RemoteBuffer) -> i32 {
        push_rollback_event("stop");
        0
    }
    unsafe extern "C" fn rollback_mock_alloc(_: i32, _: u32, _: i32) -> *mut c_void {
        null_mut()
    }
    unsafe extern "C" fn rollback_mock_free(ptr: *mut c_void) {
        match ptr.addr() {
            0x1000 => push_rollback_event("free-primary"),
            0x2000 => push_rollback_event("free-extra0"),
            0x3000 => push_rollback_event("free-extra1"),
            _ => {}
        }
    }
    unsafe extern "C" fn rollback_mock_to_fd(_: *mut c_void) -> i32 {
        0
    }
    unsafe extern "C" fn rollback_mock_map(
        _: i32,
        _: i32,
        _: *mut c_void,
        _: i32,
        _: usize,
        _: i32,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn rollback_mock_unmap(_: i32, _: i32, ptr: *mut c_void, _: usize) -> i32 {
        match ptr.addr() {
            0x1000 => push_rollback_event("unmap-primary"),
            0x2000 => push_rollback_event("unmap-extra0"),
            0x3000 => push_rollback_event("unmap-extra1"),
            _ => {}
        }
        0
    }
    unsafe extern "C" fn rollback_mock_qcreate(
        _: i32,
        _: u32,
        _: u32,
        _: u32,
        _: super::super::Callback,
        _: super::super::Callback,
        _: *mut c_void,
        _: *mut *mut c_void,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn rollback_mock_qexport(_: *mut c_void, _: *mut u64) -> i32 {
        0
    }
    unsafe extern "C" fn rollback_mock_qclose(_: *mut c_void) -> i32 {
        push_rollback_event("qclose");
        0
    }

    #[test]
    fn open_rollback_guard_unwinds_acquired_resources_in_reverse_order() -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        ROLLBACK_LOG.lock().map_err(|_| Error::Contract)?.clear();
        let calls = super::super::Calls {
            open: rollback_mock_open,
            close: rollback_mock_close,
            invoke: rollback_mock_invoke,
            alloc: rollback_mock_alloc,
            free: rollback_mock_free,
            to_fd: rollback_mock_to_fd,
            map: rollback_mock_map,
            unmap: rollback_mock_unmap,
            queue_create: rollback_mock_qcreate,
            queue_export: rollback_mock_qexport,
            queue_close: rollback_mock_qclose,
            queue_write: WriteCall::Nonblocking(write),
            queue_read: read,
        };
        {
            let mut guard = NativeQ2OpenRollback::new(42, 3, calls);
            guard.primary = Some((std::ptr::without_provenance_mut(0x1000), 10, 4096));
            guard.extra_arenas[0] = ExtraWeightArena {
                memory: std::ptr::without_provenance_mut(0x2000),
                fd: 11,
                fd_u32: 11,
                allocation_bytes: 4096,
                dirty: false,
                dsp_mapped: false,
            };
            guard.extra_arenas[1] = ExtraWeightArena {
                memory: std::ptr::without_provenance_mut(0x3000),
                fd: 12,
                fd_u32: 12,
                allocation_bytes: 4096,
                dirty: false,
                dsp_mapped: false,
            };
            guard.extra_arena_count = 2;
            guard.queue = std::ptr::without_provenance_mut(0x4000);
            guard.cdsp_started = true;
        }
        let observed = ROLLBACK_LOG.lock().map_err(|_| Error::Contract)?.clone();
        assert_eq!(
            observed,
            vec![
                "stop",
                "qclose",
                "unmap-extra1",
                "unmap-extra0",
                "unmap-primary",
                "close",
                "free-extra1",
                "free-extra0",
                "free-primary",
            ]
        );
        Ok(())
    }

    static MAP_RETRY_ATTEMPTS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    unsafe extern "C" fn mock_flaky_map(
        _domain: i32,
        _fd: i32,
        _mem: *mut c_void,
        _off: i32,
        _bytes: usize,
        _flags: i32,
    ) -> i32 {
        let count = MAP_RETRY_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
        if count < 2 { -5 } else { 0 }
    }

    #[test]
    fn map_with_retry_retries_bounded_transient_failures_and_respects_zero_budget() {
        MAP_RETRY_ATTEMPTS.store(0, Ordering::Relaxed);
        assert_eq!(
            map_with_retry(mock_flaky_map, 3, 1, null_mut(), 4096, 0),
            -5
        );
        assert_eq!(MAP_RETRY_ATTEMPTS.load(Ordering::Relaxed), 1);

        MAP_RETRY_ATTEMPTS.store(0, Ordering::Relaxed);
        assert_eq!(map_with_retry(mock_flaky_map, 3, 1, null_mut(), 4096, 2), 0);
        assert_eq!(MAP_RETRY_ATTEMPTS.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn register_and_push_rollback_unmaps_and_frees_on_stack_failure() -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        let make_calls = || super::super::Calls {
            open: rollback_mock_open,
            close: rollback_mock_close,
            invoke: rollback_mock_invoke,
            alloc: rollback_mock_alloc,
            free: rollback_mock_free,
            to_fd: rollback_mock_to_fd,
            map: rollback_mock_map,
            unmap: rollback_mock_unmap,
            queue_create: rollback_mock_qcreate,
            queue_export: rollback_mock_qexport,
            queue_close: rollback_mock_qclose,
            queue_write: WriteCall::Nonblocking(write),
            queue_read: read,
        };

        // Primary push failure (non-page-multiple extent) must still unmap and free primary via rollback.
        ROLLBACK_LOG.lock().map_err(|_| Error::Contract)?.clear();
        {
            let mut guard = NativeQ2OpenRollback::new(42, 3, make_calls());
            let mut stack = MappedArenaStack::new();
            assert!(
                register_primary_and_push(
                    &mut guard,
                    &mut stack,
                    std::ptr::without_provenance_mut(0x1000),
                    10,
                    4097,
                )
                .is_err()
            );
            assert!(guard.primary.is_some());
        }
        let log_primary = ROLLBACK_LOG.lock().map_err(|_| Error::Contract)?.clone();
        assert_eq!(log_primary, vec!["unmap-primary", "close", "free-primary"]);

        // Secondary push failure (overlapping extent 0x2000..0x3000 inside 0x1000..0x3000) must unmap and free both.
        ROLLBACK_LOG.lock().map_err(|_| Error::Contract)?.clear();
        {
            let mut guard = NativeQ2OpenRollback::new(42, 3, make_calls());
            let mut stack = MappedArenaStack::new();
            register_primary_and_push(
                &mut guard,
                &mut stack,
                std::ptr::without_provenance_mut(0x1000),
                10,
                8192,
            )?;
            assert!(
                register_extra_and_push(
                    &mut guard,
                    &mut stack,
                    0,
                    ExtraWeightArena {
                        memory: std::ptr::without_provenance_mut(0x2000),
                        fd: 11,
                        fd_u32: 11,
                        allocation_bytes: 4096,
                        dirty: false,
                        dsp_mapped: false,
                    },
                )
                .is_err()
            );
            assert_eq!(guard.extra_arena_count, 1);
        }
        let log_extra = ROLLBACK_LOG.lock().map_err(|_| Error::Contract)?.clone();
        assert_eq!(
            log_extra,
            vec![
                "unmap-extra0",
                "unmap-primary",
                "close",
                "free-extra0",
                "free-primary",
            ]
        );
        Ok(())
    }

    #[test]
    fn resident_native_q2_full_ffn_chain_multi_lora_forwards_and_validates() -> Result<(), Error> {
        let _serial = SERIAL.lock().map_err(|_| Error::Contract)?;
        {
            let mut state = STATE.lock().map_err(|_| Error::Contract)?;
            state.writes = 0;
            state.write_error = false;
            state.stale_reply = false;
            state.bad_numeric = false;
            state.bad_member = None;
        }
        let weights = resident_native_q2_weights_32().repeat(4);
        let limits = NativeQ2ProjectionLimits::new(128, 128, 32, Duration::from_secs(4))?
            .with_resident_weights(16_384)?;
        let mut memory = vec![0_u8; limits.allocation_bytes()];
        let pointer = memory.as_mut_ptr().cast::<c_void>();
        let expected = QueueBuffer {
            fd: 7,
            size: u32::try_from(memory.len()).map_err(|_| Error::Contract)?,
            offset: 0,
            flags: 0x90,
            pointer,
        };
        let mut report = Q2ProjectionReport::new(SessionPreparationReport::new(0x81));
        report.queue.poisoned = true;
        let queue_write = WriteCall::Nonblocking(write);
        let mut progress = |_: &Q2ProjectionReport| {};
        let mut session = Session {
            report: &mut report,
            queue_write: &queue_write,
            queue_read: read,
            queue: null_mut(),
            memory: pointer,
            expected,
            extra_arenas: [ExtraWeightArena::empty(); MAX_EXTRA_WEIGHT_ARENAS],
            extra_arena_count: 0,
            mapper: None,
            limits: limits.common,
            mode: Mode::NativeQ2 { columns: 128 },
            resident_weights: HmxQ2WeightRegistry::new(0)?,
            native_resident_weights: NativeQ2WeightRegistry::new(limits.resident_weight_bytes())?,
            dirty_resident_weights: false,
            lora_a_stage: native_q2::LoraAStageCache::empty(),
            arch_profile: crate::HtpArchProfile::v81(),
            abi_version: crate::HtpAbiVersion::V1GenieX010,
            work_deadline: Instant::now() + Duration::from_secs(1),
            progress: &mut progress,
            failed: false,
        };
        assert!(session.supports_ffn_chain_multi_lora(1));
        assert!(session.supports_ffn_chain_multi_lora(native_q2::NATIVE_Q2_MAX_FFN_LORA_RANK));
        assert!(!session.supports_ffn_chain_multi_lora(0));
        assert!(
            !session.supports_ffn_chain_multi_lora(native_q2::NATIVE_Q2_MAX_FFN_LORA_RANK + 1)
        );
        let handle = NativeQ2Submitter::prepare_weights(&mut session, 128, 128, &weights)?
            .ok_or(Error::Contract)?;
        let activation = [1.0_f32; 128];
        let residual = [2.0_f32; 128];
        let lora_row = [0.25_f32; 128];
        let lora_rows = [&lora_row[..]; 4];
        let mut dots = [99.0_f32; 4];
        let mut output = [99.0_f32; 128];
        session.submit_resident_ffn_chain_multi_lora(
            [&handle; 3],
            &activation,
            Some(&residual),
            Some(64),
            &lora_rows,
            &mut dots,
            &mut output,
        )?;
        assert_eq!(session.report.operations_completed, 7);
        assert_eq!(session.report.queue_writes_completed, 1);
        assert!(output.iter().all(|v| v.is_finite()));
        assert!(dots.iter().all(|v| v.is_finite()));
        assert_eq!(STATE.lock().map_err(|_| Error::Contract)?.n_tensors, 20);
        assert_eq!(
            STATE.lock().map_err(|_| Error::Contract)?.batch_operations,
            7
        );
        Ok(())
    }
}
