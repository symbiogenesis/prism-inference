//! Joined tile-row scheduling with cancellation retained on the calling thread.

use super::RowParallelism;
use crate::{Result, invalid};

#[cfg(feature = "parallel-rows")]
use super::{
    DECODE_CHUNK_WORK_FACTOR, MAX_ROW_WORKERS, PREFILL_CHUNK_WORK_FACTOR,
    aligned_chunk_rows_with_factor,
};

#[cfg(feature = "parallel-rows")]
const PREFILL_ROW_ALIGN: usize = 16;

#[cfg(feature = "parallel-rows")]
const fn tile_chunk_rows<const BATCHED: bool>(rows: usize, workers: usize, tokens: usize) -> usize {
    let work_factor = if tokens >= 8 {
        PREFILL_CHUNK_WORK_FACTOR
    } else {
        DECODE_CHUNK_WORK_FACTOR
    };
    let chunk = aligned_chunk_rows_with_factor(rows, workers, PREFILL_ROW_ALIGN, work_factor);
    // With fewer than 16 rows per worker the general scheduler divides
    // complete SIMD tiles into small tails. Keep the native 16-row (or 8-row)
    // route reachable and let the pool use only as many workers as there are tiles.
    if BATCHED && rows >= PREFILL_ROW_ALIGN && chunk < PREFILL_ROW_ALIGN {
        PREFILL_ROW_ALIGN
    } else if BATCHED && rows >= 8 && chunk < 8 {
        8
    } else {
        chunk
    }
}

#[cfg(feature = "parallel-rows")]
struct Task<'a, const TOKENS: usize> {
    outputs: [&'a mut [f32]; TOKENS],
    error: Option<crate::Error>,
    decoded_blocks: u64,
}

#[cfg(feature = "parallel-rows")]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared bounded stack tile-chunk dispatcher for single-row and 8/4/1-row tile kernels."
)]
fn dispatch_tile_chunks<const TOKENS: usize, const BATCHED: bool>(
    pool: &bonsai_native_hash::row_pool::NativeRowPool,
    workers: usize,
    rows: usize,
    row_bytes: usize,
    outputs: &mut [Vec<f32>],
    decoded_blocks: &mut u64,
    check: &dyn Fn() -> Result<()>,
    run_task: impl Fn(usize, &mut Task<'_, TOKENS>, &std::sync::atomic::AtomicBool) + Sync,
) -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let task_rows = tile_chunk_rows::<BATCHED>(rows, workers, outputs.len());
    let task_count = rows.div_ceil(task_rows);
    // At most 72 * 64 mutable slice descriptors and one error/count per chunk,
    // all stack-scoped for dynamic work-stealing across Prime/Performance cores.
    // Existing output capacities were reserved fallibly by the caller; no second
    // matrix or result transpose exists.
    let mut tasks: [Task<'_, TOKENS>; PREFILL_CHUNK_WORK_FACTOR * MAX_ROW_WORKERS] =
        std::array::from_fn(|_| Task::default());
    for (token, output) in outputs.iter_mut().enumerate() {
        output.resize(rows, 0.0);
        for (task, chunk) in tasks[..task_count]
            .iter_mut()
            .zip(output.chunks_mut(task_rows))
        {
            task.outputs[token] = chunk;
        }
    }
    let cancelled = AtomicBool::new(false);
    let mut cancellation = None;
    pool.dispatch_mut_with_max_workers_and_wait(
        &mut tasks[..task_count],
        workers,
        |index, task| {
            run_task(index * task_rows * row_bytes, task, &cancelled);
        },
        || {
            if cancellation.is_none()
                && let Err(error) = check()
            {
                cancellation = Some(error);
                cancelled.store(true, Ordering::Release);
            }
        },
    );
    for task in &tasks[..task_count] {
        *decoded_blocks = decoded_blocks.saturating_add(task.decoded_blocks);
    }
    // Every row task has joined. Ordered task slots retain the earliest
    // failing row chunk independently of completion order.
    if let Some(error) = cancellation {
        return Err(error);
    }
    if let Some(error) = tasks[..task_count]
        .iter_mut()
        .find_map(|task| task.error.take())
    {
        return Err(error);
    }
    check()
}

#[cfg(feature = "parallel-rows")]
impl<const TOKENS: usize> Default for Task<'_, TOKENS> {
    fn default() -> Self {
        Self {
            outputs: std::array::from_fn(|_| -> &mut [f32] { &mut [] }),
            error: None,
            decoded_blocks: 0,
        }
    }
}

#[cfg(feature = "parallel-rows")]
impl<const TOKENS: usize> Task<'_, TOKENS> {
    // The caller validated this token extent before installing disjoint
    // outputs. Inactive slots are empty sentinels, never result destinations.
    fn fill_single_rows(
        &mut self,
        bytes: &[u8],
        row_bytes: usize,
        tokens: usize,
        start_row: usize,
        cancelled: &std::sync::atomic::AtomicBool,
        dot: &(impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + ?Sized),
    ) -> bool {
        let outputs = &mut self.outputs[..tokens];
        for (offset, single) in bytes.chunks_exact(row_bytes).enumerate() {
            if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                return false;
            }
            match dot(single, &mut self.decoded_blocks) {
                Ok(values) => {
                    for (output, value) in outputs.iter_mut().zip(values) {
                        output[start_row + offset] = value;
                    }
                }
                Err(error) => {
                    self.error = Some(error);
                    return false;
                }
            }
        }
        true
    }

    fn store_rows<const ROWS: usize>(
        &mut self,
        tokens: usize,
        row: usize,
        values: &[[f32; TOKENS]; ROWS],
    ) {
        for (token, output) in self.outputs[..tokens].iter_mut().enumerate() {
            let group: [f32; ROWS] = std::array::from_fn(|r| values[r][token]);
            output[row..row + ROWS].copy_from_slice(&group);
        }
    }
}

#[cfg(feature = "parallel-rows")]
#[expect(
    clippy::too_many_arguments,
    reason = "Share checked token and row extents with the three typed row kernels."
)]
fn fill_tile_task<const TOKENS: usize>(
    task: &mut Task<'_, TOKENS>,
    bytes: &[u8],
    row_bytes: usize,
    tokens: usize,
    cancelled: &std::sync::atomic::AtomicBool,
    dot_eight: &(impl Fn([&[u8]; 8], &mut u64) -> Result<[[f32; TOKENS]; 8]> + Sync + ?Sized),
    dot_four: &(impl Fn([&[u8]; 4], &mut u64) -> Result<[[f32; TOKENS]; 4]> + Sync + ?Sized),
    dot: &(impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + Sync + ?Sized),
) {
    use std::sync::atomic::Ordering;

    let mut row = 0;
    let mut chunks8 = bytes.chunks_exact(row_bytes * 8);
    for chunk in chunks8.by_ref() {
        if cancelled.load(Ordering::Acquire) {
            return;
        }
        let rows8 = std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
        let before_blocks = task.decoded_blocks;
        if let Ok(out8) = dot_eight(rows8, &mut task.decoded_blocks) {
            task.store_rows(tokens, row, &out8);
        } else {
            // Replay in row order to recover the first error and count only
            // completed single rows, including after a failed SIMD attempt.
            task.decoded_blocks = before_blocks;
            if !task.fill_single_rows(chunk, row_bytes, tokens, row, cancelled, dot) {
                return;
            }
        }
        row += 8;
    }
    let mut chunks4 = chunks8.remainder().chunks_exact(row_bytes * 4);
    if let Some(chunk) = chunks4.next() {
        if cancelled.load(Ordering::Acquire) {
            return;
        }
        let rows4 = std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
        let before_blocks = task.decoded_blocks;
        if let Ok(out4) = dot_four(rows4, &mut task.decoded_blocks) {
            task.store_rows(tokens, row, &out4);
        } else {
            task.decoded_blocks = before_blocks;
            if !task.fill_single_rows(chunk, row_bytes, tokens, row, cancelled, dot) {
                return;
            }
        }
        row += 4;
    }
    if !chunks4.remainder().is_empty() {
        task.fill_single_rows(chunks4.remainder(), row_bytes, tokens, row, cancelled, dot);
    }
}

#[cfg(feature = "parallel-rows")]
#[expect(
    clippy::too_many_arguments,
    reason = "Share checked token and row extents across 16/8/4/1-row prefill tile kernels."
)]
fn fill_tile_task_16<const TOKENS: usize>(
    task: &mut Task<'_, TOKENS>,
    bytes: &[u8],
    row_bytes: usize,
    tokens: usize,
    cancelled: &std::sync::atomic::AtomicBool,
    dot_sixteen: &(impl Fn([&[u8]; 16], &mut u64) -> Result<[[f32; TOKENS]; 16]> + Sync + ?Sized),
    dot_eight: &(impl Fn([&[u8]; 8], &mut u64) -> Result<[[f32; TOKENS]; 8]> + Sync + ?Sized),
    dot_four: &(impl Fn([&[u8]; 4], &mut u64) -> Result<[[f32; TOKENS]; 4]> + Sync + ?Sized),
    dot: &(impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + Sync + ?Sized),
) {
    use std::sync::atomic::Ordering;

    let mut row = 0;
    let mut chunks16 = bytes.chunks_exact(row_bytes * 16);
    for chunk in chunks16.by_ref() {
        if cancelled.load(Ordering::Acquire) {
            return;
        }
        let rows16 = std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
        let before_blocks = task.decoded_blocks;
        if let Ok(out16) = dot_sixteen(rows16, &mut task.decoded_blocks) {
            task.store_rows(tokens, row, &out16);
        } else {
            task.decoded_blocks = before_blocks;
            if !task.fill_single_rows(chunk, row_bytes, tokens, row, cancelled, dot) {
                return;
            }
        }
        row += 16;
    }
    let rest = chunks16.remainder();
    if rest.is_empty() {
        return;
    }
    let mut chunks8 = rest.chunks_exact(row_bytes * 8);
    if let Some(chunk) = chunks8.next() {
        if cancelled.load(Ordering::Acquire) {
            return;
        }
        let rows8 = std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
        let before_blocks = task.decoded_blocks;
        if let Ok(out8) = dot_eight(rows8, &mut task.decoded_blocks) {
            task.store_rows(tokens, row, &out8);
        } else {
            task.decoded_blocks = before_blocks;
            if !task.fill_single_rows(chunk, row_bytes, tokens, row, cancelled, dot) {
                return;
            }
        }
        row += 8;
    }
    let mut chunks4 = chunks8.remainder().chunks_exact(row_bytes * 4);
    if let Some(chunk) = chunks4.next() {
        if cancelled.load(Ordering::Acquire) {
            return;
        }
        let rows4 = std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
        let before_blocks = task.decoded_blocks;
        if let Ok(out4) = dot_four(rows4, &mut task.decoded_blocks) {
            task.store_rows(tokens, row, &out4);
        } else {
            task.decoded_blocks = before_blocks;
            if !task.fill_single_rows(chunk, row_bytes, tokens, row, cancelled, dot) {
                return;
            }
        }
        row += 4;
    }
    if !chunks4.remainder().is_empty() {
        task.fill_single_rows(chunks4.remainder(), row_bytes, tokens, row, cancelled, dot);
    }
}

#[path = "parallel_tile_siblings.rs"]
mod siblings;

impl RowParallelism {
    /// Fill disjoint token-major row slices without duplicating weight decoding.
    /// The callback stays on its calling thread and needs neither `Send` nor `Sync`.
    pub(in crate::kernels) fn fill_tile<const TOKENS: usize>(
        &self,
        data: &[u8],
        row_bytes: usize,
        outputs: &mut [Vec<f32>],
        decoded_blocks: &mut u64,
        check: &(impl Fn() -> Result<()> + ?Sized),
        dot: impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + Sync,
    ) -> Result<()> {
        let erased = || check();
        let check: &dyn Fn() -> Result<()> = &erased;
        if outputs.is_empty()
            || outputs.len() > TOKENS
            || row_bytes == 0
            || !data.len().is_multiple_of(row_bytes)
        {
            return Err(invalid("invalid tile row geometry"));
        }
        let rows = data.len() / row_bytes;
        #[cfg(not(feature = "parallel-rows"))]
        if self.uses_pool(rows) {
            return Err(invalid("multiple row workers require parallel-rows"));
        }
        #[cfg(feature = "parallel-rows")]
        if let Some(pool) = &self.pool
            && self.uses_pool(rows)
        {
            let tokens = outputs.len();
            return dispatch_tile_chunks::<TOKENS, false>(
                pool,
                self.workers(),
                rows,
                row_bytes,
                outputs,
                decoded_blocks,
                check,
                |start, task, cancelled| {
                    let bytes = &data[start..start + task.outputs[0].len() * row_bytes];
                    task.fill_single_rows(bytes, row_bytes, tokens, 0, cancelled, &dot);
                },
            );
        }
        for row in data.chunks_exact(row_bytes) {
            check()?;
            let values = dot(row, decoded_blocks)?;
            for (output, value) in outputs.iter_mut().zip(values) {
                output.push(value);
            }
        }
        check()
    }

    /// Release-bundle control entry point for [`RowParallelism`] tile dispatch.
    ///
    /// # Errors
    /// Returns any geometry, feature, cancellation, or row callback error from tile execution.
    #[doc(hidden)]
    pub fn fill_tile_for_control<const TOKENS: usize>(
        &self,
        data: &[u8],
        row_bytes: usize,
        outputs: &mut [Vec<f32>],
        decoded_blocks: &mut u64,
        check: &(impl Fn() -> Result<()> + ?Sized),
        dot: impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + Sync,
    ) -> Result<()> {
        self.fill_tile(data, row_bytes, outputs, decoded_blocks, check, dot)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Keep scoped borrows, eight/four-row batching, joined cancellation and bounded stack task storage together."
    )]
    pub(in crate::kernels) fn fill_tile_four_rows<const TOKENS: usize>(
        &self,
        data: &[u8],
        row_bytes: usize,
        outputs: &mut [Vec<f32>],
        decoded_blocks: &mut u64,
        check: &(impl Fn() -> Result<()> + ?Sized),
        dot_eight: impl Fn([&[u8]; 8], &mut u64) -> Result<[[f32; TOKENS]; 8]> + Sync,
        dot_four: impl Fn([&[u8]; 4], &mut u64) -> Result<[[f32; TOKENS]; 4]> + Sync,
        dot: impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + Sync,
    ) -> Result<()> {
        let erased = || check();
        let check: &dyn Fn() -> Result<()> = &erased;
        if outputs.is_empty()
            || outputs.len() > TOKENS
            || row_bytes == 0
            || !data.len().is_multiple_of(row_bytes)
        {
            return Err(invalid("invalid tile row geometry"));
        }
        let rows = data.len() / row_bytes;
        #[cfg(not(feature = "parallel-rows"))]
        if self.uses_pool(rows) {
            return Err(invalid("multiple row workers require parallel-rows"));
        }
        #[cfg(feature = "parallel-rows")]
        if let Some(pool) = &self.pool
            && self.uses_pool(rows)
        {
            let tokens = outputs.len();
            return dispatch_tile_chunks::<TOKENS, true>(
                pool,
                self.workers(),
                rows,
                row_bytes,
                outputs,
                decoded_blocks,
                check,
                |start, task, cancelled| {
                    let bytes = &data[start..start + task.outputs[0].len() * row_bytes];
                    fill_tile_task(
                        task, bytes, row_bytes, tokens, cancelled, &dot_eight, &dot_four, &dot,
                    );
                },
            );
        }
        // The parallel dispatcher overwrites the resized outputs by row index,
        // so only the serial append path needs to discard their previous lengths.
        for output in outputs.iter_mut() {
            output.clear();
        }
        let mut chunks8 = data.chunks_exact(row_bytes * 8);
        for chunk in chunks8.by_ref() {
            let rows8: [&[u8]; 8] =
                std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
            let before_blocks = *decoded_blocks;
            for completed in 0..8 {
                if let Err(error) = check() {
                    for single in &rows8[..completed] {
                        let values = dot(single, decoded_blocks)?;
                        for (output, value) in outputs.iter_mut().zip(values) {
                            output.push(value);
                        }
                    }
                    return Err(error);
                }
            }
            if let Ok(out8) = dot_eight(rows8, decoded_blocks) {
                for (tok, output) in outputs.iter_mut().enumerate() {
                    output.extend_from_slice(&[
                        out8[0][tok],
                        out8[1][tok],
                        out8[2][tok],
                        out8[3][tok],
                        out8[4][tok],
                        out8[5][tok],
                        out8[6][tok],
                        out8[7][tok],
                    ]);
                }
            } else {
                *decoded_blocks = before_blocks;
                for single in rows8 {
                    let values = dot(single, decoded_blocks)?;
                    for (output, value) in outputs.iter_mut().zip(values) {
                        output.push(value);
                    }
                }
            }
        }
        let mut chunks4 = chunks8.remainder().chunks_exact(row_bytes * 4);
        for chunk in chunks4.by_ref() {
            let r0 = &chunk[..row_bytes];
            let r1 = &chunk[row_bytes..row_bytes * 2];
            let r2 = &chunk[row_bytes * 2..row_bytes * 3];
            let r3 = &chunk[row_bytes * 3..];
            let before_blocks = *decoded_blocks;
            for completed in 0..4 {
                if let Err(error) = check() {
                    for single in &[r0, r1, r2, r3][..completed] {
                        let values = dot(single, decoded_blocks)?;
                        for (output, value) in outputs.iter_mut().zip(values) {
                            output.push(value);
                        }
                    }
                    return Err(error);
                }
            }
            if let Ok(rows4) = dot_four([r0, r1, r2, r3], decoded_blocks) {
                for (tok, output) in outputs.iter_mut().enumerate() {
                    output.extend_from_slice(&[
                        rows4[0][tok],
                        rows4[1][tok],
                        rows4[2][tok],
                        rows4[3][tok],
                    ]);
                }
            } else {
                *decoded_blocks = before_blocks;
                for single in [r0, r1, r2, r3] {
                    let values = dot(single, decoded_blocks)?;
                    for (output, value) in outputs.iter_mut().zip(values) {
                        output.push(value);
                    }
                }
            }
        }
        for row in chunks4.remainder().chunks_exact(row_bytes) {
            check()?;
            let values = dot(row, decoded_blocks)?;
            for (output, value) in outputs.iter_mut().zip(values) {
                output.push(value);
            }
        }
        check()
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Keep 16-row prefill tile batching, 8/4/1 tails, joined cancellation, and row-order replay together."
    )]
    #[cfg_attr(
        not(all(test, feature = "parallel-rows")),
        expect(
            dead_code,
            reason = "Ready for 16-row prefill dispatchers outside this module's owned files."
        )
    )]
    pub(in crate::kernels) fn fill_tile_sixteen_rows<const TOKENS: usize>(
        &self,
        data: &[u8],
        row_bytes: usize,
        outputs: &mut [Vec<f32>],
        decoded_blocks: &mut u64,
        check: &(impl Fn() -> Result<()> + ?Sized),
        dot_sixteen: impl Fn([&[u8]; 16], &mut u64) -> Result<[[f32; TOKENS]; 16]> + Sync,
        dot_eight: impl Fn([&[u8]; 8], &mut u64) -> Result<[[f32; TOKENS]; 8]> + Sync,
        dot_four: impl Fn([&[u8]; 4], &mut u64) -> Result<[[f32; TOKENS]; 4]> + Sync,
        dot: impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + Sync,
    ) -> Result<()> {
        let erased = || check();
        let check: &dyn Fn() -> Result<()> = &erased;
        if outputs.is_empty()
            || outputs.len() > TOKENS
            || row_bytes == 0
            || !data.len().is_multiple_of(row_bytes)
        {
            return Err(invalid("invalid tile row geometry"));
        }
        let rows = data.len() / row_bytes;
        #[cfg(not(feature = "parallel-rows"))]
        if self.uses_pool(rows) {
            return Err(invalid("multiple row workers require parallel-rows"));
        }
        #[cfg(feature = "parallel-rows")]
        if let Some(pool) = &self.pool
            && self.uses_pool(rows)
        {
            let tokens = outputs.len();
            return dispatch_tile_chunks::<TOKENS, true>(
                pool,
                self.workers(),
                rows,
                row_bytes,
                outputs,
                decoded_blocks,
                check,
                |start, task, cancelled| {
                    let bytes = &data[start..start + task.outputs[0].len() * row_bytes];
                    fill_tile_task_16(
                        task,
                        bytes,
                        row_bytes,
                        tokens,
                        cancelled,
                        &dot_sixteen,
                        &dot_eight,
                        &dot_four,
                        &dot,
                    );
                },
            );
        }
        for output in outputs.iter_mut() {
            output.clear();
        }
        let mut chunks16 = data.chunks_exact(row_bytes * 16);
        for chunk in chunks16.by_ref() {
            let rows16: [&[u8]; 16] =
                std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
            let before_blocks = *decoded_blocks;
            for completed in 0..16 {
                if let Err(error) = check() {
                    for single in &rows16[..completed] {
                        let values = dot(single, decoded_blocks)?;
                        for (output, value) in outputs.iter_mut().zip(values) {
                            output.push(value);
                        }
                    }
                    return Err(error);
                }
            }
            if let Ok(out16) = dot_sixteen(rows16, decoded_blocks) {
                for (tok, output) in outputs.iter_mut().enumerate() {
                    let group: [f32; 16] = std::array::from_fn(|r| out16[r][tok]);
                    output.extend_from_slice(&group);
                }
            } else {
                *decoded_blocks = before_blocks;
                for single in rows16 {
                    let values = dot(single, decoded_blocks)?;
                    for (output, value) in outputs.iter_mut().zip(values) {
                        output.push(value);
                    }
                }
            }
        }
        let mut chunks8 = chunks16.remainder().chunks_exact(row_bytes * 8);
        if let Some(chunk) = chunks8.next() {
            let rows8: [&[u8]; 8] =
                std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
            let before_blocks = *decoded_blocks;
            for completed in 0..8 {
                if let Err(error) = check() {
                    for single in &rows8[..completed] {
                        let values = dot(single, decoded_blocks)?;
                        for (output, value) in outputs.iter_mut().zip(values) {
                            output.push(value);
                        }
                    }
                    return Err(error);
                }
            }
            if let Ok(out8) = dot_eight(rows8, decoded_blocks) {
                for (tok, output) in outputs.iter_mut().enumerate() {
                    let group: [f32; 8] = std::array::from_fn(|r| out8[r][tok]);
                    output.extend_from_slice(&group);
                }
            } else {
                *decoded_blocks = before_blocks;
                for single in rows8 {
                    let values = dot(single, decoded_blocks)?;
                    for (output, value) in outputs.iter_mut().zip(values) {
                        output.push(value);
                    }
                }
            }
        }
        let mut chunks4 = chunks8.remainder().chunks_exact(row_bytes * 4);
        if let Some(chunk) = chunks4.next() {
            let rows4: [&[u8]; 4] =
                std::array::from_fn(|idx| &chunk[idx * row_bytes..(idx + 1) * row_bytes]);
            let before_blocks = *decoded_blocks;
            for completed in 0..4 {
                if let Err(error) = check() {
                    for single in &rows4[..completed] {
                        let values = dot(single, decoded_blocks)?;
                        for (output, value) in outputs.iter_mut().zip(values) {
                            output.push(value);
                        }
                    }
                    return Err(error);
                }
            }
            if let Ok(out4) = dot_four(rows4, decoded_blocks) {
                for (tok, output) in outputs.iter_mut().enumerate() {
                    let group: [f32; 4] = std::array::from_fn(|r| out4[r][tok]);
                    output.extend_from_slice(&group);
                }
            } else {
                *decoded_blocks = before_blocks;
                for single in rows4 {
                    let values = dot(single, decoded_blocks)?;
                    for (output, value) in outputs.iter_mut().zip(values) {
                        output.push(value);
                    }
                }
            }
        }
        for row in chunks4.remainder().chunks_exact(row_bytes) {
            check()?;
            let values = dot(row, decoded_blocks)?;
            for (output, value) in outputs.iter_mut().zip(values) {
                output.push(value);
            }
        }
        check()
    }
}

#[cfg(all(test, feature = "parallel-rows"))]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::{MAX_ROW_WORKERS, RowParallelism, Task, fill_tile_task};
    use crate::{Result, invalid};

    #[test]
    fn short_prefill_writes_only_active_tokens_including_row_replay() {
        let data: [u8; 15] = std::array::from_fn(|row| u8::try_from(row).unwrap_or(0));
        for replay in [true, false] {
            let mut storage = [[-1.0_f32; 15]; 64];
            let mut task = Task {
                outputs: storage.each_mut().map(<[f32; 15]>::as_mut_slice),
                ..Task::default()
            };
            fill_tile_task(
                &mut task,
                &data,
                1,
                3,
                &AtomicBool::new(false),
                &|rows, count| {
                    *count += 8;
                    if replay {
                        return Err(invalid("replay octet"));
                    }
                    Ok(rows.map(|row| [f32::from(row[0]); 64]))
                },
                &|rows, count| {
                    *count += 4;
                    if replay {
                        return Err(invalid("replay quartet"));
                    }
                    Ok(rows.map(|row| [f32::from(row[0]); 64]))
                },
                &|row, count| {
                    *count += 1;
                    Ok([f32::from(row[0]); 64])
                },
            );
            assert_eq!(task.decoded_blocks, 15);
            assert!(task.error.is_none());
            for active in &storage[..3] {
                assert_eq!(
                    active.map(f32::to_bits),
                    data.map(f32::from).map(f32::to_bits)
                );
            }
            assert!(
                storage[3..]
                    .iter()
                    .flatten()
                    .all(|v| v.to_bits() == (-1.0_f32).to_bits())
            );
        }
    }

    #[test]
    fn tiled_parallel_rows_borrow_outputs_and_keep_callback_on_caller() -> Result<()> {
        assert!(
            size_of::<[Task<'_, { crate::kernels::prefill::MAX_TILE_TOKENS }>; MAX_ROW_WORKERS]>()
                + 1024
                <= crate::kernels::prefill::ROW_TASK_SCRATCH_BYTES
        );
        let policy = RowParallelism::new(4)?;
        let data = [0_u8, 1, 2, 3, 4, 5, 6];
        let mut outputs: Vec<_> = (0..3).map(|_| Vec::with_capacity(data.len())).collect();
        let caller = std::thread::current().id();
        let checked = AtomicBool::new(false);
        let checks = Cell::new(0);
        let mut blocks = 0;
        policy.fill_tile(
            &data,
            1,
            &mut outputs,
            &mut blocks,
            &|| {
                assert_eq!(std::thread::current().id(), caller);
                checks.set(checks.get() + 1);
                checked.store(true, Ordering::Release);
                Ok(())
            },
            |row, blocks| {
                assert_eq!(
                    row.as_ptr(),
                    data.as_ptr().wrapping_add(usize::from(row[0]))
                );
                let current = std::thread::current();
                assert!(
                    current.id() == caller
                        || current
                            .name()
                            .is_some_and(|name| name.starts_with("prism-row-"))
                );
                if current.id() == caller {
                    assert!(checked.load(Ordering::Acquire));
                } else {
                    let wait = std::time::Instant::now();
                    while !checked.load(Ordering::Acquire) {
                        assert!(wait.elapsed() < std::time::Duration::from_secs(2));
                        std::thread::yield_now();
                    }
                }
                *blocks += 1;
                let value = f32::from(row[0]);
                Ok([value, -value, value * 0.5])
            },
        )?;
        assert_eq!(blocks, 7);
        assert!(checks.get() >= 2);
        assert_eq!(outputs[0], data.map(f32::from));
        assert_eq!(outputs[1], data.map(|value| -f32::from(value)));
        assert_eq!(outputs[2], data.map(|value| f32::from(value) * 0.5));
        Ok(())
    }

    #[test]
    fn tiled_parallel_rows_join_cancellation_and_select_first_row_failure() -> Result<()> {
        let policy = RowParallelism::new(2)?;
        let data = [0_u8, 1, 2, 3, 4, 5, 6, 7];
        let mut outputs = vec![Vec::with_capacity(data.len()); 1];
        let mut blocks = 0;
        let failure = policy.fill_tile(
            &data,
            1,
            &mut outputs,
            &mut blocks,
            &|| Ok(()),
            |row, blocks| {
                *blocks += 1;
                if row[0] == 3 || row[0] == 7 {
                    Err(invalid(format!("failed tile row {}", row[0])))
                } else {
                    Ok([f32::from(row[0])])
                }
            },
        );
        assert_eq!(
            failure.map_err(|error| error.to_string()),
            Err("failed tile row 3".to_owned())
        );
        assert_eq!(blocks, 8);

        let caller = std::thread::current().id();
        let started = AtomicBool::new(false);
        let cancelled = AtomicBool::new(false);
        let checks = Cell::new(0);
        let failure = policy.fill_tile::<1>(
            &data,
            1,
            &mut outputs,
            &mut blocks,
            &|| {
                checks.set(checks.get() + 1);
                if started.load(Ordering::Acquire) {
                    cancelled.store(true, Ordering::Release);
                    Err(invalid("caller cancelled tile"))
                } else {
                    Ok(())
                }
            },
            |_, blocks| {
                started.store(true, Ordering::Release);
                if std::thread::current().id() != caller {
                    let wait = std::time::Instant::now();
                    while !cancelled.load(Ordering::Acquire) {
                        assert!(wait.elapsed() < std::time::Duration::from_secs(2));
                        std::thread::yield_now();
                    }
                }
                *blocks += 1;
                Err(invalid("provisional worker failure"))
            },
        );
        assert_eq!(
            failure.map_err(|error| error.to_string()),
            Err("caller cancelled tile".to_owned())
        );
        assert!(checks.get() >= 1);
        // After returning, every task has joined and subsequent use is safe.
        outputs[0].clear();
        policy.fill_tile(&data, 1, &mut outputs, &mut blocks, &|| Ok(()), |row, _| {
            Ok([f32::from(row[0])])
        })?;
        assert_eq!(outputs[0], data.map(f32::from));
        Ok(())
    }

    #[test]
    #[expect(
        clippy::panic,
        reason = "Inject a worker unwind to verify its completion guard and joined scope."
    )]
    fn tiled_parallel_rows_worker_panic_cannot_strand_caller() -> Result<()> {
        let policy = RowParallelism::new(2)?;
        let mut outputs = vec![Vec::with_capacity(2); 1];
        let mut blocks = 0;
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            policy.fill_tile::<1>(&[0, 1], 1, &mut outputs, &mut blocks, &|| Ok(()), |_, _| {
                panic!("injected tile worker unwind");
            })
        }));
        assert!(failure.is_err());
        Ok(())
    }

    #[test]
    fn prefill_tiles_use_four_x_work_stealing_while_small_tiles_stay_static() -> Result<()> {
        use std::sync::atomic::AtomicUsize;

        use super::{PREFILL_CHUNK_WORK_FACTOR, PREFILL_ROW_ALIGN, dispatch_tile_chunks};

        for workers in [2_usize, 4, MAX_ROW_WORKERS] {
            let policy = RowParallelism::new(workers)?;
            let pool = policy
                .pool
                .as_deref()
                .ok_or_else(|| invalid("expected worker pool"))?;
            let rows = workers * PREFILL_ROW_ALIGN * 4;
            for tokens in [1_usize, 4, 8, 16, 64] {
                let mut outputs: Vec<Vec<f32>> =
                    (0..tokens).map(|_| Vec::with_capacity(rows)).collect();
                let mut blocks = 0;
                let chunks = AtomicUsize::new(0);
                let unaligned_non_final = AtomicUsize::new(0);
                dispatch_tile_chunks::<64, true>(
                    pool,
                    workers,
                    rows,
                    1,
                    &mut outputs,
                    &mut blocks,
                    &|| Ok(()),
                    |start, task, _| {
                        chunks.fetch_add(1, Ordering::Relaxed);
                        let len = task.outputs[0].len();
                        if start + len < rows && !len.is_multiple_of(PREFILL_ROW_ALIGN) {
                            unaligned_non_final.fetch_add(1, Ordering::Relaxed);
                        }
                        for (tok, out) in task.outputs[..tokens].iter_mut().enumerate() {
                            for (offset, slot) in out.iter_mut().enumerate() {
                                let row_idx = start + offset;
                                *slot =
                                    f32::from(u16::try_from((row_idx + tok) % 251).unwrap_or(0));
                            }
                        }
                        task.decoded_blocks += u64::try_from(len).unwrap_or(0);
                    },
                )?;
                let observed_chunks = chunks.load(Ordering::Acquire);
                assert_eq!(unaligned_non_final.load(Ordering::Acquire), 0);
                assert_eq!(blocks, u64::try_from(rows)?);
                if tokens >= 8 {
                    assert!(
                        observed_chunks > workers
                            && observed_chunks <= PREFILL_CHUNK_WORK_FACTOR * workers,
                        "workers={workers} tokens={tokens} chunks={observed_chunks}"
                    );
                } else {
                    assert!(
                        observed_chunks <= workers,
                        "workers={workers} tokens={tokens} chunks={observed_chunks}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_tiles_match_serial_zero_ulp_and_errors() -> Result<()> {
        let serial = RowParallelism::default();
        let parallel = RowParallelism::new(4)?;
        let rows = 132_usize;
        let data: Vec<u8> = (0..rows)
            .map(|r| u8::try_from((r * 7 + 3) % 251).unwrap_or(0))
            .collect();
        for tokens in [1_usize, 4, 8, 16] {
            let mut serial_out: Vec<Vec<f32>> =
                (0..tokens).map(|_| Vec::with_capacity(rows)).collect();
            let mut parallel_out: Vec<Vec<f32>> =
                (0..tokens).map(|_| Vec::with_capacity(rows)).collect();
            let mut serial_blocks = 0;
            let mut parallel_blocks = 0;
            let dot8 = |rows8: [&[u8]; 8], blocks: &mut u64| -> Result<[[f32; 16]; 8]> {
                *blocks += 8;
                Ok(std::array::from_fn(|r| {
                    let base = f32::from(rows8[r][0]);
                    std::array::from_fn(|t| base * f32::from(u8::try_from(t + 1).unwrap_or(1)))
                }))
            };
            let dot4 = |rows4: [&[u8]; 4], blocks: &mut u64| -> Result<[[f32; 16]; 4]> {
                *blocks += 4;
                Ok(std::array::from_fn(|r| {
                    let base = f32::from(rows4[r][0]);
                    std::array::from_fn(|t| base * f32::from(u8::try_from(t + 1).unwrap_or(1)))
                }))
            };
            let dot1 = |row: &[u8], blocks: &mut u64| -> Result<[f32; 16]> {
                *blocks += 1;
                let base = f32::from(row[0]);
                Ok(std::array::from_fn(|t| {
                    base * f32::from(u8::try_from(t + 1).unwrap_or(1))
                }))
            };
            serial.fill_tile_four_rows::<16>(
                &data,
                1,
                &mut serial_out,
                &mut serial_blocks,
                &|| Ok(()),
                dot8,
                dot4,
                dot1,
            )?;
            parallel.fill_tile_four_rows::<16>(
                &data,
                1,
                &mut parallel_out,
                &mut parallel_blocks,
                &|| Ok(()),
                dot8,
                dot4,
                dot1,
            )?;
            assert_eq!(serial_blocks, parallel_blocks);
            for (s, p) in serial_out.iter().zip(&parallel_out) {
                assert_eq!(
                    s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    p.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_tiles_preserve_serial_error_order() -> Result<()> {
        let serial = RowParallelism::default();
        let parallel = RowParallelism::new(4)?;
        let rows = 132_usize;
        let data: Vec<u8> = (0..rows)
            .map(|r| u8::try_from((r * 7 + 3) % 251).unwrap_or(0))
            .collect();
        for tokens in [1_usize, 4, 8, 16] {
            let mut serial_err_out: Vec<Vec<f32>> =
                (0..tokens).map(|_| Vec::with_capacity(rows)).collect();
            let mut parallel_err_out: Vec<Vec<f32>> =
                (0..tokens).map(|_| Vec::with_capacity(rows)).collect();
            let mut sb = 0;
            let mut pb = 0;
            let err_dot8 = |_: [&[u8]; 8], _: &mut u64| Err(invalid("replay8"));
            let err_dot4 = |_: [&[u8]; 4], _: &mut u64| Err(invalid("replay4"));
            let err_dot1 = |row: &[u8], _: &mut u64| -> Result<[f32; 16]> {
                if row[0] == data[27] || row[0] == data[99] {
                    Err(invalid(format!("bad row {}", row[0])))
                } else {
                    Ok([f32::from(row[0]); 16])
                }
            };
            let s_err = serial
                .fill_tile_four_rows::<16>(
                    &data,
                    1,
                    &mut serial_err_out,
                    &mut sb,
                    &|| Ok(()),
                    err_dot8,
                    err_dot4,
                    err_dot1,
                )
                .map_err(|e| e.to_string());
            let p_err = parallel
                .fill_tile_four_rows::<16>(
                    &data,
                    1,
                    &mut parallel_err_out,
                    &mut pb,
                    &|| Ok(()),
                    err_dot8,
                    err_dot4,
                    err_dot1,
                )
                .map_err(|e| e.to_string());
            assert_eq!(s_err, p_err);
        }
        Ok(())
    }

    #[test]
    fn prefill_tiles_sixteen_rows_match_serial_and_tails_zero_ulp() -> Result<()> {
        let serial = RowParallelism::default();
        let parallel = RowParallelism::new(4)?;
        for rows in [1_usize, 7, 15, 16, 19, 28, 31, 64, 143] {
            let data: Vec<u8> = (0..rows)
                .map(|r| u8::try_from((r * 11 + 5) % 251).unwrap_or(0))
                .collect();
            for tokens in [2_usize, 4, 8, 9, 16, 32] {
                let mut serial_out: Vec<Vec<f32>> =
                    (0..tokens).map(|_| Vec::with_capacity(rows)).collect();
                let mut parallel_out: Vec<Vec<f32>> =
                    (0..tokens).map(|_| Vec::with_capacity(rows)).collect();
                let mut sb = 0;
                let mut pb = 0;
                let dot16 = |rows16: [&[u8]; 16], blocks: &mut u64| -> Result<[[f32; 32]; 16]> {
                    *blocks += 16;
                    Ok(std::array::from_fn(|r| {
                        let base = f32::from(rows16[r][0]);
                        std::array::from_fn(|t| base * f32::from(u8::try_from(t + 1).unwrap_or(1)))
                    }))
                };
                let dot8 = |rows8: [&[u8]; 8], blocks: &mut u64| -> Result<[[f32; 32]; 8]> {
                    *blocks += 8;
                    Ok(std::array::from_fn(|r| {
                        let base = f32::from(rows8[r][0]);
                        std::array::from_fn(|t| base * f32::from(u8::try_from(t + 1).unwrap_or(1)))
                    }))
                };
                let dot4 = |rows4: [&[u8]; 4], blocks: &mut u64| -> Result<[[f32; 32]; 4]> {
                    *blocks += 4;
                    Ok(std::array::from_fn(|r| {
                        let base = f32::from(rows4[r][0]);
                        std::array::from_fn(|t| base * f32::from(u8::try_from(t + 1).unwrap_or(1)))
                    }))
                };
                let dot1 = |row: &[u8], blocks: &mut u64| -> Result<[f32; 32]> {
                    *blocks += 1;
                    let base = f32::from(row[0]);
                    Ok(std::array::from_fn(|t| {
                        base * f32::from(u8::try_from(t + 1).unwrap_or(1))
                    }))
                };
                serial.fill_tile_sixteen_rows::<32>(
                    &data,
                    1,
                    &mut serial_out,
                    &mut sb,
                    &|| Ok(()),
                    dot16,
                    dot8,
                    dot4,
                    dot1,
                )?;
                parallel.fill_tile_sixteen_rows::<32>(
                    &data,
                    1,
                    &mut parallel_out,
                    &mut pb,
                    &|| Ok(()),
                    dot16,
                    dot8,
                    dot4,
                    dot1,
                )?;
                assert_eq!(sb, u64::try_from(rows)?);
                assert_eq!(pb, sb);
                for (s, p) in serial_out.iter().zip(&parallel_out) {
                    assert_eq!(
                        s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        p.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
        Ok(())
    }
}
