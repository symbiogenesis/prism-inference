//! One joined pool submission over independent prepared sibling matrices.

use super::RowParallelism;
#[cfg(feature = "parallel-rows")]
use super::{CHUNK_WORK_FACTOR, DECODE_ROW_ALIGN, MAX_ROW_WORKERS};
use crate::{Result, invalid};
#[cfg(feature = "parallel-rows")]
use bonsai_native_hash::row_pool::NativeRowPool;

#[cfg(feature = "parallel-rows")]
struct Task<'a> {
    bytes: &'a [u8],
    output: &'a mut [f32],
    error: Option<crate::Error>,
}

#[cfg(feature = "parallel-rows")]
const fn sibling_chunk_rows(rows: usize, workers: usize) -> usize {
    if workers <= 1 || rows <= DECODE_ROW_ALIGN {
        return if rows == 0 { 1 } else { rows };
    }
    let target_chunks = workers * CHUNK_WORK_FACTOR;
    rows.div_ceil(target_chunks).div_ceil(DECODE_ROW_ALIGN) * DECODE_ROW_ALIGN
}

#[cfg(feature = "parallel-rows")]
fn static_sibling_chunk_rows(outputs: &[&mut Vec<f32>], workers: usize) -> Option<usize> {
    let rows = outputs.iter().map(|output| output.len()).sum::<usize>();
    let chunk = rows / workers;
    // A slot must stay inside one matrix and end on a kernel tile boundary.
    // In that case each worker, including the caller, gets exactly one slot.
    (chunk >= DECODE_ROW_ALIGN
        && chunk.is_multiple_of(DECODE_ROW_ALIGN)
        && rows.is_multiple_of(workers)
        && outputs
            .iter()
            .all(|output| output.len().is_multiple_of(chunk)))
    .then_some(chunk)
}

#[cfg(feature = "parallel-rows")]
fn dispatch_chunks<const CAPACITY: usize>(
    pool: &NativeRowPool,
    workers: usize,
    data: &[&[u8]],
    row_bytes: usize,
    outputs: &mut [&mut Vec<f32>],
    chunk_rows: impl Fn(usize) -> usize,
    fill: impl Fn(&[u8], &mut [f32]) -> Result<()> + Sync,
) -> Result<()> {
    let mut tasks: [Task<'_>; CAPACITY] = std::array::from_fn(|_| Task {
        bytes: &[],
        output: &mut [],
        error: None,
    });
    let mut count = 0;
    for (bytes, output) in data.iter().zip(outputs) {
        let task_rows = chunk_rows(output.len());
        for (row_bytes, values) in bytes
            .chunks(task_rows * row_bytes)
            .zip(output.chunks_mut(task_rows))
        {
            tasks[count].bytes = row_bytes;
            tasks[count].output = values;
            count += 1;
        }
    }
    pool.dispatch_mut_with_max_workers(&mut tasks[..count], workers, |_, task| {
        if let Err(error) = fill(task.bytes, task.output) {
            task.error = Some(error);
        }
    });
    tasks[..count]
        .iter_mut()
        .find_map(|task| task.error.take())
        .map_or(Ok(()), Err)
}

impl RowParallelism {
    /// Retain contiguous rows within each matrix and their kernel tile alignment.
    /// Task slots are sibling-major, so completion order cannot select an error.
    #[cfg_attr(
        not(feature = "parallel-rows"),
        expect(
            clippy::unused_self,
            reason = "The shared receiver selects the worker pool only when parallel rows are enabled."
        )
    )]
    pub(in crate::kernels) fn fill_siblings(
        &self,
        data: &[&[u8]],
        row_bytes: usize,
        outputs: &mut [&mut Vec<f32>],
        fill: impl Fn(&[u8], &mut [f32]) -> Result<()> + Sync,
    ) -> Result<()> {
        if !(2..=4).contains(&data.len())
            || outputs.len() != data.len()
            || row_bytes == 0
            || data.iter().zip(outputs.iter()).any(|(bytes, output)| {
                bytes.is_empty()
                    || !bytes.len().is_multiple_of(row_bytes)
                    || bytes.len() / row_bytes != output.len()
            })
        {
            return Err(invalid("invalid prepared sibling row geometry"));
        }
        #[cfg(feature = "parallel-rows")]
        if let Some(pool) = &self.pool {
            if let Some(rows) = static_sibling_chunk_rows(outputs, self.workers) {
                return dispatch_chunks::<MAX_ROW_WORKERS>(
                    pool,
                    self.workers,
                    data,
                    row_bytes,
                    outputs,
                    |_| rows,
                    fill,
                );
            }
            return dispatch_chunks::<{ 4 * CHUNK_WORK_FACTOR * MAX_ROW_WORKERS }>(
                pool,
                self.workers,
                data,
                row_bytes,
                outputs,
                |rows| sibling_chunk_rows(rows, self.workers),
                fill,
            );
        }
        for (bytes, output) in data.iter().zip(outputs) {
            fill(bytes, output)?;
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "parallel-rows"))]
mod tests {
    use super::{CHUNK_WORK_FACTOR, DECODE_ROW_ALIGN, MAX_ROW_WORKERS, sibling_chunk_rows};

    #[test]
    fn balanced_sibling_rows_take_one_static_slot_per_worker() -> crate::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let policy = super::RowParallelism::new(8)?;
        for (rows, expected_slots) in [
            ([2048_usize, 2048], 8),
            ([3072, 1024], 8),
            ([2048, 2049], 16),
            ([16, 16], 2),
        ] {
            let data = rows.map(|len| {
                (0..len)
                    .map(|index| index.to_le_bytes()[0])
                    .collect::<Vec<_>>()
            });
            let mut outputs = rows.map(|len| vec![f32::NAN; len]);
            let calls = AtomicUsize::new(0);
            policy.fill_siblings(
                &data.each_ref().map(Vec::as_slice),
                1,
                &mut outputs.each_mut(),
                |bytes, values| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    for (&byte, value) in bytes.iter().zip(values) {
                        *value = f32::from(byte);
                    }
                    Ok(())
                },
            )?;
            assert_eq!(calls.load(Ordering::Relaxed), expected_slots);
            for (expected, output) in data.iter().zip(&outputs) {
                assert!(
                    expected
                        .iter()
                        .zip(output)
                        .all(|(&byte, &value)| value.to_bits() == f32::from(byte).to_bits())
                );
            }
        }
        Ok(())
    }

    #[test]
    fn sibling_chunk_rows_enforces_sixteen_row_floor_and_bounded_chunks() {
        assert_eq!(sibling_chunk_rows(16, 18), 16);
        assert_eq!(sibling_chunk_rows(32, 18), 16);
        assert_eq!(sibling_chunk_rows(48, 18), 16);
        assert_eq!(sibling_chunk_rows(48, 18), 16);
        assert_eq!(48_usize.div_ceil(sibling_chunk_rows(48, 18)), 3);

        for workers in [1_usize, 2, 4, 12, MAX_ROW_WORKERS] {
            for rows in [1_usize, 5, 16, 17, 32, 48, 65, 512, 2048, 12_288] {
                let chunk_rows = sibling_chunk_rows(rows, workers);
                if workers > 1 && rows > DECODE_ROW_ALIGN {
                    assert!(chunk_rows >= DECODE_ROW_ALIGN);
                    assert_eq!(chunk_rows % DECODE_ROW_ALIGN, 0);
                    assert!(rows.div_ceil(chunk_rows) <= workers * CHUNK_WORK_FACTOR);
                } else {
                    assert_eq!(chunk_rows, rows);
                }
            }
        }
    }
}
