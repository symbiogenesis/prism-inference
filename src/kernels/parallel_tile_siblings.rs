//! One joined bounded submission for compatible CPU prompt projections.

use super::RowParallelism;
use crate::{Result, invalid};

#[cfg(feature = "parallel-rows")]
use super::{MAX_ROW_WORKERS, PREFILL_CHUNK_WORK_FACTOR, Task, fill_tile_task, tile_chunk_rows};

#[cfg(feature = "parallel-rows")]
struct SiblingTask<'a, const TOKENS: usize> {
    bytes: &'a [u8],
    rows: Task<'a, TOKENS>,
}

impl RowParallelism {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Keep bounded sibling borrows, joined cancellation and ordered failures together."
    )]
    pub(in crate::kernels) fn fill_tile_siblings_four_rows<const TOKENS: usize>(
        &self,
        data: &[&[u8]],
        row_bytes: usize,
        outputs: &mut [&mut [Vec<f32>]],
        decoded_blocks: &mut u64,
        check: &(impl Fn() -> Result<()> + ?Sized),
        dot_eight: impl Fn([&[u8]; 8], &mut u64) -> Result<[[f32; TOKENS]; 8]> + Sync,
        dot_four: impl Fn([&[u8]; 4], &mut u64) -> Result<[[f32; TOKENS]; 4]> + Sync,
        dot: impl Fn(&[u8], &mut u64) -> Result<[f32; TOKENS]> + Sync,
    ) -> Result<()> {
        let tokens = outputs.first().map_or(0, |group| group.len());
        if !(2..=3).contains(&data.len())
            || data.len() != outputs.len()
            || tokens == 0
            || tokens > TOKENS
            || row_bytes == 0
            || data.iter().zip(outputs.iter()).any(|(bytes, group)| {
                bytes.is_empty() || !bytes.len().is_multiple_of(row_bytes) || group.len() != tokens
            })
        {
            return Err(invalid("invalid sibling tile row geometry"));
        }
        #[cfg(feature = "parallel-rows")]
        if let Some(pool) = &self.pool {
            use std::sync::atomic::{AtomicBool, Ordering};

            let total_rows = data.iter().try_fold(0_usize, |sum, bytes| {
                sum.checked_add(bytes.len() / row_bytes)
                    .ok_or_else(|| invalid("sibling tile row count overflow"))
            })?;
            let task_rows = tile_chunk_rows::<true>(total_rows, self.workers(), tokens);
            // ceil(a/t) + ceil(b/t) + ceil(c/t) <= PREFILL_CHUNK_WORK_FACTOR * workers + 2.
            // Token-slice task owners remain stack-scoped for work-stealing across
            // Prime/Performance cores; there is no heap task vector or weight copy.
            let mut tasks: [SiblingTask<'_, TOKENS>;
                PREFILL_CHUNK_WORK_FACTOR * MAX_ROW_WORKERS + 2] =
                std::array::from_fn(|_| SiblingTask {
                    bytes: &[],
                    rows: Task {
                        outputs: std::array::from_fn(|_| -> &mut [f32] { &mut [] }),
                        error: None,
                        decoded_blocks: 0,
                    },
                });
            let mut task_count = 0;
            for (bytes, group) in data.iter().zip(outputs.iter_mut()) {
                let rows = bytes.len() / row_bytes;
                let count = rows.div_ceil(task_rows);
                for (token, output) in group.iter_mut().enumerate() {
                    output.resize(rows, 0.0);
                    for (index, (task, chunk)) in tasks[task_count..task_count + count]
                        .iter_mut()
                        .zip(output.chunks_mut(task_rows))
                        .enumerate()
                    {
                        let start = index * task_rows * row_bytes;
                        task.bytes = &bytes[start..start + chunk.len() * row_bytes];
                        task.rows.outputs[token] = chunk;
                    }
                }
                task_count += count;
            }
            let cancelled = AtomicBool::new(false);
            let mut cancellation = None;
            pool.dispatch_mut_with_max_workers_and_wait(
                &mut tasks[..task_count],
                self.workers(),
                |_, task| {
                    fill_tile_task(
                        &mut task.rows,
                        task.bytes,
                        row_bytes,
                        &cancelled,
                        &dot_eight,
                        &dot_four,
                        &dot,
                    );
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
                *decoded_blocks = decoded_blocks.saturating_add(task.rows.decoded_blocks);
            }
            if let Some(error) = cancellation {
                return Err(error);
            }
            // All tasks joined. Sibling-major slots retain the first failing
            // sibling and then its earliest row chunk, regardless of completion.
            if let Some(error) = tasks[..task_count]
                .iter_mut()
                .find_map(|task| task.rows.error.take())
            {
                return Err(error);
            }
            return check();
        }
        for (bytes, group) in data.iter().zip(outputs.iter_mut()) {
            self.fill_tile_four_rows(
                bytes,
                row_bytes,
                group,
                decoded_blocks,
                check,
                &dot_eight,
                &dot_four,
                &dot,
            )?;
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "parallel-rows"))]
#[path = "parallel_tile_siblings_tests.rs"]
mod tests;

#[cfg(all(test, feature = "parallel-rows"))]
mod work_factor_tests {
    use super::super::{
        DECODE_CHUNK_WORK_FACTOR, MAX_ROW_WORKERS, PREFILL_CHUNK_WORK_FACTOR, PREFILL_ROW_ALIGN,
        aligned_chunk_rows_with_factor,
    };
    use super::RowParallelism;
    use crate::{Result, invalid};

    #[test]
    fn short_prefill_dispatch_keeps_complete_eight_row_tiles() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let policy = RowParallelism::new(4)?;
        let octets = AtomicUsize::new(0);
        let dot8 = |_: [&[u8]; 8], _: &mut u64| {
            octets.fetch_add(1, Ordering::Relaxed);
            Ok([[8.0; 16]; 8])
        };
        let dot4 = |_: [&[u8]; 4], _: &mut u64| Ok([[4.0; 16]; 4]);
        let dot1 = |_: &[u8], _: &mut u64| Ok([1.0; 16]);
        for tokens in [1, 7, 8, 16] {
            let mut blocks = 0;
            let mut outputs = [3, 9, 13].map(|rows| vec![vec![f32::NAN; rows]; tokens]);
            let [a, b, c] = &mut outputs;
            policy.fill_tile_siblings_four_rows(
                &[&[0; 3], &[0; 9], &[0; 13]],
                1,
                &mut [a, b, c.as_mut_slice()],
                &mut blocks,
                &|| Ok(()),
                dot8,
                dot4,
                dot1,
            )?;
            assert_eq!(octets.swap(0, Ordering::Relaxed), 2);
            for row in c.iter() {
                assert!(row[..8].iter().all(|v| v.to_bits() == 8.0_f32.to_bits()));
                assert!(row[8..12].iter().all(|v| v.to_bits() == 4.0_f32.to_bits()));
                assert_eq!(row[12].to_bits(), 1.0_f32.to_bits());
            }
            policy.fill_tile_four_rows(
                &[0; 24],
                1,
                c,
                &mut blocks,
                &|| Ok(()),
                dot8,
                dot4,
                dot1,
            )?;
            assert_eq!(octets.swap(0, Ordering::Relaxed), 3);
            assert!(c.iter().all(|row| row.len() == 24));
            assert!(c.iter().flatten().all(|v| v.to_bits() == 8.0_f32.to_bits()));
        }
        Ok(())
    }

    #[test]
    fn sibling_prefill_uses_four_x_chunks_while_small_tiles_stay_static() -> Result<()> {
        for workers in [2_usize, 4, MAX_ROW_WORKERS] {
            let total_rows = workers * PREFILL_ROW_ALIGN * 4;
            let prefill_rows = aligned_chunk_rows_with_factor(
                total_rows,
                workers,
                PREFILL_ROW_ALIGN,
                PREFILL_CHUNK_WORK_FACTOR,
            );
            let prefill_chunks = total_rows.div_ceil(prefill_rows);
            assert!(
                prefill_chunks > workers && prefill_chunks <= PREFILL_CHUNK_WORK_FACTOR * workers
            );
            assert_eq!(prefill_rows % PREFILL_ROW_ALIGN, 0);

            let decode_rows = aligned_chunk_rows_with_factor(
                total_rows,
                workers,
                PREFILL_ROW_ALIGN,
                DECODE_CHUNK_WORK_FACTOR,
            );
            let decode_chunks = total_rows.div_ceil(decode_rows);
            assert!(decode_chunks <= workers);
        }

        // Observe exact chunk split directly inside fill_tile_siblings_four_rows:
        // two 64-row siblings (128 total) across 4 workers give task_rows=8 for >=8 tokens
        // (so failing at row 0 skips 8 rows -> 120 blocks) vs task_rows=32 for <=4 tokens
        // (so failing at row 0 skips 32 rows -> 96 blocks).
        let policy = RowParallelism::new(4)?;
        let sib0: Vec<u8> = (0_u8..64).collect();
        let sib1: Vec<u8> = (64_u8..128).collect();
        let slices = [sib0.as_slice(), sib1.as_slice()];
        for (tokens, expected_blocks) in [(8_usize, 120_u64), (4_usize, 96_u64)] {
            let mut out0 = vec![Vec::with_capacity(64); tokens];
            let mut out1 = vec![Vec::with_capacity(64); tokens];
            let mut blocks = 0;
            let err = policy.fill_tile_siblings_four_rows::<8>(
                &slices,
                1,
                &mut [&mut out0, &mut out1],
                &mut blocks,
                &|| Ok(()),
                |_, _| Err(invalid("replay8")),
                |_, _| Err(invalid("replay4")),
                |row, b| {
                    if row[0] == 0 {
                        Err(invalid("row 0 failed"))
                    } else {
                        *b += 1;
                        Ok([f32::from(row[0]); 8])
                    }
                },
            );
            assert!(err.is_err());
            assert_eq!(blocks, expected_blocks);
        }
        Ok(())
    }

    #[test]
    fn sibling_tiles_match_serial_zero_ulp_for_small_and_prefill_tokens() -> Result<()> {
        let serial = RowParallelism::default();
        let parallel = RowParallelism::new(4)?;
        let data = [
            (0..37_usize)
                .map(|i| u8::try_from((i * 3 + 1) % 251).unwrap_or(0))
                .collect::<Vec<_>>(),
            (0..29_usize)
                .map(|i| u8::try_from((i * 5 + 2) % 251).unwrap_or(0))
                .collect::<Vec<_>>(),
            (0..13_usize)
                .map(|i| u8::try_from((i * 11 + 4) % 251).unwrap_or(0))
                .collect::<Vec<_>>(),
        ];
        let slices = data.each_ref().map(Vec::as_slice);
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
        for tokens in [1_usize, 4, 8, 16] {
            let mut serial_outputs: [Vec<Vec<f32>>; 3] = std::array::from_fn(|g| {
                (0..tokens)
                    .map(|_| Vec::with_capacity(data[g].len()))
                    .collect()
            });
            let mut parallel_outputs: [Vec<Vec<f32>>; 3] = std::array::from_fn(|g| {
                (0..tokens)
                    .map(|_| Vec::with_capacity(data[g].len()))
                    .collect()
            });
            let (mut sb, mut pb) = (0, 0);
            let [sa, sb_vec, sc] = &mut serial_outputs;
            serial.fill_tile_siblings_four_rows::<16>(
                &slices,
                1,
                &mut [sa, sb_vec, sc],
                &mut sb,
                &|| Ok(()),
                dot8,
                dot4,
                dot1,
            )?;
            let [pa, pb_vec, pc] = &mut parallel_outputs;
            parallel.fill_tile_siblings_four_rows::<16>(
                &slices,
                1,
                &mut [pa, pb_vec, pc],
                &mut pb,
                &|| Ok(()),
                dot8,
                dot4,
                dot1,
            )?;
            assert_eq!(sb, pb);
            for (s_group, p_group) in serial_outputs.iter().zip(&parallel_outputs) {
                for (s, p) in s_group.iter().zip(p_group) {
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
