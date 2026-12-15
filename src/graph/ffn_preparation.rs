//! Block-local FFN preparation retaining the original activation basis for adapters.

use super::{Arithmetic, resize_into};
use crate::{
    Result, invalid,
    kernels::{MAX_ROW_WORKERS, RowParallelism},
};

#[derive(Clone, Copy)]
struct TileBlockSlice {
    token: usize,
    start_offset: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct WorkerBlockPlan {
    slices: [Option<TileBlockSlice>; 3],
}

struct PreservingSegment<'a> {
    gate: &'a [f32],
    up: &'a mut [f32],
    out: &'a mut [f32],
    start_offset: usize,
}

struct ReadOnlySegment<'a> {
    gate: &'a [f32],
    up: &'a [f32],
    out: &'a mut [f32],
    start_offset: usize,
}

fn plan_tile_block_ranges(
    count: usize,
    blocks_per_tok: usize,
    block: usize,
    active_workers: usize,
) -> Result<[WorkerBlockPlan; MAX_ROW_WORKERS]> {
    let total_blocks = count * blocks_per_tok;
    let base = total_blocks / active_workers;
    let rem = total_blocks % active_workers;
    let mut plan = [WorkerBlockPlan {
        slices: [None, None, None],
    }; MAX_ROW_WORKERS];
    let mut token = 0_usize;
    let mut blk_in_tok = 0_usize;
    for (worker, slot) in plan[..active_workers].iter_mut().enumerate() {
        let mut needed = base + usize::from(worker < rem);
        let mut seg_idx = 0_usize;
        while needed > 0 {
            if blk_in_tok == blocks_per_tok {
                token += 1;
                blk_in_tok = 0;
            }
            let take_blocks = needed.min(blocks_per_tok - blk_in_tok);
            let Some(dst) = slot.slices.get_mut(seg_idx) else {
                return Err(invalid("Hadamard tile worker segment overflow"));
            };
            *dst = Some(TileBlockSlice {
                token,
                start_offset: blk_in_tok * block,
                len: take_blocks * block,
            });
            blk_in_tok += take_blocks;
            needed -= take_blocks;
            seg_idx += 1;
        }
    }
    Ok(plan)
}

fn take_mut_segment<'a>(
    rest: &mut &'a mut [Vec<f32>],
    cur: &mut &'a mut [f32],
    take_elems: usize,
) -> Result<&'a mut [f32]> {
    if cur.is_empty() {
        let Some((head, tail)) = std::mem::take(rest).split_first_mut() else {
            return Err(invalid("Hadamard tile slice underflow"));
        };
        *rest = tail;
        *cur = head.as_mut_slice();
    }
    if cur.len() < take_elems {
        return Err(invalid("Hadamard tile slice length mismatch"));
    }
    let (seg, tail) = std::mem::take(cur).split_at_mut(take_elems);
    *cur = tail;
    Ok(seg)
}

fn validate_tile_inputs(
    gate: &[Vec<f32>],
    up: &[Vec<f32>],
    transformed: &[Vec<f32>],
    block: usize,
    min_block: usize,
    signs: Option<&[f32]>,
) -> Result<usize> {
    let count = up.len();
    let up_len = up.first().map_or(0, Vec::len);
    if count == 0
        || gate.len() != count
        || transformed.len() != count
        || up_len == 0
        || block < min_block
        || !block.is_power_of_two()
        || !up_len.is_multiple_of(block)
        || gate.iter().any(|row| row.len() != up_len)
        || up.iter().any(|row| row.len() != up_len)
        || signs.is_some_and(|s| s.len() < up_len)
    {
        return Err(invalid("Hadamard requires a finite power-of-two block"));
    }
    Ok(up_len)
}

impl Arithmetic {
    fn swiglu_hadamard_preserving_block_range(
        self,
        gate: &[f32],
        up_chunk: &mut [f32],
        out_chunk: &mut [f32],
        base_offset: usize,
        block: usize,
        signs: Option<&[f32]>,
    ) -> Result<()> {
        for (local_block, (up_block, out_block)) in up_chunk
            .chunks_exact_mut(block)
            .zip(out_chunk.chunks_exact_mut(block))
            .enumerate()
        {
            let offset = base_offset + local_block * block;
            let local_off = local_block * block;
            // Equal lengths were checked before any mutation. This retains the
            // same four-lane pinned SwiGLU boundaries as the original chunks.
            self.swiglu_in_place(&gate[local_off..local_off + block], up_block)?;
            crate::kernels::hadamard_into(
                up_block,
                signs.map(|s| &s[offset..offset + block]),
                out_block,
            )?;
        }
        Ok(())
    }

    fn swiglu_hadamard_block_read(
        self,
        gate: &[f32],
        up: &[f32],
        signs: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Source => crate::kernels::swiglu_hadamard_block_read_into::<false>(
                gate, up, signs, out,
            ),
            Self::PinnedSwift => crate::kernels::swiglu_hadamard_block_read_into::<true>(
                gate, up, signs, out,
            ),
        }
    }

    fn swiglu_hadamard_read_block_range(
        self,
        gate: &[f32],
        up: &[f32],
        out_chunk: &mut [f32],
        base_offset: usize,
        block: usize,
        signs: Option<&[f32]>,
    ) -> Result<()> {
        for (local_block, out_block) in out_chunk.chunks_exact_mut(block).enumerate() {
            let local_off = local_block * block;
            let offset = base_offset + local_off;
            self.swiglu_hadamard_block_read(
                &gate[local_off..local_off + block],
                &up[local_off..local_off + block],
                signs.map(|s| &s[offset..offset + block]),
                out_block,
            )?;
        }
        Ok(())
    }

    // Unlike the adapter-free read-only fusion, this writes the exact SwiGLU
    // result back to `up`: the down adapter must never consume signed/rotated
    // activations. Both outputs reuse existing graph scratch. Once mutation
    // starts, failures propagate without falling back or applying SwiGLU twice.
    pub(super) fn swiglu_hadamard_preserving_up_into(
        self,
        gate: &[f32],
        up: &mut [f32],
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        transformed: &mut Vec<f32>,
    ) -> Result<()> {
        let result = (|| {
            if gate.len() != up.len()
                || block < 16
                || !block.is_power_of_two()
                || !up.len().is_multiple_of(block)
                || signs.is_some_and(|s| s.len() < up.len())
            {
                return Err(invalid("Hadamard requires a finite power-of-two block"));
            }
            resize_into(up.len(), transformed)?;
            let update = |base_block: usize, up_chunk: &mut [f32], out_chunk: &mut [f32]| {
                let base_offset = base_block * block;
                self.swiglu_hadamard_preserving_block_range(
                    &gate[base_offset..base_offset + up_chunk.len()],
                    up_chunk,
                    out_chunk,
                    base_offset,
                    block,
                    signs,
                )
            };
            if parallelism.workers() > 1 && block >= 256 && up.len() >= block.saturating_mul(4) {
                parallelism.update_paired_chunks(up, block, transformed, block, update)
            } else {
                update(0, up, transformed)
            }
        })();
        if result.is_err() {
            transformed.clear();
        }
        result
    }

    fn dispatch_preserving_tile_blocks(
        self,
        gate: &[Vec<f32>],
        up: &mut [Vec<f32>],
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        transformed: &mut [Vec<f32>],
    ) -> Result<()> {
        let count = up.len();
        let blocks_per_tok = up[0].len() / block;
        let active_workers = parallelism
            .workers()
            .min(count * blocks_per_tok)
            .min(MAX_ROW_WORKERS);
        let plan = plan_tile_block_ranges(count, blocks_per_tok, block, active_workers)?;
        let mut rest_up = up;
        let mut rest_out = transformed;
        let mut cur_up: &mut [f32] = &mut [];
        let mut cur_out: &mut [f32] = &mut [];
        let mut tasks: [[Option<PreservingSegment<'_>>; 3]; MAX_ROW_WORKERS] =
            std::array::from_fn(|_| [None, None, None]);
        for (worker, slot) in tasks[..active_workers].iter_mut().enumerate() {
            for (dst, maybe_slice) in slot.iter_mut().zip(plan[worker].slices) {
                let Some(slice) = maybe_slice else {
                    break;
                };
                let u_seg = take_mut_segment(&mut rest_up, &mut cur_up, slice.len)?;
                let o_seg = take_mut_segment(&mut rest_out, &mut cur_out, slice.len)?;
                *dst = Some(PreservingSegment {
                    gate: &gate[slice.token][slice.start_offset..slice.start_offset + slice.len],
                    up: u_seg,
                    out: o_seg,
                    start_offset: slice.start_offset,
                });
            }
        }
        parallelism.update_chunks(&mut tasks[..active_workers], 1, |_, worker_slice| {
            for segs in worker_slice {
                for seg in segs.iter_mut().flatten() {
                    self.swiglu_hadamard_preserving_block_range(
                        seg.gate,
                        seg.up,
                        seg.out,
                        seg.start_offset,
                        block,
                        signs,
                    )?;
                }
            }
            Ok(())
        })
    }

    fn dispatch_read_tile_blocks(
        self,
        gate: &[Vec<f32>],
        up: &[Vec<f32>],
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        transformed: &mut [Vec<f32>],
    ) -> Result<()> {
        let count = up.len();
        let blocks_per_tok = up[0].len() / block;
        let active_workers = parallelism
            .workers()
            .min(count * blocks_per_tok)
            .min(MAX_ROW_WORKERS);
        let plan = plan_tile_block_ranges(count, blocks_per_tok, block, active_workers)?;
        let mut rest_out = transformed;
        let mut cur_out: &mut [f32] = &mut [];
        let mut tasks: [[Option<ReadOnlySegment<'_>>; 3]; MAX_ROW_WORKERS] =
            std::array::from_fn(|_| [None, None, None]);
        for (worker, slot) in tasks[..active_workers].iter_mut().enumerate() {
            for (dst, maybe_slice) in slot.iter_mut().zip(plan[worker].slices) {
                let Some(slice) = maybe_slice else {
                    break;
                };
                let o_seg = take_mut_segment(&mut rest_out, &mut cur_out, slice.len)?;
                let range = slice.start_offset..slice.start_offset + slice.len;
                *dst = Some(ReadOnlySegment {
                    gate: &gate[slice.token][range.clone()],
                    up: &up[slice.token][range],
                    out: o_seg,
                    start_offset: slice.start_offset,
                });
            }
        }
        parallelism.update_chunks(&mut tasks[..active_workers], 1, |_, worker_slice| {
            for segs in worker_slice {
                for seg in segs.iter_mut().flatten() {
                    self.swiglu_hadamard_read_block_range(
                        seg.gate,
                        seg.up,
                        seg.out,
                        seg.start_offset,
                        block,
                        signs,
                    )?;
                }
            }
            Ok(())
        })
    }

    pub(super) fn swiglu_hadamard_preserving_up_tile_into(
        self,
        gate: &[Vec<f32>],
        up: &mut [Vec<f32>],
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        transformed: &mut [Vec<f32>],
    ) -> Result<()> {
        if up.len() == 1 && gate.len() == 1 && transformed.len() == 1 {
            return self.swiglu_hadamard_preserving_up_into(
                &gate[0],
                &mut up[0],
                block,
                signs,
                parallelism,
                &mut transformed[0],
            );
        }
        let result = (|| {
            let up_len = validate_tile_inputs(gate, up, transformed, block, 16, signs)?;
            for target in &mut *transformed {
                resize_into(up_len, target)?;
            }
            let count = up.len();
            let total_blocks = count * (up_len / block);
            let workers = parallelism.workers();
            if workers > 1 && block >= 256 && total_blocks >= 4 {
                if count < 2 * workers {
                    return self.dispatch_preserving_tile_blocks(
                        gate,
                        &mut *up,
                        block,
                        signs,
                        parallelism,
                        &mut *transformed,
                    );
                }
                return parallelism.update_paired_chunks(
                    &mut *up,
                    1,
                    &mut *transformed,
                    1,
                    |base_tok, up_chunk, out_chunk| {
                        for (offset, (up_out, target)) in
                            up_chunk.iter_mut().zip(out_chunk).enumerate()
                        {
                            self.swiglu_hadamard_preserving_block_range(
                                &gate[base_tok + offset],
                                up_out,
                                target,
                                0,
                                block,
                                signs,
                            )?;
                        }
                        Ok(())
                    },
                );
            }
            for ((up_out, gate_out), target) in up.iter_mut().zip(gate).zip(&mut *transformed) {
                self.swiglu_hadamard_preserving_block_range(
                    gate_out, up_out, target, 0, block, signs,
                )?;
            }
            Ok(())
        })();
        if result.is_err() {
            for target in transformed {
                target.clear();
            }
        }
        result
    }

    pub(super) fn swiglu_hadamard_read_tile_into(
        self,
        gate: &[Vec<f32>],
        up: &[Vec<f32>],
        block: usize,
        signs: Option<&[f32]>,
        parallelism: &RowParallelism,
        transformed: &mut [Vec<f32>],
    ) -> Result<()> {
        if up.len() == 1 && gate.len() == 1 && transformed.len() == 1 {
            let res = self.swiglu_hadamard_read_into_with_parallelism(
                &gate[0],
                &up[0],
                block,
                signs,
                parallelism,
                &mut transformed[0],
            );
            if res.is_err() {
                transformed[0].clear();
            }
            return res;
        }
        let result = (|| {
            let up_len = validate_tile_inputs(gate, up, transformed, block, 1, signs)?;
            for target in &mut *transformed {
                resize_into(up_len, target)?;
            }
            let count = up.len();
            let total_blocks = count * (up_len / block);
            let workers = parallelism.workers();
            if workers > 1 && block >= 256 && total_blocks >= 4 {
                if count < 2 * workers {
                    return self.dispatch_read_tile_blocks(
                        gate,
                        up,
                        block,
                        signs,
                        parallelism,
                        &mut *transformed,
                    );
                }
                return parallelism.update_chunks(&mut *transformed, 1, |base_tok, chunk| {
                    for (offset, target) in chunk.iter_mut().enumerate() {
                        let tok = base_tok + offset;
                        self.swiglu_hadamard_read_block_range(
                            &gate[tok], &up[tok], target, 0, block, signs,
                        )?;
                    }
                    Ok(())
                });
            }
            for ((up_out, gate_out), target) in up.iter().zip(gate).zip(&mut *transformed) {
                self.swiglu_hadamard_read_block_range(
                    gate_out, up_out, target, 0, block, signs,
                )?;
            }
            Ok(())
        })();
        if result.is_err() {
            for target in transformed {
                target.clear();
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::Arithmetic;
    use crate::{Result, kernels::RowParallelism};

    fn sample_vec(len: usize, salt: usize) -> Vec<f32> {
        let pattern = [-0.75_f32, -0.0, 0.25, 0.5, -0.125, 1.0, -0.5, 0.375];
        (0..len)
            .map(|index| pattern[(index * 3 + salt) % pattern.len()])
            .collect()
    }

    fn reference_swiglu_hadamard(
        arithmetic: Arithmetic,
        gate: &[f32],
        up: &[f32],
        block: usize,
        signs: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut expected_up = up.to_vec();
        arithmetic.swiglu_in_place(gate, &mut expected_up)?;
        let mut expected_rot = vec![0.0_f32; up.len()];
        for (block_idx, (src, dst)) in expected_up
            .chunks_exact(block)
            .zip(expected_rot.chunks_exact_mut(block))
            .enumerate()
        {
            let offset = block_idx * block;
            crate::kernels::hadamard_into(src, signs.map(|s| &s[offset..offset + block]), dst)?;
        }
        Ok((expected_up, expected_rot))
    }

    fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        assert_eq!(
            actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            expected.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            "{label}: bit mismatch",
        );
    }

    fn verify_single_pass_case(
        arithmetic: Arithmetic,
        workers: usize,
        width: usize,
        block: usize,
        count: usize,
        with_signs: bool,
    ) -> Result<()> {
        let parallelism = RowParallelism::new(workers)?;
        let gate: Vec<Vec<f32>> = (0..count).map(|t| sample_vec(width, t + 1)).collect();
        let original_up: Vec<Vec<f32>> = (0..count).map(|t| sample_vec(width, t + 11)).collect();
        let signs_buf: Vec<f32> = (0..width)
            .map(|i| if i % 5 == 0 { -1.0 } else { 1.0 })
            .collect();
        let signs = with_signs.then_some(signs_buf.as_slice());

        let expected: Vec<(Vec<f32>, Vec<f32>)> = gate
            .iter()
            .zip(&original_up)
            .map(|(g, u)| reference_swiglu_hadamard(arithmetic, g, u, block, signs))
            .collect::<Result<Vec<_>>>()?;

        let read_up = original_up.clone();
        let mut read_transformed = vec![Vec::new(); count];
        arithmetic.swiglu_hadamard_read_tile_into(
            &gate,
            &read_up,
            block,
            signs,
            &parallelism,
            &mut read_transformed,
        )?;
        for (tok, ((up_actual, up_orig), (rot_actual, (_, rot_exp)))) in read_up
            .iter()
            .zip(&original_up)
            .zip(read_transformed.iter().zip(&expected))
            .enumerate()
        {
            assert_bits_eq(up_actual, up_orig, &format!("read-only up tok={tok}"));
            assert_bits_eq(rot_actual, rot_exp, &format!("read-only rot tok={tok}"));
        }

        let mut preserved_up = original_up.clone();
        let mut preserved_transformed = vec![Vec::new(); count];
        arithmetic.swiglu_hadamard_preserving_up_tile_into(
            &gate,
            &mut preserved_up,
            block,
            signs,
            &parallelism,
            &mut preserved_transformed,
        )?;
        for (tok, ((up_actual, rot_actual), (up_exp, rot_exp))) in preserved_up
            .iter()
            .zip(&preserved_transformed)
            .zip(&expected)
            .enumerate()
        {
            assert_bits_eq(up_actual, up_exp, &format!("preserving up tok={tok}"));
            assert_bits_eq(rot_actual, rot_exp, &format!("preserving rot tok={tok}"));
        }
        Ok(())
    }

    #[test]
    fn fused_ffn_swiglu_hadamard_single_pass_matches_separate_zero_ulp() -> Result<()> {
        let worker_counts: &[usize] = if cfg!(feature = "parallel-rows") {
            &[1, 4]
        } else {
            &[1]
        };
        for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
            for &workers in worker_counts {
                for (width, block) in [(4_096, 1_024), (17_408, 1_024)] {
                    for count in [1_usize, 2, 3, 5] {
                        for with_signs in [false, true] {
                            verify_single_pass_case(
                                arithmetic,
                                workers,
                                width,
                                block,
                                count,
                                with_signs,
                            )?;
                        }
                    }
                }
            }

            let gate = vec![sample_vec(2_048, 3), sample_vec(2_048, 5)];
            let original_up = vec![sample_vec(2_048, 7), sample_vec(2_048, 9)];
            let mut bad_signs = vec![1.0_f32; 2_048];
            bad_signs[1_536] = f32::NAN;

            let mut read_transformed = vec![vec![1.0_f32; 4]; 2];
            assert!(
                arithmetic
                    .swiglu_hadamard_read_tile_into(
                        &gate,
                        &original_up,
                        1_024,
                        Some(&bad_signs),
                        &RowParallelism::default(),
                        &mut read_transformed,
                    )
                    .is_err()
            );
            assert!(read_transformed.iter().all(Vec::is_empty));

            let mut preserved_up = original_up.clone();
            let mut preserved_transformed = vec![vec![1.0_f32; 4]; 2];
            assert!(
                arithmetic
                    .swiglu_hadamard_preserving_up_tile_into(
                        &gate,
                        &mut preserved_up,
                        1_024,
                        Some(&bad_signs),
                        &RowParallelism::default(),
                        &mut preserved_transformed,
                    )
                    .is_err()
            );
            assert!(preserved_transformed.iter().all(Vec::is_empty));
        }
        Ok(())
    }
}
