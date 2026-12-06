//! Exact two-row temporal pipeline for pinned recurrent prompt tiles.
//!
//! A token's FMA update and query dot share the same loaded state as the
//! following token's separately rounded decay and key dot. Two rows keep
//! the two independent four-register trees per row within the register budget.
//! The defensive path stages eight rows; graph work remains private until layer commit.

use fearless_simd::{Neon, f32x4, mask32x4, prelude::*};

use super::super::ChunkTokenInput;

type Block = [f32x4<Neon>; 4];
type Pair<const BLOCKS: usize> = [[Block; BLOCKS]; 2];

// The defensive row API keeps SIMD scratch until all eight rows succeed.
// Graph deltas are already disposable, so they can be the temporal workspace.
// Monomorphization keeps these policies separate, including the finite check.
trait PairWork {
    fn read(&self, neon: Neon, row: usize, block: usize, lane: usize) -> f32x4<Neon>;
    fn write(&mut self, row: usize, block: usize, lane: usize, value: f32x4<Neon>);
}

impl<const BLOCKS: usize> PairWork for Pair<BLOCKS> {
    #[inline]
    fn read(&self, _neon: Neon, row: usize, block: usize, lane: usize) -> f32x4<Neon> {
        self[row][block][lane]
    }

    #[inline]
    fn write(&mut self, row: usize, block: usize, lane: usize, value: f32x4<Neon>) {
        self[row][block][lane] = value;
    }
}

impl PairWork for [&mut [[f32; 4]]; 2] {
    #[inline]
    fn read(&self, neon: Neon, row: usize, block: usize, lane: usize) -> f32x4<Neon> {
        f32x4::from_slice(neon, &self[row][block * 4 + lane])
    }

    #[inline]
    fn write(&mut self, row: usize, block: usize, lane: usize, value: f32x4<Neon>) {
        value.store_slice(&mut self[row][block * 4 + lane]);
    }
}

#[inline]
fn reduce(sums: [Block; 2]) -> Option<[f32; 2]> {
    let dots = sums.map(|[a, b, c, d]| ((a + c) + (b + d)).reduce_sum());
    dots.iter().all(|dot| dot.is_finite()).then_some(dots)
}

#[inline]
fn first_key_dot<W: PairWork>(
    neon: Neon,
    previous: [&[f32]; 2],
    work: &mut W,
    input: ChunkTokenInput<'_>,
) -> Option<[f32; 2]> {
    let mut sums = [[f32x4::splat(neon, 0.0); 4]; 2];
    let decay = f32x4::splat(neon, input.decay);
    for (block, ((key, row0), row1)) in input
        .key
        .as_chunks::<16>()
        .0
        .iter()
        .zip(previous[0].as_chunks::<16>().0)
        .zip(previous[1].as_chunks::<16>().0)
        .enumerate()
    {
        for (lane, key) in key.as_chunks::<4>().0.iter().enumerate() {
            let key = f32x4::from_slice(neon, key);
            let offset = lane * 4;
            for (row, source) in [row0, row1].into_iter().enumerate() {
                let decayed = f32x4::from_slice(neon, &source[offset..offset + 4]) * decay;
                work.write(row, block, lane, decayed);
                sums[row][lane] = decayed.mul_add_precise(key, sums[row][lane]);
            }
        }
    }
    reduce(sums)
}

/// When `NEXT` is true, publish the next *decayed* state to private work,
/// simultaneously computing the current query and next key reductions.
/// The final pass publishes the ordinary (undecayed) state. Keeping NEXT a
/// constant eliminates next-token input accesses on the final pass.
#[inline]
fn advance_pair<const NEXT: bool, const CHECK_CELLS: bool, W: PairWork>(
    neon: Neon,
    work: &mut W,
    input: ChunkTokenInput<'_>,
    next: ChunkTokenInput<'_>,
    scales: [f32; 2],
    finite: &mut mask32x4<Neon>,
) -> Option<([f32; 2], [f32; 2])> {
    let zero = f32x4::splat(neon, 0.0);
    let mut query_sum = [[zero; 4]; 2];
    let mut next_sum = [[zero; 4]; 2];
    let scales = scales.map(|scale| f32x4::splat(neon, scale));
    let next_decay = f32x4::splat(neon, next.decay);
    for (block, (key, query)) in input
        .key
        .as_chunks::<16>()
        .0
        .iter()
        .zip(input.query.as_chunks::<16>().0)
        .enumerate()
    {
        for (lane, (key, query)) in key
            .as_chunks::<4>()
            .0
            .iter()
            .zip(query.as_chunks::<4>().0)
            .enumerate()
        {
            let key = f32x4::from_slice(neon, key);
            let query = f32x4::from_slice(neon, query);
            let next_key = if NEXT {
                let start = block * 16 + lane * 4;
                f32x4::from_slice(neon, &next.key[start..start + 4])
            } else {
                zero
            };
            for (row, ((query_sum, next_sum), scale)) in query_sum
                .iter_mut()
                .zip(&mut next_sum)
                .zip(scales)
                .enumerate()
            {
                let updated = scale.mul_add_precise(key, work.read(neon, row, block, lane));
                if CHECK_CELLS {
                    *finite &= updated.is_finite();
                }
                query_sum[lane] = updated.mul_add_precise(query, query_sum[lane]);
                let stored = if NEXT {
                    let decayed = updated * next_decay;
                    next_sum[lane] = decayed.mul_add_precise(next_key, next_sum[lane]);
                    decayed
                } else {
                    updated
                };
                work.write(row, block, lane, stored);
            }
        }
    }
    let query_dots = reduce(query_sum)?;
    let next_dots = if NEXT { reduce(next_sum)? } else { [0.0; 2] };
    Some((query_dots, next_dots))
}

/// Admission (nonempty tiles, equal vector widths, complete 16-cell blocks,
/// row and block capacity) belongs to the existing eight-row callers.
pub(super) fn run_pair<const BLOCKS: usize>(
    neon: Neon,
    previous: [&[f32]; 2],
    work: &mut Pair<BLOCKS>,
    inputs: &[ChunkTokenInput<'_>],
    row: usize,
    stage: impl FnMut(usize, [f32; 2]),
) -> bool {
    run_pair_work::<true, _>(neon, previous, work, inputs, row, stage)
}

/// The admitted graph-only path may dirty both destinations on failure.
/// Every updated cell participates in the complete query dot: a nonfinite
/// cell yields a nonfinite product even if its query operand is zero, and
/// subsequent FMAs and the same reduction tree cannot recover a finite sum.
/// Checking the query dot thus proves the same cell predicate without an
/// independent mask reduction. The caller retains immutable rows for replay.
pub(super) fn run_pair_provisional(
    neon: Neon,
    previous: [&[f32]; 2],
    states: [&mut [f32]; 2],
    inputs: &[ChunkTokenInput<'_>],
    row: usize,
    stage: impl FnMut(usize, [f32; 2]),
) -> bool {
    let mut work = states.map(|state| state.as_chunks_mut::<4>().0);
    run_pair_work::<false, _>(neon, previous, &mut work, inputs, row, stage)
}

#[inline]
fn run_pair_work<const CHECK_CELLS: bool, W: PairWork>(
    neon: Neon,
    previous: [&[f32]; 2],
    work: &mut W,
    inputs: &[ChunkTokenInput<'_>],
    row: usize,
    mut stage: impl FnMut(usize, [f32; 2]),
) -> bool {
    let Some(mut dots) = first_key_dot(neon, previous, work, inputs[0]) else {
        return false;
    };
    let mut finite = f32x4::splat(neon, 0.0).is_finite();
    for (token, &input) in inputs.iter().enumerate() {
        let scales = std::array::from_fn(|r| (input.value[row + r] - dots[r]) * input.beta);
        let result = if let Some(&next) = inputs.get(token + 1) {
            advance_pair::<true, CHECK_CELLS, _>(neon, work, input, next, scales, &mut finite)
        } else {
            advance_pair::<false, CHECK_CELLS, _>(neon, work, input, input, scales, &mut finite)
        };
        let Some((query_dots, next_dots)) = result else {
            return false;
        };
        stage(token, query_dots);
        dots = next_dots;
    }
    !CHECK_CELLS || finite.all_true()
}
