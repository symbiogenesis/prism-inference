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

// Keep one 16-cell block per row across temporal steps. Only the other
// blocks use the caller's provisional matrix as inter-token workspace.
// The first key pass initializes every retained lane from committed rows.
struct ProvisionalPair<'a> {
    first: [Block; 2],
    rows: [&'a mut [[[f32; 4]; 4]]; 2],
}

impl PairWork for ProvisionalPair<'_> {
    #[inline]
    fn read(&self, neon: Neon, row: usize, block: usize, lane: usize) -> f32x4<Neon> {
        if block == 0 {
            self.first[row][lane]
        } else {
            f32x4::from_slice(neon, &self.rows[row][block][lane])
        }
    }

    #[inline]
    fn write(&mut self, row: usize, block: usize, lane: usize, value: f32x4<Neon>) {
        if block == 0 {
            self.first[row][lane] = value;
        } else {
            value.store_slice(&mut self.rows[row][block][lane]);
        }
    }
}

#[inline]
fn reduce(sums: [Block; 2]) -> Option<[f32; 2]> {
    let dots = sums.map(|[a, b, c, d]| ((a + c) + (b + d)).reduce_sum());
    dots.iter().all(|dot| dot.is_finite()).then_some(dots)
}

// Keep the pinned (0+2)+(1+3) register tree, then sum adjacent lanes twice.
// The result holds both current query dots and both next key dots in order.
#[inline]
fn reduce_four(query: [Block; 2], next: [Block; 2]) -> f32x4<Neon> {
    let combine = |[a, b, c, d]: Block| (a + c) + (b + d);
    let adjacent = |pair: [Block; 2]| {
        let [left, right] = pair.map(combine);
        left.unzip_low(right) + left.unzip_high(right)
    };
    let q = adjacent(query);
    let k = adjacent(next);
    q.unzip_low(k) + q.unzip_high(k)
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
    let mut blocks = input
        .key
        .as_chunks::<16>()
        .0
        .iter()
        .zip(input.query.as_chunks::<16>().0)
        .zip(next.key.as_chunks::<16>().0);
    let mut advance = |block: usize, key: &[f32; 16], query: &[f32; 16], next_key: &[f32; 16]| {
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
                f32x4::from_slice(neon, &next_key.as_chunks::<4>().0[lane])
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
    };
    // Peel the retained block so neither storage selection nor a first-block
    // comparison is needed inside the remaining vector loop.
    if !CHECK_CELLS {
        let ((key, query), next_key) = blocks.next()?;
        advance(0, key, query, next_key);
    }
    for (index, ((key, query), next_key)) in blocks.enumerate() {
        advance(index + usize::from(!CHECK_CELLS), key, query, next_key);
    }
    // Provisional state and output are disposable. Accumulate all four
    // predicates, including query-only overflow that may disappear on the
    // next token. Only reduce the mask when this pair finishes. The staged
    // defensive path retains its immediate dot checks and cell mask.
    if NEXT && !CHECK_CELLS {
        let dots = reduce_four(query_sum, next_sum);
        *finite &= dots.is_finite();
        let [q0, q1, k0, k1] = dots.to_array();
        return Some(([q0, q1], [k0, k1]));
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
    let mut work = ProvisionalPair {
        first: [[f32x4::splat(neon, 0.0); 4]; 2],
        rows: states.map(|state| state.as_chunks_mut::<4>().0.as_chunks_mut::<4>().0),
    };
    if !run_pair_work::<false, _>(neon, previous, &mut work, inputs, row, stage) {
        return false;
    }
    for (first, dest) in work.first.into_iter().zip(work.rows) {
        for (value, slot) in first.into_iter().zip(&mut dest[0]) {
            value.store_slice(slot);
        }
    }
    true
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
    finite.all_true()
}
