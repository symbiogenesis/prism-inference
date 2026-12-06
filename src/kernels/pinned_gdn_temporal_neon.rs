//! Exact two-row temporal pipeline for pinned recurrent prompt tiles.
//!
//! A token's FMA update and query dot share the same loaded state as the
//! following token's separately rounded decay and key dot. Two rows keep
//! the two independent four-register trees per row within the register budget.
//! All work and outputs are private until the caller's eight-row publication.

use fearless_simd::{Neon, f32x4, mask32x4, prelude::*};

use super::super::ChunkTokenInput;

type Block = [f32x4<Neon>; 4];
type Pair<const BLOCKS: usize> = [[Block; BLOCKS]; 2];

#[inline]
fn reduce(sums: [Block; 2]) -> Option<[f32; 2]> {
    let dots = sums.map(|[a, b, c, d]| ((a + c) + (b + d)).reduce_sum());
    dots.iter().all(|dot| dot.is_finite()).then_some(dots)
}

#[inline]
fn first_key_dot<const BLOCKS: usize>(
    neon: Neon,
    previous: [&[f32]; 2],
    work: &mut Pair<BLOCKS>,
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
                work[row][block][lane] = decayed;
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
fn advance_pair<const BLOCKS: usize, const NEXT: bool>(
    neon: Neon,
    work: &mut Pair<BLOCKS>,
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
            for (((row, query_sum), next_sum), scale) in work
                .iter_mut()
                .zip(&mut query_sum)
                .zip(&mut next_sum)
                .zip(scales)
            {
                let updated = scale.mul_add_precise(key, row[block][lane]);
                *finite &= updated.is_finite();
                query_sum[lane] = updated.mul_add_precise(query, query_sum[lane]);
                if NEXT {
                    let decayed = updated * next_decay;
                    next_sum[lane] = decayed.mul_add_precise(next_key, next_sum[lane]);
                    row[block][lane] = decayed;
                } else {
                    row[block][lane] = updated;
                }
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
    mut stage: impl FnMut(usize, [f32; 2]),
) -> bool {
    let Some(mut dots) = first_key_dot(neon, previous, work, inputs[0]) else {
        return false;
    };
    let mut finite = f32x4::splat(neon, 0.0).is_finite();
    for (token, &input) in inputs.iter().enumerate() {
        let scales = std::array::from_fn(|r| (input.value[row + r] - dots[r]) * input.beta);
        let result = if let Some(&next) = inputs.get(token + 1) {
            advance_pair::<BLOCKS, true>(neon, work, input, next, scales, &mut finite)
        } else {
            advance_pair::<BLOCKS, false>(neon, work, input, input, scales, &mut finite)
        };
        let Some((query_dots, next_dots)) = result else {
            return false;
        };
        stage(token, query_dots);
        dots = next_dots;
    }
    finite.all_true()
}
