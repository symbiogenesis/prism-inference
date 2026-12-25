//! Opt-in bounded triangular GDN chunks; no cumulative-decay division.

use super::{TileReuse, TiledPrefill, project_tile, project_tile_pair};
use crate::graph::{
    ActiveAdapters, Arithmetic, BlockHadamard, Geometry, LayerDelta, LayerState,
    RecurrentAttention, Transforms, checked_product, copy_into, finite, l2_norm, resize_into,
    sigmoid, small_float,
};
use crate::kernels::pinned_gdn::{ChunkTokenInput, StateStepInput};
use crate::kernels::{
    RmsNormWeights, RowParallelism, add_scaled_slice_in_place, gdn_wy_update_eight_rows,
    gdn_wy_update_four_rows, scale_slice_into,
};
use crate::model::lora::Scratch as AdapterScratch;
use crate::{Result, invalid};

#[cfg(test)]
#[path = "prefill_gdn_exact_tests.rs"]
mod exact_tests;

#[cfg(test)]
fn chunkwise_head(
    arithmetic: Arithmetic,
    previous: &[f32],
    inputs: &[ChunkTokenInput<'_>],
    matrix: &mut [f32],
    output: &mut Vec<f32>,
) -> Result<()> {
    let Some(first) = inputs.first() else {
        return Err(invalid("empty GDN chunk"));
    };
    let width = first.key.len();
    let count = inputs.len();
    resize_into(
        count
            .checked_mul(width)
            .ok_or_else(|| invalid("GDN chunk output overflow"))?,
        output,
    )?;
    chunkwise_head_into(arithmetic, previous, inputs, None, matrix, output)
}

const WY_CHUNK_TOKENS: usize = 32;
const KEY_DOT_CHUNK_LEN: usize = WY_CHUNK_TOKENS * WY_CHUNK_TOKENS;
const GDN_INPUT_CAPACITY: usize = if crate::kernels::prefill::MAX_TILE_TOKENS > 64 {
    crate::kernels::prefill::MAX_TILE_TOKENS
} else {
    64
};

const fn key_dot_len(count: usize) -> usize {
    let tail = count % WY_CHUNK_TOKENS;
    (count / WY_CHUNK_TOKENS) * KEY_DOT_CHUNK_LEN + tail * tail
}

fn key_dot_chunks(
    count: usize,
) -> impl Iterator<Item = (std::ops::Range<usize>, std::ops::Range<usize>)> {
    (0..count).step_by(WY_CHUNK_TOKENS).map(move |start| {
        let end = (start + WY_CHUNK_TOKENS).min(count);
        (start..end, key_dot_len(start)..key_dot_len(end))
    })
}

std::thread_local! {
    static WORKER_CARRY_STATE: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn with_worker_carry_state<R>(f: impl FnOnce(&mut Vec<f32>) -> R) -> R {
    WORKER_CARRY_STATE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = Vec::new();
            f(&mut fallback)
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Sub-chunk GDN tiles larger than 32 tokens into <=32-token WY chunks with one ping-pong carry buffer."
)]
fn chunkwise_head_subchunks_into(
    arithmetic: Arithmetic,
    previous: &[f32],
    inputs: &[ChunkTokenInput<'_>],
    key_dots: Option<&[f32]>,
    width: usize,
    carry_state: &mut Vec<f32>,
    matrix: &mut [f32],
    output: &mut [f32],
) -> Result<()> {
    let count = inputs.len();
    if count <= WY_CHUNK_TOKENS {
        return chunkwise_head_into(arithmetic, previous, inputs, key_dots, matrix, output);
    }
    if key_dots.is_some_and(|dots| dots.len() != key_dot_len(count)) {
        return Err(invalid("invalid GDN shared key dot geometry"));
    }
    let state_len = matrix.len();
    resize_into(state_len, carry_state)?;
    let num_chunks = count.div_ceil(WY_CHUNK_TOKENS);
    let mut prev_in_matrix = false;
    for (chunk_idx, (tokens, dot_range)) in key_dot_chunks(count).enumerate() {
        let chunk_out = &mut output[tokens.start * width..tokens.end * width];
        let chunk_inputs = &inputs[tokens];
        let chunk_dots = key_dots.map(|dots| &dots[dot_range]);
        let write_to_matrix = (num_chunks - 1 - chunk_idx).is_multiple_of(2);
        if chunk_idx == 0 {
            if write_to_matrix {
                chunkwise_head_into(
                    arithmetic,
                    previous,
                    chunk_inputs,
                    chunk_dots,
                    matrix,
                    chunk_out,
                )?;
            } else {
                chunkwise_head_into(
                    arithmetic,
                    previous,
                    chunk_inputs,
                    chunk_dots,
                    carry_state,
                    chunk_out,
                )?;
            }
        } else if prev_in_matrix {
            chunkwise_head_into(
                arithmetic,
                matrix,
                chunk_inputs,
                chunk_dots,
                carry_state,
                chunk_out,
            )?;
        } else {
            chunkwise_head_into(
                arithmetic,
                carry_state,
                chunk_inputs,
                chunk_dots,
                matrix,
                chunk_out,
            )?;
        }
        prev_in_matrix = write_to_matrix;
    }
    Ok(())
}

fn fill_key_dots_from_token_major(
    arithmetic: Arithmetic,
    mixed: &[Vec<f32>],
    key_width: usize,
    width: usize,
    key_head: usize,
    dots: &mut [f32],
) -> Result<()> {
    let q_range = key_head * width..(key_head + 1) * width;
    let k_range = key_width + key_head * width..key_width + (key_head + 1) * width;
    fill_key_dots(
        arithmetic,
        mixed.len(),
        |token| &mixed[token][q_range.clone()],
        |token| &mixed[token][k_range.clone()],
        dots,
    )
}

fn fill_key_dots_from_head_major(
    arithmetic: Arithmetic,
    q_head: &[f32],
    k_head: &[f32],
    count: usize,
    width: usize,
    dots: &mut [f32],
) -> Result<()> {
    fill_key_dots(
        arithmetic,
        count,
        |token| &q_head[token * width..(token + 1) * width],
        |token| &k_head[token * width..(token + 1) * width],
        dots,
    )
}

// Token t owns t + 1 query dots followed by t key dots. Its row starts at t²,
// and a chunk of n tokens occupies exactly n² floats.
fn fill_key_dots<'a>(
    arithmetic: Arithmetic,
    count: usize,
    query_at: impl Fn(usize) -> &'a [f32],
    key_at: impl Fn(usize) -> &'a [f32],
    dots: &mut [f32],
) -> Result<()> {
    for token in 0..count {
        let (query_dots, key_dots) =
            dots[token * token..(token + 1) * (token + 1)].split_at_mut(token + 1);
        let query_token = query_at(token);
        let key_token = key_at(token);
        let eight_blocks = token / 8;
        for b in 0..eight_blocks {
            let p = b * 8;
            let keys = std::array::from_fn(|i| key_at(p + i));
            let pairs = arithmetic.gdn_dot_pair_eight_rows(keys, query_token, key_token)?;
            for (i, &(q_dot, k_dot)) in pairs.iter().enumerate() {
                query_dots[p + i] = q_dot;
                key_dots[p + i] = k_dot;
            }
        }
        let four_blocks = token / 4;
        for b in (eight_blocks * 2)..four_blocks {
            let p = b * 4;
            let keys = std::array::from_fn(|i| key_at(p + i));
            let pairs = arithmetic.gdn_dot_pair_four_rows(keys, query_token, key_token)?;
            for (i, &(q_dot, k_dot)) in pairs.iter().enumerate() {
                query_dots[p + i] = q_dot;
                key_dots[p + i] = k_dot;
            }
        }
        for prior in (four_blocks * 4)..token {
            let (q_dot, k_dot) = arithmetic.gdn_dot_pair(key_at(prior), query_token, key_token)?;
            query_dots[prior] = q_dot;
            key_dots[prior] = k_dot;
        }
        query_dots[token] = arithmetic.gdn_dot(key_token, query_token)?;
    }
    Ok(())
}

fn sequential_head_into(
    arithmetic: Arithmetic,
    previous: &[f32],
    inputs: &[ChunkTokenInput<'_>],
    matrix: &mut [f32],
    output: &mut [f32],
) -> Result<()> {
    let Some(first) = inputs.first() else {
        return Err(invalid("empty GDN chunk"));
    };
    let width = first.key.len();
    let scale = 1.0 / small_float(width)?.sqrt();
    if matches!(arithmetic, Arithmetic::PinnedSwift)
        // Both destinations are graph scratch; the layer commits them only
        // after all heads, downstream projection and cancellation checks pass.
        && let Some(result) = crate::kernels::pinned_gdn::try_step_head_tokens_provisional(
            previous, matrix, inputs, scale, output,
        )
    {
        return result;
    }
    let row_count = previous.len() / width;
    let eight_row_blocks = row_count / 8;
    for block_idx in 0..eight_row_blocks {
        let r = block_idx * 8;
        let prev_rows: [&[f32]; 8] =
            std::array::from_fn(|i| &previous[(r + i) * width..(r + i + 1) * width]);
        let state_slice = &mut matrix[r * width..(r + 8) * width];
        let (h0, h1) = state_slice.split_at_mut(4 * width);
        let (s01, s23) = h0.split_at_mut(2 * width);
        let (s45, s67) = h1.split_at_mut(2 * width);
        let (s0, s1) = s01.split_at_mut(width);
        let (s2, s3) = s23.split_at_mut(width);
        let (s4, s5) = s45.split_at_mut(width);
        let (s6, s7) = s67.split_at_mut(width);
        arithmetic.gdn_step_eight_rows_tokens_from(
            prev_rows,
            [s0, s1, s2, s3, s4, s5, s6, s7],
            inputs,
            r,
            width,
            scale,
            output,
        )?;
    }
    let four_row_blocks = row_count / 4;
    for block_idx in (eight_row_blocks * 2)..four_row_blocks {
        let r = block_idx * 4;
        let prev_rows = [
            &previous[r * width..(r + 1) * width],
            &previous[(r + 1) * width..(r + 2) * width],
            &previous[(r + 2) * width..(r + 3) * width],
            &previous[(r + 3) * width..(r + 4) * width],
        ];
        let state_slice = &mut matrix[r * width..(r + 4) * width];
        let (s01, s23) = state_slice.split_at_mut(2 * width);
        let (s0, s1) = s01.split_at_mut(width);
        let (s2, s3) = s23.split_at_mut(width);
        arithmetic.gdn_step_four_rows_tokens_from(
            prev_rows,
            [s0, s1, s2, s3],
            inputs,
            r,
            width,
            scale,
            output,
        )?;
    }
    for r in (four_row_blocks * 4)..row_count {
        let prev_row = &previous[r * width..(r + 1) * width];
        let state_row = &mut matrix[r * width..(r + 1) * width];
        arithmetic
            .gdn_step_row_tokens_from(prev_row, state_row, inputs, r, width, scale, output)?;
    }
    Ok(())
}

#[expect(
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    reason = "Passes precomputed triangular WY tables and preserves exact separate FP32 multiply/add rounding."
)]
fn chunkwise_eight_rows_scalar(
    arithmetic: Arithmetic,
    dot_states: Option<&[&[f32]; 8]>,
    inputs: &[ChunkTokenInput<'_>],
    cumulative: &[f32; 32],
    cross_key: &[[f32; 32]; 32],
    cross_query: &[[f32; 32]; 32],
    last_products: &[f32; 32],
    base_row: usize,
    width: usize,
    scale: f32,
    output: &mut [f32],
    scaled_deltas: &mut [[f32; 8]; 32],
) -> Result<()> {
    let count = inputs.len();
    let mut deltas = [[0.0_f32; 32]; 8];
    for token in 0..count {
        let pairs = match dot_states {
            Some(states) => arithmetic.gdn_dot_pair_eight_rows(
                *states,
                inputs[token].key,
                inputs[token].query,
            )?,
            None => [(0.0, 0.0); 8],
        };
        let cum = cumulative[token];
        let beta = inputs[token].beta;
        let out_base = token * width + base_row;
        for sub in 0..8 {
            let (key_dot, query_dot) = pairs[sub];
            let mut predicted = cum * key_dot;
            for (prior, &delta) in deltas[sub][..token].iter().enumerate() {
                predicted += cross_key[token][prior] * delta;
            }
            deltas[sub][token] = (inputs[token].value[base_row + sub] - predicted) * beta;
            scaled_deltas[token][sub] = last_products[token] * deltas[sub][token];
            let mut value = cum * query_dot;
            for (prior, &delta) in deltas[sub][..=token].iter().enumerate() {
                value += cross_query[token][prior] * delta;
            }
            output[out_base + sub] = value * scale;
        }
    }
    Ok(())
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn collect_eight_row_state_dots(
    arithmetic: Arithmetic,
    states: [&[f32]; 8],
    inputs: &[ChunkTokenInput<'_>],
    key_dots: &mut [[f32; 8]; 32],
    query_dots: &mut [[f32; 8]; 32],
) -> Result<()> {
    match arithmetic {
        Arithmetic::PinnedSwift => {
            let count = inputs.len();
            let mut pairs = [(&[][..], &[][..]); 32];
            for (slot, input) in pairs[..count].iter_mut().zip(inputs) {
                *slot = (input.key, input.query);
            }
            crate::kernels::pinned_gdn::dot_pair_eight_rows_token_major(
                states,
                &pairs[..count],
                key_dots,
                query_dots,
            )
        }
        Arithmetic::Source => {
            for (token, input) in inputs.iter().enumerate() {
                let pairs = arithmetic.gdn_dot_pair_eight_rows(states, input.key, input.query)?;
                for row in 0..8 {
                    key_dots[token][row] = pairs[row].0;
                    query_dots[token][row] = pairs[row].1;
                }
            }
            Ok(())
        }
    }
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn dot_two_rows_three_vectors_and_stage<const BLOCKS: usize>(
    neon: fearless_simd::Neon,
    states: [&[f32]; 2],
    staged: &mut [[[fearless_simd::f32x4<fearless_simd::Neon>; 4]; BLOCKS]; 2],
    vectors: [&[f32]; 3],
) -> [[f32; 3]; 2] {
    use fearless_simd::{f32x4, prelude::*};

    let [left, right] = states.map(|row| row.as_chunks::<16>().0);
    let [a, b, c] = vectors.map(|row| row.as_chunks::<16>().0);
    let mut sums = [[[f32x4::splat(neon, 0.0); 4]; 3]; 2];
    for (blk, ((((left_blk, right_blk), a_blk), b_blk), c_blk)) in
        left.iter().zip(right).zip(a).zip(b).zip(c).enumerate()
    {
        for lane in 0..4 {
            let start = lane * 4;
            let end = start + 4;
            let l_vec = f32x4::from_slice(neon, &left_blk[start..end]);
            let r_vec = f32x4::from_slice(neon, &right_blk[start..end]);
            staged[0][blk][lane] = l_vec;
            staged[1][blk][lane] = r_vec;
            let va = f32x4::from_slice(neon, &a_blk[start..end]);
            let vb = f32x4::from_slice(neon, &b_blk[start..end]);
            let vc = f32x4::from_slice(neon, &c_blk[start..end]);
            sums[0][0][lane] = l_vec.mul_add_precise(va, sums[0][0][lane]);
            sums[1][0][lane] = r_vec.mul_add_precise(va, sums[1][0][lane]);
            sums[0][1][lane] = l_vec.mul_add_precise(vb, sums[0][1][lane]);
            sums[1][1][lane] = r_vec.mul_add_precise(vb, sums[1][1][lane]);
            sums[0][2][lane] = l_vec.mul_add_precise(vc, sums[0][2][lane]);
            sums[1][2][lane] = r_vec.mul_add_precise(vc, sums[1][2][lane]);
        }
    }
    sums.map(|row| row.map(|[p, q, r, s]| ((p + r) + (q + s)).reduce_sum()))
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn dot_two_rows_three_vectors_from_staged<const BLOCKS: usize>(
    neon: fearless_simd::Neon,
    staged: &[[[fearless_simd::f32x4<fearless_simd::Neon>; 4]; BLOCKS]; 2],
    vectors: [&[f32]; 3],
    blocks: usize,
) -> [[f32; 3]; 2] {
    use fearless_simd::{f32x4, prelude::*};

    let [a, b, c] = vectors.map(|row| row.as_chunks::<16>().0);
    let mut sums = [[[f32x4::splat(neon, 0.0); 4]; 3]; 2];
    for (blk, ((a_blk, b_blk), c_blk)) in a.iter().zip(b).zip(c).enumerate().take(blocks) {
        let s0 = &staged[0][blk];
        let s1 = &staged[1][blk];
        for lane in 0..4 {
            let start = lane * 4;
            let end = start + 4;
            let l_vec = s0[lane];
            let r_vec = s1[lane];
            let va = f32x4::from_slice(neon, &a_blk[start..end]);
            let vb = f32x4::from_slice(neon, &b_blk[start..end]);
            let vc = f32x4::from_slice(neon, &c_blk[start..end]);
            sums[0][0][lane] = l_vec.mul_add_precise(va, sums[0][0][lane]);
            sums[1][0][lane] = r_vec.mul_add_precise(va, sums[1][0][lane]);
            sums[0][1][lane] = l_vec.mul_add_precise(vb, sums[0][1][lane]);
            sums[1][1][lane] = r_vec.mul_add_precise(vb, sums[1][1][lane]);
            sums[0][2][lane] = l_vec.mul_add_precise(vc, sums[0][2][lane]);
            sums[1][2][lane] = r_vec.mul_add_precise(vc, sums[1][2][lane]);
        }
    }
    sums.map(|row| row.map(|[p, q, r, s]| ((p + r) + (q + s)).reduce_sum()))
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn dot_pair_two_rows_and_stage<const BLOCKS: usize>(
    neon: fearless_simd::Neon,
    states: [&[f32]; 2],
    staged: &mut [[[fearless_simd::f32x4<fearless_simd::Neon>; 4]; BLOCKS]; 2],
    first: &[f32],
    second: &[f32],
) -> [(f32, f32); 2] {
    use fearless_simd::{f32x4, prelude::*};

    let [st0, st1] = states.map(|row| row.as_chunks::<16>().0);
    let first_blks = first.as_chunks::<16>().0;
    let second_blks = second.as_chunks::<16>().0;
    let mut f = [[f32x4::splat(neon, 0.0); 4]; 2];
    let mut s = [[f32x4::splat(neon, 0.0); 4]; 2];
    for (blk, (((f_blk, s_blk), st0_blk), st1_blk)) in first_blks
        .iter()
        .zip(second_blks)
        .zip(st0)
        .zip(st1)
        .enumerate()
    {
        for lane in 0..4 {
            let start = lane * 4;
            let end = start + 4;
            let v0 = f32x4::from_slice(neon, &st0_blk[start..end]);
            let v1 = f32x4::from_slice(neon, &st1_blk[start..end]);
            staged[0][blk][lane] = v0;
            staged[1][blk][lane] = v1;
            let k = f32x4::from_slice(neon, &f_blk[start..end]);
            let q = f32x4::from_slice(neon, &s_blk[start..end]);
            f[0][lane] = v0.mul_add_precise(k, f[0][lane]);
            s[0][lane] = v0.mul_add_precise(q, s[0][lane]);
            f[1][lane] = v1.mul_add_precise(k, f[1][lane]);
            s[1][lane] = v1.mul_add_precise(q, s[1][lane]);
        }
    }
    std::array::from_fn(|r| {
        (
            ((f[r][0] + f[r][2]) + (f[r][1] + f[r][3])).reduce_sum(),
            ((s[r][0] + s[r][2]) + (s[r][1] + s[r][3])).reduce_sum(),
        )
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn dot_pair_two_rows_from_staged<const BLOCKS: usize>(
    neon: fearless_simd::Neon,
    staged: &[[[fearless_simd::f32x4<fearless_simd::Neon>; 4]; BLOCKS]; 2],
    first: &[f32],
    second: &[f32],
    blocks: usize,
) -> [(f32, f32); 2] {
    use fearless_simd::{f32x4, prelude::*};

    let first_blks = first.as_chunks::<16>().0;
    let second_blks = second.as_chunks::<16>().0;
    let mut f = [[f32x4::splat(neon, 0.0); 4]; 2];
    let mut s = [[f32x4::splat(neon, 0.0); 4]; 2];
    for (blk, (f_blk, s_blk)) in first_blks.iter().zip(second_blks).enumerate().take(blocks) {
        let s0 = &staged[0][blk];
        let s1 = &staged[1][blk];
        for lane in 0..4 {
            let start = lane * 4;
            let end = start + 4;
            let v0 = s0[lane];
            let v1 = s1[lane];
            let k = f32x4::from_slice(neon, &f_blk[start..end]);
            let q = f32x4::from_slice(neon, &s_blk[start..end]);
            f[0][lane] = v0.mul_add_precise(k, f[0][lane]);
            s[0][lane] = v0.mul_add_precise(q, s[0][lane]);
            f[1][lane] = v1.mul_add_precise(k, f[1][lane]);
            s[1][lane] = v1.mul_add_precise(q, s[1][lane]);
        }
    }
    std::array::from_fn(|r| {
        (
            ((f[r][0] + f[r][2]) + (f[r][1] + f[r][3])).reduce_sum(),
            ((s[r][0] + s[r][2]) + (s[r][1] + s[r][3])).reduce_sum(),
        )
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn collect_eight_row_state_dots_and_stage<const BLOCKS: usize>(
    neon: fearless_simd::Neon,
    states: [&[f32]; 8],
    inputs: &[ChunkTokenInput<'_>],
    staged: &mut [[[fearless_simd::f32x4<fearless_simd::Neon>; 4]; BLOCKS]; 8],
    key_dots: &mut [[f32; 8]; 32],
    query_dots: &mut [[f32; 8]; 32],
) -> Result<()> {
    let blocks = states[0].len() / 16;
    let count = inputs.len();
    let (triples, remainder) = inputs.as_chunks::<3>();
    for (pair, (&rows, pair_staged)) in states
        .as_chunks::<2>()
        .0
        .iter()
        .zip(staged.as_chunks_mut::<2>().0)
        .enumerate()
    {
        let mut is_staged = false;
        for (chunk_idx, triple) in triples.iter().enumerate() {
            let base = chunk_idx * 3;
            let [t0, t1, t2] = *triple;
            let first = if is_staged {
                dot_two_rows_three_vectors_from_staged(
                    neon,
                    pair_staged,
                    [t0.key, t0.query, t1.key],
                    blocks,
                )
            } else {
                is_staged = true;
                dot_two_rows_three_vectors_and_stage(
                    neon,
                    rows,
                    pair_staged,
                    [t0.key, t0.query, t1.key],
                )
            };
            let second = dot_two_rows_three_vectors_from_staged(
                neon,
                pair_staged,
                [t1.query, t2.key, t2.query],
                blocks,
            );
            for (offset, ([key0, query0, key1], [query1, key2, query2])) in
                first.into_iter().zip(second).enumerate()
            {
                let row = pair * 2 + offset;
                key_dots[base][row] = key0;
                query_dots[base][row] = query0;
                key_dots[base + 1][row] = key1;
                query_dots[base + 1][row] = query1;
                key_dots[base + 2][row] = key2;
                query_dots[base + 2][row] = query2;
            }
        }
        let rem_base = triples.len() * 3;
        for (offset, input) in remainder.iter().enumerate() {
            let token = rem_base + offset;
            let pairs = if is_staged {
                dot_pair_two_rows_from_staged(neon, pair_staged, input.key, input.query, blocks)
            } else {
                is_staged = true;
                dot_pair_two_rows_and_stage(neon, rows, pair_staged, input.key, input.query)
            };
            for (row_off, (k_val, q_val)) in pairs.into_iter().enumerate() {
                let row = pair * 2 + row_off;
                key_dots[token][row] = k_val;
                query_dots[token][row] = q_val;
            }
        }
    }
    for (k_row, q_row) in key_dots[..count].iter().zip(&query_dots[..count]) {
        for (&k_val, &q_val) in k_row.iter().zip(q_row) {
            if !k_val.is_finite() || !q_val.is_finite() {
                return Err(invalid("nonfinite value in pinned GDN dot"));
            }
        }
    }
    Ok(())
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Vectorized strictly-lower-triangular wy-f32 solve keeps exact separate FP32 mul/add rounding."
)]
fn wy_solve_eight_rows_neon(
    neon: fearless_simd::Neon,
    inputs: &[ChunkTokenInput<'_>],
    key_dots: &[[f32; 8]; 32],
    query_dots: &[[f32; 8]; 32],
    cumulative: &[f32; 32],
    cross_key: &[[f32; 32]; 32],
    cross_query: &[[f32; 32]; 32],
    last_products: &[f32; 32],
    base_row: usize,
    width: usize,
    scale: f32,
    output: &mut [f32],
    scaled_deltas: &mut [[f32; 8]; 32],
) {
    use fearless_simd::{f32x4, prelude::*};

    let count = inputs.len();
    let zero = f32x4::splat(neon, 0.0);
    let mut deltas_lo = [zero; 32];
    let mut deltas_hi = [zero; 32];
    let scale_vec = f32x4::splat(neon, scale);
    for token in 0..count {
        let cum_vec = f32x4::splat(neon, cumulative[token]);
        let beta_vec = f32x4::splat(neon, inputs[token].beta);
        let key_dots_lo = f32x4::from_slice(neon, &key_dots[token][0..4]);
        let key_dots_hi = f32x4::from_slice(neon, &key_dots[token][4..8]);
        let query_dots_lo = f32x4::from_slice(neon, &query_dots[token][0..4]);
        let query_dots_hi = f32x4::from_slice(neon, &query_dots[token][4..8]);

        let mut pred_lo = cum_vec * key_dots_lo;
        let mut pred_hi = cum_vec * key_dots_hi;
        let mut val_lo = cum_vec * query_dots_lo;
        let mut val_hi = cum_vec * query_dots_hi;
        let (key_quads, key_rem) = cross_key[token][..token].as_chunks::<4>();
        let (query_quads, query_rem) = cross_query[token][..token].as_chunks::<4>();
        let (lo_quads, lo_rem) = deltas_lo[..token].as_chunks::<4>();
        let (hi_quads, hi_rem) = deltas_hi[..token].as_chunks::<4>();
        for (((ck4, cq4), dl4), dh4) in key_quads
            .iter()
            .zip(query_quads)
            .zip(lo_quads)
            .zip(hi_quads)
        {
            for i in 0..4 {
                let ck = f32x4::splat(neon, ck4[i]);
                let cq = f32x4::splat(neon, cq4[i]);
                pred_lo += ck * dl4[i];
                pred_hi += ck * dh4[i];
                val_lo += cq * dl4[i];
                val_hi += cq * dh4[i];
            }
        }
        for (((&ck_scalar, &cq_scalar), &d_lo), &d_hi) in
            key_rem.iter().zip(query_rem).zip(lo_rem).zip(hi_rem)
        {
            let ck = f32x4::splat(neon, ck_scalar);
            let cq = f32x4::splat(neon, cq_scalar);
            pred_lo += ck * d_lo;
            pred_hi += ck * d_hi;
            val_lo += cq * d_lo;
            val_hi += cq * d_hi;
        }

        let target_vals = &inputs[token].value[base_row..base_row + 8];
        let v_lo = f32x4::from_slice(neon, &target_vals[0..4]);
        let v_hi = f32x4::from_slice(neon, &target_vals[4..8]);
        let d_tok_lo = (v_lo - pred_lo) * beta_vec;
        let d_tok_hi = (v_hi - pred_hi) * beta_vec;
        deltas_lo[token] = d_tok_lo;
        deltas_hi[token] = d_tok_hi;
        let lp = f32x4::splat(neon, last_products[token]);
        (lp * d_tok_lo).store_slice(&mut scaled_deltas[token][0..4]);
        (lp * d_tok_hi).store_slice(&mut scaled_deltas[token][4..8]);

        let cq_self = f32x4::splat(neon, cross_query[token][token]);
        let out_lo = (val_lo + (cq_self * d_tok_lo)) * scale_vec;
        let out_hi = (val_hi + (cq_self * d_tok_hi)) * scale_vec;
        let out_base = token * width + base_row;
        out_lo.store_slice(&mut output[out_base..out_base + 4]);
        out_hi.store_slice(&mut output[out_base + 4..out_base + 8]);
    }
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::needless_range_loop,
    reason = "Indexes staged[r][blk] across eight rows and sixteen-column blocks in lockstep."
)]
fn wy_update_eight_rows_from_staged_neon<const BLOCKS: usize>(
    neon: fearless_simd::Neon,
    staged: &[[[fearless_simd::f32x4<fearless_simd::Neon>; 4]; BLOCKS]; 8],
    last_cumulative: f32,
    inputs: &[ChunkTokenInput<'_>],
    scaled_deltas: &[[f32; 8]; 32],
    matrix_rows: &mut [&mut [f32]; 8],
) -> bool {
    use fearless_simd::{f32x4, prelude::*};

    let blocks = matrix_rows[0].len() / 16;
    let scale_vec = f32x4::splat(neon, last_cumulative);
    let mut finite_mask = f32x4::splat(neon, 0.0).is_finite();
    for blk in 0..blocks {
        for half in 0..2 {
            let lane0 = half * 2;
            let lane1 = lane0 + 1;
            let col_off = blk * 16 + half * 8;
            let mut acc: [[f32x4<fearless_simd::Neon>; 2]; 8] = std::array::from_fn(|r| {
                [
                    scale_vec * staged[r][blk][lane0],
                    scale_vec * staged[r][blk][lane1],
                ]
            });
            for (prior, input) in inputs.iter().enumerate() {
                let kb = &input.key[col_off..col_off + 8];
                let k0 = f32x4::from_slice(neon, &kb[0..4]);
                let k1 = f32x4::from_slice(neon, &kb[4..8]);
                for (row_acc, &sd_scalar) in acc.iter_mut().zip(&scaled_deltas[prior]) {
                    let sd = f32x4::splat(neon, sd_scalar);
                    row_acc[0] += sd * k0;
                    row_acc[1] += sd * k1;
                }
            }
            for (out_row, row_acc) in matrix_rows.iter_mut().zip(&acc) {
                let out_block = &mut out_row[col_off..col_off + 8];
                finite_mask &= row_acc[0].is_finite() & row_acc[1].is_finite();
                row_acc[0].store_slice(&mut out_block[0..4]);
                row_acc[1].store_slice(&mut out_block[4..8]);
            }
        }
    }
    finite_mask.all_true()
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Single-pass fused 8-row WY chunkwise prefill stages the 8 rows in L1 across dots and state update."
)]
fn try_chunkwise_eight_rows_fused_neon_blocks<const BLOCKS: usize>(
    neon: fearless_simd::Neon,
    states: [&[f32]; 8],
    inputs: &[ChunkTokenInput<'_>],
    cumulative: &[f32; 32],
    cross_key: &[[f32; 32]; 32],
    cross_query: &[[f32; 32]; 32],
    last_products: &[f32; 32],
    last_cumulative: f32,
    base_row: usize,
    width: usize,
    scale: f32,
    output: &mut [f32],
    matrix_rows: &mut [&mut [f32]; 8],
) -> Result<bool> {
    use fearless_simd::{SimdBase, f32x4};

    let mut staged = [[[f32x4::splat(neon, 0.0); 4]; BLOCKS]; 8];
    let mut key_dots = [[0.0_f32; 8]; 32];
    let mut query_dots = [[0.0_f32; 8]; 32];
    collect_eight_row_state_dots_and_stage(
        neon,
        states,
        inputs,
        &mut staged,
        &mut key_dots,
        &mut query_dots,
    )?;
    let mut scaled_deltas = [[0.0_f32; 8]; 32];
    wy_solve_eight_rows_neon(
        neon,
        inputs,
        &key_dots,
        &query_dots,
        cumulative,
        cross_key,
        cross_query,
        last_products,
        base_row,
        width,
        scale,
        output,
        &mut scaled_deltas,
    );
    Ok(wy_update_eight_rows_from_staged_neon(
        neon,
        &staged,
        last_cumulative,
        inputs,
        &scaled_deltas,
        matrix_rows,
    ))
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the 8-row WY contract while eliminating the redundant second read of previous state."
)]
fn try_chunkwise_eight_rows_fused_neon(
    states: [&[f32]; 8],
    inputs: &[ChunkTokenInput<'_>],
    cumulative: &[f32; 32],
    cross_key: &[[f32; 32]; 32],
    cross_query: &[[f32; 32]; 32],
    last_products: &[f32; 32],
    last_cumulative: f32,
    base_row: usize,
    width: usize,
    scale: f32,
    output: &mut [f32],
    matrix_rows: &mut [&mut [f32]; 8],
) -> Result<Option<bool>> {
    let Some(neon) = fearless_simd::Level::baseline().as_neon() else {
        return Ok(None);
    };
    if width == 0 || width > 256 || !width.is_multiple_of(16) {
        return Ok(None);
    }
    let finite = if width <= 128 {
        try_chunkwise_eight_rows_fused_neon_blocks::<8>(
            neon,
            states,
            inputs,
            cumulative,
            cross_key,
            cross_query,
            last_products,
            last_cumulative,
            base_row,
            width,
            scale,
            output,
            matrix_rows,
        )?
    } else {
        try_chunkwise_eight_rows_fused_neon_blocks::<16>(
            neon,
            states,
            inputs,
            cumulative,
            cross_key,
            cross_query,
            last_products,
            last_cumulative,
            base_row,
            width,
            scale,
            output,
            matrix_rows,
        )?
    };
    Ok(Some(finite))
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the scalar 8-row triangular WY helper contract without altering buffer ownership."
)]
fn try_chunkwise_eight_rows_neon(
    arithmetic: Arithmetic,
    dot_states: Option<&[&[f32]; 8]>,
    inputs: &[ChunkTokenInput<'_>],
    cumulative: &[f32; 32],
    cross_key: &[[f32; 32]; 32],
    cross_query: &[[f32; 32]; 32],
    last_products: &[f32; 32],
    base_row: usize,
    width: usize,
    scale: f32,
    output: &mut [f32],
    scaled_deltas: &mut [[f32; 8]; 32],
) -> Result<bool> {
    let Some(neon) = fearless_simd::Level::baseline().as_neon() else {
        return Ok(false);
    };
    let mut key_dots = [[0.0_f32; 8]; 32];
    let mut query_dots = [[0.0_f32; 8]; 32];
    if let Some(states) = dot_states {
        collect_eight_row_state_dots(arithmetic, *states, inputs, &mut key_dots, &mut query_dots)?;
    }
    wy_solve_eight_rows_neon(
        neon,
        inputs,
        &key_dots,
        &query_dots,
        cumulative,
        cross_key,
        cross_query,
        last_products,
        base_row,
        width,
        scale,
        output,
        scaled_deltas,
    );
    Ok(true)
}

#[expect(
    clippy::suboptimal_flops,
    clippy::too_many_lines,
    reason = "The experimental FP32 chunk contract uses explicit separately rounded triangular arithmetic."
)]
fn chunkwise_head_into(
    arithmetic: Arithmetic,
    previous: &[f32],
    inputs: &[ChunkTokenInput<'_>],
    key_dots: Option<&[f32]>,
    matrix: &mut [f32],
    output: &mut [f32],
) -> Result<()> {
    let Some(first) = inputs.first() else {
        return Err(invalid("empty GDN chunk"));
    };
    let width = first.key.len();
    let count = inputs.len();
    if count > 32
        || width == 0
        || width.checked_mul(width) != Some(previous.len())
        || matrix.len() != previous.len()
        || count.checked_mul(width) != Some(output.len())
        || inputs.iter().any(|input| {
            input.key.len() != width
                || input.query.len() != width
                || input.value.len() != width
                || !input.decay.is_finite()
                || !input.beta.is_finite()
                || !(0.0..=1.0).contains(&input.decay)
                || !(0.0..=1.0).contains(&input.beta)
        })
    {
        return Err(invalid("invalid GDN chunk geometry or gates"));
    }
    if key_dots.is_some_and(|dots| dots.len() != count * count) {
        return Err(invalid("invalid GDN shared key dot geometry"));
    }
    // products[j] at token t is decay over (j,t], with an exact empty
    // product of one. Only the current row is read while preparing cross
    // scores; retain that row in place until t reaches the final token.
    // Reverse-order multiplication still defines zero/underflow exactly.
    let mut products = [0.0_f32; 32];
    let mut cumulative = [0.0_f32; 32];
    let mut cross_key = [[0.0_f32; 32]; 32];
    let mut cross_query = [[0.0_f32; 32]; 32];
    let mut decay = 1.0;
    for token in 0..count {
        decay *= inputs[token].decay;
        cumulative[token] = decay;
        products[token] = 1.0;
        for prior in (0..token).rev() {
            products[prior] = products[prior + 1] * inputs[prior + 1].decay;
        }
        if let Some(dots) = key_dots {
            let (query_dots, key_dots) =
                dots[token * token..(token + 1) * (token + 1)].split_at(token + 1);
            for prior in 0..=token {
                cross_query[token][prior] = products[prior] * query_dots[prior];
                if prior < token {
                    cross_key[token][prior] = products[prior] * key_dots[prior];
                }
            }
        } else {
            let eight_blocks = token / 8;
            for b in 0..eight_blocks {
                let p = b * 8;
                let keys: [&[f32]; 8] = std::array::from_fn(|i| inputs[p + i].key);
                let pairs = arithmetic.gdn_dot_pair_eight_rows(
                    keys,
                    inputs[token].query,
                    inputs[token].key,
                )?;
                for (i, &(q_dot, k_dot)) in pairs.iter().enumerate() {
                    let prior = p + i;
                    cross_query[token][prior] = products[prior] * q_dot;
                    cross_key[token][prior] = products[prior] * k_dot;
                }
            }
            let four_blocks = token / 4;
            for b in (eight_blocks * 2)..four_blocks {
                let p = b * 4;
                let keys = [
                    inputs[p].key,
                    inputs[p + 1].key,
                    inputs[p + 2].key,
                    inputs[p + 3].key,
                ];
                let pairs = arithmetic.gdn_dot_pair_four_rows(
                    keys,
                    inputs[token].query,
                    inputs[token].key,
                )?;
                for (i, &(q_dot, k_dot)) in pairs.iter().enumerate() {
                    let prior = p + i;
                    cross_query[token][prior] = products[prior] * q_dot;
                    cross_key[token][prior] = products[prior] * k_dot;
                }
            }
            for prior in (four_blocks * 4)..token {
                let (q_dot, k_dot) = arithmetic.gdn_dot_pair(
                    inputs[prior].key,
                    inputs[token].query,
                    inputs[token].key,
                )?;
                cross_query[token][prior] = products[prior] * q_dot;
                cross_key[token][prior] = products[prior] * k_dot;
            }
            cross_query[token][token] =
                products[token] * arithmetic.gdn_dot(inputs[token].key, inputs[token].query)?;
        }
    }
    let scale = 1.0 / small_float(width)?.sqrt();
    let last = count - 1;
    let last_cumulative = cumulative[last];
    // Pinned dots start from positive zero, so a zero state and finite
    // inputs return positive zero even when some products are negative zero.
    // The state update still scales the original rows before adding deltas.
    let zero_state_dots = matches!(arithmetic, Arithmetic::PinnedSwift)
        && count > 1
        && width.is_multiple_of(8)
        && previous.iter().all(|value| value.to_bits() == 0);
    if zero_state_dots {
        // Shared key dots only witness pairwise scores. Admit the actual
        // input rows that the skipped state dots would otherwise read.
        for input in inputs {
            finite(input.key, "chunkwise GDN key")?;
            finite(input.query, "chunkwise GDN query")?;
        }
    }
    let eight_row_blocks = width / 8;
    let mut checked_wy_state = matches!(arithmetic, Arithmetic::PinnedSwift);
    let mut wy_state_finite = true;
    for block_idx in 0..eight_row_blocks {
        let base_row = block_idx * 8;
        let states: [&[f32]; 8] =
            std::array::from_fn(|r| &previous[(base_row + r) * width..(base_row + r + 1) * width]);
        let dot_states = (!zero_state_dots).then_some(&states);
        let matrix_slice = &mut matrix[base_row * width..(base_row + 8) * width];
        let (h0, h1) = matrix_slice.split_at_mut(4 * width);
        let (m01, m23) = h0.split_at_mut(2 * width);
        let (m45, m67) = h1.split_at_mut(2 * width);
        let (m0, m1) = m01.split_at_mut(width);
        let (m2, m3) = m23.split_at_mut(width);
        let (m4, m5) = m45.split_at_mut(width);
        let (m6, m7) = m67.split_at_mut(width);
        #[cfg_attr(
            not(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            )),
            expect(
                unused_mut,
                reason = "Scalar fallback consumes matrix_rows by value without invoking fused NEON."
            )
        )]
        let mut matrix_rows = [m0, m1, m2, m3, m4, m5, m6, m7];
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        let fused_result = if matches!(arithmetic, Arithmetic::PinnedSwift) && !zero_state_dots {
            try_chunkwise_eight_rows_fused_neon(
                states,
                inputs,
                &cumulative,
                &cross_key,
                &cross_query,
                &products,
                last_cumulative,
                base_row,
                width,
                scale,
                output,
                &mut matrix_rows,
            )?
        } else {
            None
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )))]
        let fused_result: Option<bool> = None;
        if let Some(finite) = fused_result {
            wy_state_finite &= finite;
            continue;
        }
        let mut scaled_deltas = [[0.0_f32; 8]; 32];
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        let handled = try_chunkwise_eight_rows_neon(
            arithmetic,
            dot_states,
            inputs,
            &cumulative,
            &cross_key,
            &cross_query,
            &products,
            base_row,
            width,
            scale,
            output,
            &mut scaled_deltas,
        )?;
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )))]
        let handled = false;
        if !handled {
            chunkwise_eight_rows_scalar(
                arithmetic,
                dot_states,
                inputs,
                &cumulative,
                &cross_key,
                &cross_query,
                &products,
                base_row,
                width,
                scale,
                output,
                &mut scaled_deltas,
            )?;
        }
        if matches!(arithmetic, Arithmetic::PinnedSwift) {
            let wy_states = if zero_state_dots
                && last_cumulative.is_finite()
                && last_cumulative.is_sign_positive()
            {
                None
            } else {
                Some(states)
            };
            if let Some(finite) = crate::kernels::pinned_gdn::gdn_wy_update_eight_rows_token_major(
                wy_states,
                last_cumulative,
                inputs,
                &scaled_deltas,
                matrix_rows,
            ) {
                wy_state_finite &= finite;
            } else {
                checked_wy_state = false;
            }
        } else {
            let mut row_major_deltas = [[0.0_f32; 32]; 8];
            for (prior, sd_row) in scaled_deltas[..count].iter().enumerate() {
                for (row_deltas, &val) in row_major_deltas.iter_mut().zip(sd_row) {
                    row_deltas[prior] = val;
                }
            }
            gdn_wy_update_eight_rows(
                states,
                last_cumulative,
                inputs,
                &row_major_deltas,
                matrix_rows,
            );
        }
    }
    let four_row_blocks = width / 4;
    for block_idx in (eight_row_blocks * 2)..four_row_blocks {
        let base_row = block_idx * 4;
        let states = [
            &previous[base_row * width..(base_row + 1) * width],
            &previous[(base_row + 1) * width..(base_row + 2) * width],
            &previous[(base_row + 2) * width..(base_row + 3) * width],
            &previous[(base_row + 3) * width..(base_row + 4) * width],
        ];
        let mut deltas = [[0.0_f32; 32]; 4];
        for token in 0..count {
            let pairs = arithmetic.gdn_dot_pair_four_rows(
                states,
                inputs[token].key,
                inputs[token].query,
            )?;
            let cum = cumulative[token];
            let beta = inputs[token].beta;
            let out_base = token * width + base_row;
            for sub in 0..4 {
                let (key_dot, query_dot) = pairs[sub];
                let mut predicted = cum * key_dot;
                for (prior, &delta) in deltas[sub][..token].iter().enumerate() {
                    predicted += cross_key[token][prior] * delta;
                }
                deltas[sub][token] = (inputs[token].value[base_row + sub] - predicted) * beta;
                let mut value = cum * query_dot;
                for (prior, &delta) in deltas[sub][..=token].iter().enumerate() {
                    value += cross_query[token][prior] * delta;
                }
                output[out_base + sub] = value * scale;
            }
        }
        let mut scaled_deltas = [[0.0_f32; 32]; 4];
        for sub in 0..4 {
            for (prior, &delta) in deltas[sub][..count].iter().enumerate() {
                scaled_deltas[sub][prior] = products[prior] * delta;
            }
        }
        let matrix_slice = &mut matrix[base_row * width..(base_row + 4) * width];
        let (m01, m23) = matrix_slice.split_at_mut(2 * width);
        let (m0, m1) = m01.split_at_mut(width);
        let (m2, m3) = m23.split_at_mut(width);
        gdn_wy_update_four_rows(
            states,
            last_cumulative,
            inputs,
            &scaled_deltas,
            [m0, m1, m2, m3],
        );
    }
    for row in (four_row_blocks * 4)..width {
        let state = &previous[row * width..(row + 1) * width];
        let mut deltas = [0.0_f32; 32];
        for token in 0..count {
            let (key_dot, query_dot) =
                arithmetic.gdn_dot_pair(state, inputs[token].key, inputs[token].query)?;
            let mut predicted = cumulative[token] * key_dot;
            for (prior, &delta) in deltas[..token].iter().enumerate() {
                predicted += cross_key[token][prior] * delta;
            }
            deltas[token] = (inputs[token].value[row] - predicted) * inputs[token].beta;
            let mut value = cumulative[token] * query_dot;
            for (prior, &delta) in deltas[..=token].iter().enumerate() {
                value += cross_query[token][prior] * delta;
            }
            output[token * width + row] = value * scale;
        }
        let matrix_row = &mut matrix[row * width..(row + 1) * width];
        scale_slice_into(state, last_cumulative, matrix_row);
        for (prior, &delta) in deltas[..count].iter().enumerate() {
            let scaled_delta = products[prior] * delta;
            add_scaled_slice_in_place(matrix_row, inputs[prior].key, scaled_delta);
        }
    }
    // Preserve the matrix-before-output rejection boundary after all arithmetic.
    if !wy_state_finite {
        return Err(invalid("nonfinite values in chunkwise GDN state"));
    }
    let unchecked_row_start = if checked_wy_state {
        eight_row_blocks * 8
    } else {
        0
    };
    if unchecked_row_start < width {
        finite(
            &matrix[unchecked_row_start * width..],
            "chunkwise GDN state",
        )?;
    }
    finite(output, "chunkwise GDN output")
}

/// Preallocated per-layer input tape for folded speculative verification replay.
#[derive(Clone, Debug, Default)]
pub(super) struct FoldedRecurrentLayerTape {
    conv_width: usize,
    key_width: usize,
    value_width: usize,
    ssm_keys: usize,
    ssm_values: usize,
    ssm_head: usize,
    pending_len: usize,
    pending_raw_conv: Vec<f32>,
    pending_keys: Vec<f32>,
    pending_values: Vec<f32>,
    pending_decay: Vec<f32>,
    pending_beta: Vec<f32>,
    carried_len: usize,
    carried_raw_conv: Vec<f32>,
    carried_keys: Vec<f32>,
    carried_values: Vec<f32>,
    carried_decay: Vec<f32>,
    carried_beta: Vec<f32>,
}

impl FoldedRecurrentLayerTape {
    /// Conservative heap byte footprint of one layer's folded verification tape.
    pub(super) fn bytes_for_capacity(max_tokens: usize, geometry: &Geometry) -> Result<usize> {
        let per_token_floats = geometry
            .convolution_width()
            .checked_add(geometry.key_width())
            .and_then(|v| v.checked_add(geometry.value_width()))
            .and_then(|v| v.checked_add(geometry.ssm_values.saturating_mul(2)))
            .ok_or_else(|| invalid("folded GDN tape float count overflow"))?;
        let total_floats = per_token_floats
            .checked_mul(max_tokens)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| invalid("folded GDN tape token capacity overflow"))?;
        total_floats
            .checked_mul(size_of::<f32>())
            .and_then(|v| v.checked_add(size_of::<Self>()))
            .ok_or_else(|| invalid("folded GDN tape byte size overflow"))
    }

    pub(super) fn new(max_tokens: usize, geometry: &Geometry) -> Result<Self> {
        let conv_width = geometry.convolution_width();
        let key_width = geometry.key_width();
        let value_width = geometry.value_width();
        let ssm_values = geometry.ssm_values;
        let alloc = |width: usize| -> Result<Vec<f32>> {
            let mut vec = Vec::new();
            let cap = width
                .checked_mul(max_tokens)
                .ok_or_else(|| invalid("folded GDN tape buffer overflow"))?;
            vec.try_reserve_exact(cap)?;
            Ok(vec)
        };
        Ok(Self {
            conv_width,
            key_width,
            value_width,
            ssm_keys: geometry.ssm_keys,
            ssm_values,
            ssm_head: geometry.ssm_head,
            pending_len: 0,
            pending_raw_conv: alloc(conv_width)?,
            pending_keys: alloc(key_width)?,
            pending_values: alloc(value_width)?,
            pending_decay: alloc(ssm_values)?,
            pending_beta: alloc(ssm_values)?,
            carried_len: 0,
            carried_raw_conv: alloc(conv_width)?,
            carried_keys: alloc(key_width)?,
            carried_values: alloc(value_width)?,
            carried_decay: alloc(ssm_values)?,
            carried_beta: alloc(ssm_values)?,
        })
    }

    pub(super) const fn has_pending(&self) -> bool {
        self.pending_len > 0
    }

    pub(super) const fn has_carried(&self) -> bool {
        self.carried_len > 0
    }

    pub(super) fn clear_pending(&mut self) {
        self.pending_len = 0;
        self.pending_raw_conv.clear();
        self.pending_keys.clear();
        self.pending_values.clear();
        self.pending_decay.clear();
        self.pending_beta.clear();
    }

    pub(super) fn clear_carried(&mut self) {
        self.carried_len = 0;
        self.carried_raw_conv.clear();
        self.carried_keys.clear();
        self.carried_values.clear();
        self.carried_decay.clear();
        self.carried_beta.clear();
    }

    pub(super) fn clear_all(&mut self) {
        self.clear_pending();
        self.clear_carried();
    }

    pub(super) fn validate_pending_promotion(&self, kept: usize) -> Result<()> {
        if self.carried_len != 0 {
            return Err(invalid(
                "cannot commit pending folded verification before flushing prior carry",
            ));
        }
        if kept > self.pending_len {
            return Err(invalid(
                "folded verification kept token count exceeds pending block length",
            ));
        }
        if kept > 0 {
            let conv_needed = kept
                .checked_mul(self.conv_width)
                .ok_or_else(|| invalid("folded raw convolution tape overflow"))?;
            let key_needed = kept
                .checked_mul(self.key_width)
                .ok_or_else(|| invalid("folded key tape overflow"))?;
            let value_needed = kept
                .checked_mul(self.value_width)
                .ok_or_else(|| invalid("folded value tape overflow"))?;
            let gate_needed = kept
                .checked_mul(self.ssm_values)
                .ok_or_else(|| invalid("folded gate tape overflow"))?;
            if self.pending_raw_conv.len() < conv_needed
                || self.pending_keys.len() < key_needed
                || self.pending_values.len() < value_needed
                || self.pending_decay.len() < gate_needed
                || self.pending_beta.len() < gate_needed
            {
                return Err(invalid("folded recurrent pending tape truncated"));
            }
        }
        Ok(())
    }

    pub(super) fn promote_pending_to_carried(&mut self, kept: usize) -> Result<()> {
        self.validate_pending_promotion(kept)?;
        if kept > 0 {
            std::mem::swap(&mut self.carried_raw_conv, &mut self.pending_raw_conv);
            self.carried_raw_conv.truncate(kept * self.conv_width);
            std::mem::swap(&mut self.carried_keys, &mut self.pending_keys);
            self.carried_keys.truncate(kept * self.key_width);
            std::mem::swap(&mut self.carried_values, &mut self.pending_values);
            self.carried_values.truncate(kept * self.value_width);
            std::mem::swap(&mut self.carried_decay, &mut self.pending_decay);
            self.carried_decay.truncate(kept * self.ssm_values);
            std::mem::swap(&mut self.carried_beta, &mut self.pending_beta);
            self.carried_beta.truncate(kept * self.ssm_values);
            self.carried_len = kept;
        }
        self.clear_pending();
        Ok(())
    }

    fn capture_raw_conv(&mut self, mixed: &[Vec<f32>]) -> Result<()> {
        self.clear_pending();
        let count = mixed.len();
        let needed = count
            .checked_mul(self.conv_width)
            .ok_or_else(|| invalid("folded raw convolution tape overflow"))?;
        if needed > self.pending_raw_conv.capacity() {
            self.pending_raw_conv
                .try_reserve(needed - self.pending_raw_conv.capacity())?;
        }
        for row in mixed {
            let slice = row
                .get(..self.conv_width)
                .ok_or_else(|| invalid("folded raw convolution width mismatch"))?;
            self.pending_raw_conv.extend_from_slice(slice);
        }
        Ok(())
    }

    fn capture_gdn_inputs(
        &mut self,
        count: usize,
        conv_head_major: bool,
        gdn_conv_outputs: &[f32],
        mixed: &[Vec<f32>],
        alpha: &[Vec<f32>],
        beta: &[Vec<f32>],
    ) -> Result<()> {
        self.pending_keys.clear();
        self.pending_values.clear();
        self.pending_decay.clear();
        self.pending_beta.clear();
        if self.ssm_keys.checked_mul(self.ssm_head) != Some(self.key_width)
            || self.ssm_values.checked_mul(self.ssm_head) != Some(self.value_width)
        {
            return Err(invalid("folded GDN key/value geometry mismatch"));
        }
        let head_out_len = count * self.ssm_head;
        for token in 0..count {
            if conv_head_major {
                for key_head in 0..self.ssm_keys {
                    let conv_head = self.ssm_keys + key_head;
                    let start = conv_head * head_out_len + token * self.ssm_head;
                    let slice = gdn_conv_outputs
                        .get(start..start + self.ssm_head)
                        .ok_or_else(|| invalid("folded head-major key slice out of bounds"))?;
                    self.pending_keys.extend_from_slice(slice);
                }
                for val_head in 0..self.ssm_values {
                    let conv_head = 2 * self.ssm_keys + val_head;
                    let start = conv_head * head_out_len + token * self.ssm_head;
                    let slice = gdn_conv_outputs
                        .get(start..start + self.ssm_head)
                        .ok_or_else(|| invalid("folded head-major value slice out of bounds"))?;
                    self.pending_values.extend_from_slice(slice);
                }
            } else {
                let row = mixed
                    .get(token)
                    .ok_or_else(|| invalid("folded token mixed row missing"))?;
                let keys = row
                    .get(self.key_width..2 * self.key_width)
                    .ok_or_else(|| invalid("folded token-major key slice out of bounds"))?;
                let values = row
                    .get(2 * self.key_width..2 * self.key_width + self.value_width)
                    .ok_or_else(|| invalid("folded token-major value slice out of bounds"))?;
                self.pending_keys.extend_from_slice(keys);
                self.pending_values.extend_from_slice(values);
            }
            let decay_row = alpha
                .get(token)
                .and_then(|row| row.get(..self.ssm_values))
                .ok_or_else(|| invalid("folded GDN decay row out of bounds"))?;
            let beta_row = beta
                .get(token)
                .and_then(|row| row.get(..self.ssm_values))
                .ok_or_else(|| invalid("folded GDN beta row out of bounds"))?;
            self.pending_decay.extend_from_slice(decay_row);
            self.pending_beta.extend_from_slice(beta_row);
        }
        self.pending_len = count;
        Ok(())
    }
}

fn advance_convolution_history(
    history: &mut [f32],
    raw_tokens: &[f32],
    conv_width: usize,
    hist_width: usize,
    kept: usize,
) -> Result<()> {
    if hist_width == 0 || kept == 0 {
        return Ok(());
    }
    if history.len() != conv_width * hist_width || raw_tokens.len() < kept * conv_width {
        return Err(invalid("folded convolution history dimension mismatch"));
    }
    for channel in 0..conv_width {
        let slot = &mut history[channel * hist_width..(channel + 1) * hist_width];
        if kept >= hist_width {
            let start = kept - hist_width;
            for (offset, dest) in slot.iter_mut().enumerate() {
                *dest = raw_tokens[(start + offset) * conv_width + channel];
            }
        } else {
            slot.rotate_left(kept);
            for offset in 0..kept {
                slot[hist_width - kept + offset] = raw_tokens[offset * conv_width + channel];
            }
        }
    }
    Ok(())
}

fn flush_carry_single_head(
    layer_tape: &FoldedRecurrentLayerTape,
    head_index: usize,
    kept: usize,
    arithmetic: Arithmetic,
    prev_head: &[f32],
    head_matrix: &mut [f32],
) -> Result<()> {
    let width = layer_tape.ssm_head;
    let num_keys = layer_tape.ssm_keys;
    let num_heads = layer_tape.ssm_values;
    let key_width = layer_tape.key_width;
    let value_width = layer_tape.value_width;
    let mut step_inputs = [StateStepInput {
        key: &[],
        value: &[],
        decay: 0.0,
        beta: 0.0,
    }; crate::speculative::MAX_SPECULATIVE_DRAFT_TOKENS];
    let key_head = head_index % num_keys;
    for (token, slot) in step_inputs[..kept].iter_mut().enumerate() {
        let k_start = token * key_width + key_head * width;
        let v_start = token * value_width + head_index * width;
        let decay = layer_tape.carried_decay[token * num_heads + head_index];
        let beta = layer_tape.carried_beta[token * num_heads + head_index];
        if !decay.is_finite()
            || !beta.is_finite()
            || !(0.0..=1.0).contains(&decay)
            || !(0.0..=1.0).contains(&beta)
        {
            return Err(invalid("invalid carried GDN gate bounds"));
        }
        *slot = StateStepInput {
            key: &layer_tape.carried_keys[k_start..k_start + width],
            value: &layer_tape.carried_values[v_start..v_start + width],
            decay,
            beta,
        };
    }
    if matches!(arithmetic, Arithmetic::PinnedSwift) && width >= 4 {
        super::step_recurrent_state_only_head_pinned(
            arithmetic,
            &step_inputs[..kept],
            width,
            prev_head,
            head_matrix,
        )
    } else {
        super::step_recurrent_state_only_rows_single(
            arithmetic,
            &step_inputs[..kept],
            0,
            width,
            prev_head,
            head_matrix,
        )
    }
}

fn flush_carry_heads(
    layer_tape: &FoldedRecurrentLayerTape,
    previous: &[f32],
    matrix: &mut [f32],
    geometry: &Geometry,
    arithmetic: Arithmetic,
    row_parallelism: &RowParallelism,
    kept: usize,
) -> Result<()> {
    let width = geometry.ssm_head;
    let head_state_len = width * width;
    let num_heads = geometry.ssm_values;

    if row_parallelism.workers() > 1 && num_heads > 1 {
        return row_parallelism.update_chunks(matrix, head_state_len, |base_head, matrix_chunk| {
            for (offset, head_matrix) in matrix_chunk.chunks_exact_mut(head_state_len).enumerate() {
                let head_index = base_head + offset;
                let prev_head =
                    &previous[head_index * head_state_len..(head_index + 1) * head_state_len];
                flush_carry_single_head(
                    layer_tape,
                    head_index,
                    kept,
                    arithmetic,
                    prev_head,
                    head_matrix,
                )?;
            }
            Ok(())
        });
    }
    for (head_index, head_matrix) in matrix.chunks_exact_mut(head_state_len).enumerate() {
        let range = head_index * head_state_len..(head_index + 1) * head_state_len;
        flush_carry_single_head(
            layer_tape,
            head_index,
            kept,
            arithmetic,
            &previous[range],
            head_matrix,
        )?;
    }
    Ok(())
}

/// Replay deferred carried recurrent tokens into `state` without running layer projections.
pub(super) fn flush_recurrent_carry_layer(
    layer_tape: &mut FoldedRecurrentLayerTape,
    state: &mut LayerState,
    delta: &mut LayerDelta,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    row_parallelism: &RowParallelism,
) -> Result<()> {
    let kept = layer_tape.carried_len;
    if kept == 0 {
        return Ok(());
    }
    if kept > crate::speculative::MAX_SPECULATIVE_DRAFT_TOKENS {
        return Err(invalid("folded carried token count exceeds draft limit"));
    }
    let (
        LayerState::Recurrent {
            convolution: history,
            matrix: previous,
        },
        LayerDelta::Recurrent {
            convolution: next_history,
            matrix,
        },
    ) = (state, delta)
    else {
        return Err(invalid("folded GDN carry flush requires recurrent state"));
    };
    let width = geometry.ssm_head;
    let heads = geometry.ssm_values;
    if width == 0
        || heads == 0
        || geometry.ssm_keys == 0
        || layer_tape.ssm_head != width
        || layer_tape.ssm_values != heads
        || layer_tape.ssm_keys != geometry.ssm_keys
        || previous.len() != checked_product(&[heads, width, width])?
    {
        return Err(invalid("folded GDN state matrix geometry mismatch"));
    }
    let hist_width = geometry.convolution.saturating_sub(1);
    resize_into(history.len(), next_history)?;
    next_history.copy_from_slice(history);
    advance_convolution_history(
        next_history,
        &layer_tape.carried_raw_conv,
        geometry.convolution_width(),
        hist_width,
        kept,
    )?;
    finite(next_history, "folded convolution history")?;
    resize_into(previous.len(), matrix)?;
    // Exact extents cover every row, and both replay writers check each final
    // value before success. Publish the checked provisional matrix directly.
    flush_carry_heads(
        layer_tape,
        previous,
        matrix,
        geometry,
        arithmetic,
        row_parallelism,
        kept,
    )?;
    std::mem::swap(history, next_history);
    std::mem::swap(previous, matrix);
    layer_tape.clear_carried();
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep tiled recurrent forward signature explicit alongside folded replay tape."
)]
pub(super) fn recurrent_tile<'a>(
    layer: &'a RecurrentAttention,
    state: &mut LayerState,
    delta: &mut LayerDelta,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    transforms: &Transforms,
    adapters: ActiveAdapters<'_>,
    adapter_scratch: &mut AdapterScratch,
    projection_scratch: &mut crate::kernels::MatvecScratch,
    previous_norm: TileReuse<'a>,
    count: usize,
    check: &dyn Fn() -> Result<()>,
    tile: &mut TiledPrefill,
    executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
    allow_chunkwise_gdn: bool,
) -> Result<()> {
    recurrent_tile_with_tape(
        layer,
        state,
        delta,
        geometry,
        arithmetic,
        transforms,
        adapters,
        adapter_scratch,
        projection_scratch,
        previous_norm,
        count,
        check,
        tile,
        executor,
        None,
        true,
        allow_chunkwise_gdn,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep folded recurrent forward aligned with standard tiled GDN execution."
)]
pub(super) fn recurrent_tile_folded<'a>(
    layer: &'a RecurrentAttention,
    state: &mut LayerState,
    delta: &mut LayerDelta,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    transforms: &Transforms,
    adapters: ActiveAdapters<'_>,
    adapter_scratch: &mut AdapterScratch,
    projection_scratch: &mut crate::kernels::MatvecScratch,
    previous_norm: TileReuse<'a>,
    count: usize,
    check: &dyn Fn() -> Result<()>,
    tile: &mut TiledPrefill,
    executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
    folded: &mut FoldedRecurrentLayerTape,
) -> Result<()> {
    recurrent_tile_with_tape(
        layer,
        state,
        delta,
        geometry,
        arithmetic,
        transforms,
        adapters,
        adapter_scratch,
        projection_scratch,
        previous_norm,
        count,
        check,
        tile,
        executor,
        Some(folded),
        true,
        false,
    )
}

#[inline]
#[expect(
    clippy::imprecise_flops,
    reason = "Match exact binary32 (1.0 + exp(x)).ln() softplus rounding."
)]
fn gdn_decay_beta(raw_alpha: f32, raw_beta: f32, time_bias: f32, decay_weight: f32) -> (f32, f32) {
    let activation = raw_alpha + time_bias;
    let softplus = if activation > 20.0 {
        activation
    } else {
        (1.0 + activation.exp()).ln()
    };
    ((softplus * decay_weight).exp(), sigmoid(raw_beta))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared single-head Conv1d + SiLU (+ optional L2) helper for both fused and unfused head-major paths."
)]
fn run_conv_head_major(
    head: usize,
    is_qk: bool,
    hist_slice: &[f32],
    head_conv: &mut [f32],
    head_out: &mut [f32],
    mixed_ref: &[Vec<f32>],
    layer: &RecurrentAttention,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    width: usize,
    hist_width: usize,
    head_coeff: usize,
) -> Result<()> {
    let c_slice = layer
        .convolution
        .range(head * head_coeff..(head + 1) * head_coeff);
    if matches!(arithmetic, Arithmetic::PinnedSwift) {
        if is_qk {
            crate::kernels::pinned_convolution::step_silu_clamped_l2_token_rows_from_coefficients(
                hist_slice,
                head_conv,
                mixed_ref,
                &(head * width..(head + 1) * width),
                c_slice,
                geometry.convolution,
                geometry.epsilon,
                head_out,
            )?;
        } else {
            crate::kernels::pinned_convolution::step_silu_token_rows_from_coefficients(
                hist_slice,
                head_conv,
                mixed_ref,
                &(head * width..(head + 1) * width),
                c_slice,
                geometry.convolution,
                head_out,
            )?;
        }
    } else {
        for (token, token_mixed) in mixed_ref.iter().enumerate() {
            head_out[token * width..(token + 1) * width]
                .copy_from_slice(&token_mixed[head * width..(head + 1) * width]);
        }
        for head_mixed in head_out.chunks_exact_mut(width) {
            for (channel, value) in head_mixed.iter_mut().enumerate() {
                let projected = *value;
                let start = channel * hist_width;
                let coefficients = &c_slice.source()
                    [channel * geometry.convolution..(channel + 1) * geometry.convolution];
                *value = arithmetic.convolution_row(
                    &head_conv[start..start + hist_width],
                    projected,
                    coefficients,
                )?;
                head_conv[start..start + hist_width].rotate_left(1);
                head_conv[start + hist_width - 1] = projected;
            }
            arithmetic.silu(head_mixed);
        }
        if is_qk {
            for head_mixed in head_out.chunks_exact_mut(width) {
                l2_norm(head_mixed, geometry.epsilon);
            }
        }
    }
    Ok(())
}

enum FusedConvTask<'a> {
    QkAndDots {
        key_head: usize,
        q_hist: &'a [f32],
        q_conv: &'a mut [f32],
        q_out: &'a mut [f32],
        k_hist: &'a [f32],
        k_conv: &'a mut [f32],
        k_out: &'a mut [f32],
        key_dots: &'a mut [f32],
        error: Option<crate::Error>,
    },
    Value {
        head: usize,
        v_hist: &'a [f32],
        v_conv: &'a mut [f32],
        v_out: &'a mut [f32],
        error: Option<crate::Error>,
    },
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Executes fused Q/K Conv1d + key_dots and V Conv1d tasks over one pool barrier."
)]
fn dispatch_fused_conv_tasks(
    row_parallelism: &RowParallelism,
    tasks: &mut [Option<FusedConvTask<'_>>],
    mixed_ref: &[Vec<f32>],
    layer: &RecurrentAttention,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    count: usize,
    width: usize,
    hist_width: usize,
    head_coeff: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let ssm_keys = geometry.ssm_keys;
    let cancelled = AtomicBool::new(false);
    let mut cancellation: Option<crate::Error> = None;
    row_parallelism.dispatch_tasks_with_wait(
        tasks,
        |_, slot| {
            let Some(task) = slot.as_mut() else {
                return;
            };
            if cancelled.load(Ordering::Acquire) {
                return;
            }
            let result = match task {
                FusedConvTask::QkAndDots {
                    key_head,
                    q_hist,
                    q_conv,
                    q_out,
                    k_hist,
                    k_conv,
                    k_out,
                    key_dots,
                    ..
                } => run_conv_head_major(
                    *key_head, true, q_hist, q_conv, q_out, mixed_ref, layer, geometry, arithmetic,
                    width, hist_width, head_coeff,
                )
                .and_then(|()| {
                    if cancelled.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    run_conv_head_major(
                        ssm_keys + *key_head,
                        true,
                        k_hist,
                        k_conv,
                        k_out,
                        mixed_ref,
                        layer,
                        geometry,
                        arithmetic,
                        width,
                        hist_width,
                        head_coeff,
                    )
                })
                .and_then(|()| {
                    for (tokens, dot_range) in key_dot_chunks(count) {
                        if cancelled.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        fill_key_dots_from_head_major(
                            arithmetic,
                            &q_out[tokens.start * width..tokens.end * width],
                            &k_out[tokens.start * width..tokens.end * width],
                            tokens.len(),
                            width,
                            &mut key_dots[dot_range],
                        )?;
                    }
                    Ok(())
                }),
                FusedConvTask::Value {
                    head,
                    v_hist,
                    v_conv,
                    v_out,
                    ..
                } => run_conv_head_major(
                    *head, false, v_hist, v_conv, v_out, mixed_ref, layer, geometry, arithmetic,
                    width, hist_width, head_coeff,
                ),
            };
            if let Err(err) = result {
                match task {
                    FusedConvTask::QkAndDots { error, .. } | FusedConvTask::Value { error, .. } => {
                        *error = Some(err);
                    }
                }
            }
        },
        || {
            if cancellation.is_none()
                && let Err(error) = check()
            {
                cancellation = Some(error);
                cancelled.store(true, Ordering::Release);
            }
        },
    )?;
    if let Some(error) = cancellation {
        return Err(error);
    }
    for slot in tasks.iter_mut() {
        if let Some(FusedConvTask::QkAndDots { error, .. } | FusedConvTask::Value { error, .. }) =
            slot
            && let Some(err) = error.take()
        {
            return Err(err);
        }
    }
    check()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Splits Q/K/V slices cleanly and builds LPT-ordered tasks for Conv1d + key_dots fusion."
)]
fn run_fused_conv_and_key_dots(
    row_parallelism: &RowParallelism,
    history: &[f32],
    convolution: &mut [f32],
    gdn_conv_outputs: &mut [f32],
    gdn_key_dots: &mut [f32],
    mixed_ref: &[Vec<f32>],
    layer: &RecurrentAttention,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    count: usize,
    width: usize,
    hist_width: usize,
    head_dot_stride: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    const FUSED_CONV_STACK_CAP: usize = 64;

    let head_hist = width * hist_width;
    let head_coeff = width * geometry.convolution;
    let head_out_len = count * width;
    let ssm_keys = geometry.ssm_keys;
    let ssm_values = geometry.ssm_values;
    let num_conv_heads = 2 * ssm_keys + ssm_values;
    if history.len() != num_conv_heads * head_hist
        || convolution.len() != history.len()
        || gdn_conv_outputs.len() != num_conv_heads * head_out_len
        || gdn_key_dots.len() != ssm_keys * head_dot_stride
    {
        return Err(invalid("fused Conv1d + key_dots buffer geometry mismatch"));
    }

    let q_hist_len = ssm_keys * head_hist;
    let q_out_len = ssm_keys * head_out_len;
    let (hist_q, hist_rest) = history.split_at(q_hist_len);
    let (hist_k, hist_v) = hist_rest.split_at(q_hist_len);
    let (conv_q, conv_rest) = convolution.split_at_mut(q_hist_len);
    let (conv_k, conv_v) = conv_rest.split_at_mut(q_hist_len);
    let (out_q, out_rest) = gdn_conv_outputs.split_at_mut(q_out_len);
    let (out_k, out_v) = out_rest.split_at_mut(q_out_len);

    let total_tasks = ssm_keys + ssm_values;
    let mut stack_tasks: [Option<FusedConvTask<'_>>; FUSED_CONV_STACK_CAP] =
        std::array::from_fn(|_| None);
    let mut heap_tasks = Vec::new();
    let tasks: &mut [Option<FusedConvTask<'_>>] = if total_tasks <= FUSED_CONV_STACK_CAP {
        &mut stack_tasks[..total_tasks]
    } else {
        heap_tasks.try_reserve_exact(total_tasks)?;
        heap_tasks.resize_with(total_tasks, || None);
        &mut heap_tasks[..total_tasks]
    };

    let (qk_slots, v_slots) = tasks.split_at_mut(ssm_keys);
    for (key_head, (slot, ((((((q_hist, q_conv), q_out), k_hist), k_conv), k_out), key_dots))) in
        qk_slots
            .iter_mut()
            .zip(
                hist_q
                    .chunks_exact(head_hist)
                    .zip(conv_q.chunks_exact_mut(head_hist))
                    .zip(out_q.chunks_exact_mut(head_out_len))
                    .zip(hist_k.chunks_exact(head_hist))
                    .zip(conv_k.chunks_exact_mut(head_hist))
                    .zip(out_k.chunks_exact_mut(head_out_len))
                    .zip(gdn_key_dots.chunks_exact_mut(head_dot_stride)),
            )
            .enumerate()
    {
        *slot = Some(FusedConvTask::QkAndDots {
            key_head,
            q_hist,
            q_conv,
            q_out,
            k_hist,
            k_conv,
            k_out,
            key_dots,
            error: None,
        });
    }
    for (val_head, (slot, ((v_hist, v_conv), v_out))) in v_slots
        .iter_mut()
        .zip(
            hist_v
                .chunks_exact(head_hist)
                .zip(conv_v.chunks_exact_mut(head_hist))
                .zip(out_v.chunks_exact_mut(head_out_len)),
        )
        .enumerate()
    {
        *slot = Some(FusedConvTask::Value {
            head: 2 * ssm_keys + val_head,
            v_hist,
            v_conv,
            v_out,
            error: None,
        });
    }

    dispatch_fused_conv_tasks(
        row_parallelism,
        tasks,
        mixed_ref,
        layer,
        geometry,
        arithmetic,
        count,
        width,
        hist_width,
        head_coeff,
        check,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Share exact GDN convolution, gating, and state stepping between standard and folded tiles."
)]
fn recurrent_tile_with_tape<'a>(
    layer: &'a RecurrentAttention,
    state: &mut LayerState,
    delta: &mut LayerDelta,
    geometry: &Geometry,
    arithmetic: Arithmetic,
    transforms: &Transforms,
    adapters: ActiveAdapters<'_>,
    adapter_scratch: &mut AdapterScratch,
    projection_scratch: &mut crate::kernels::MatvecScratch,
    previous_norm: TileReuse<'a>,
    count: usize,
    check: &dyn Fn() -> Result<()>,
    tile: &mut TiledPrefill,
    mut executor: Option<&mut (dyn crate::kernels::Pq2ProjectionExecutor + '_)>,
    mut folded: Option<&mut FoldedRecurrentLayerTape>,
    allow_fused: bool,
    allow_chunkwise_gdn: bool,
) -> Result<()> {
    let (
        LayerState::Recurrent {
            convolution: history,
            matrix: previous,
        },
        LayerDelta::Recurrent {
            convolution,
            matrix,
        },
    ) = (state, delta)
    else {
        return Err(invalid("chunkwise GDN requires recurrent state"));
    };
    if count > GDN_INPUT_CAPACITY {
        return Err(invalid("GDN tile count exceeds static input capacity"));
    }
    check()?;
    let previous_weight = project_tile_pair(
        transforms,
        geometry,
        arithmetic,
        adapters,
        adapter_scratch,
        projection_scratch,
        previous_norm,
        [&layer.qkv, &layer.gate],
        &tile.normalized[..count],
        &mut tile.mixed[..count],
        &mut tile.recurrent_gate[..count],
        &mut tile.transformed[..count],
        &mut tile.projector,
        executor.as_deref_mut(),
        check,
    )?;
    check()?;
    let _ = project_tile_pair(
        transforms,
        geometry,
        arithmetic,
        adapters,
        adapter_scratch,
        projection_scratch,
        previous_weight,
        [&layer.beta, &layer.alpha],
        &tile.normalized[..count],
        &mut tile.beta[..count],
        &mut tile.alpha[..count],
        &mut tile.transformed[..count],
        &mut tile.projector,
        executor.as_deref_mut(),
        check,
    )?;
    let width = geometry.ssm_head;
    let hist_width = geometry.convolution - 1;
    let conv_aligned = hist_width > 0
        && geometry.convolution_width().is_multiple_of(width)
        && width.is_multiple_of(4);
    let parallelize_conv = conv_aligned && tile.projector.row_parallelism().workers() > 1;
    let parallelize_post_conv = tile.projector.row_parallelism().workers() > 1 && count > 1;
    let conv_head_major = conv_aligned && count > 1;
    let chunkwise = allow_chunkwise_gdn && tile.chunkwise_gdn && folded.is_none();
    let head_dot_stride = key_dot_len(count);
    let use_shared_key_dots =
        chunkwise && width > 0 && geometry.ssm_values > geometry.ssm_keys && geometry.ssm_keys > 0;
    let fuse_conv_key_dots = allow_fused
        && conv_head_major
        && use_shared_key_dots
        && folded.is_none()
        && geometry.convolution_width() == (2 * geometry.ssm_keys + geometry.ssm_values) * width;
    if let Some(layer_tape) = folded.as_deref_mut() {
        layer_tape.capture_raw_conv(&tile.mixed[..count])?;
    }
    if conv_head_major && matches!(arithmetic, Arithmetic::PinnedSwift) {
        resize_into(history.len(), convolution)?;
    } else {
        copy_into(history, convolution)?;
    }
    resize_into(previous.len(), matrix)?;
    if conv_head_major {
        for attended in tile.attended.iter_mut().take(count) {
            check()?;
            resize_into(geometry.value_width(), attended)?;
            check()?;
        }
        let head_hist = width * hist_width;
        let head_coeff = width * geometry.convolution;
        let head_out_len = count * width;
        let num_conv_heads = geometry.convolution_width() / width;
        let qk_heads = (2 * geometry.key_width()) / width;
        resize_into(num_conv_heads * head_out_len, &mut tile.gdn_conv_outputs)?;
        let mixed_ref: &[Vec<f32>] = &tile.mixed[..count];
        if fuse_conv_key_dots {
            resize_into(geometry.ssm_keys * head_dot_stride, &mut tile.gdn_key_dots)?;
            run_fused_conv_and_key_dots(
                tile.projector.row_parallelism(),
                history,
                convolution,
                &mut tile.gdn_conv_outputs,
                &mut tile.gdn_key_dots,
                mixed_ref,
                layer,
                geometry,
                arithmetic,
                count,
                width,
                hist_width,
                head_dot_stride,
                check,
            )?;
        } else {
            tile.projector.row_parallelism().update_paired_chunks(
                convolution,
                head_hist,
                &mut tile.gdn_conv_outputs,
                head_out_len,
                |base_head, conv_chunk, out_chunk| {
                    for (offset, (head_conv, head_out)) in conv_chunk
                        .chunks_exact_mut(head_hist)
                        .zip(out_chunk.chunks_exact_mut(head_out_len))
                        .enumerate()
                    {
                        let head = base_head + offset;
                        run_conv_head_major(
                            head,
                            head < qk_heads,
                            &history[head * head_hist..(head + 1) * head_hist],
                            head_conv,
                            head_out,
                            mixed_ref,
                            layer,
                            geometry,
                            arithmetic,
                            width,
                            hist_width,
                            head_coeff,
                        )?;
                    }
                    Ok(())
                },
            )?;
        }
    } else {
        for token in 0..count {
            check()?;
            let mixed = &mut tile.mixed[token];
            if parallelize_conv {
                let head_hist = width * hist_width;
                let head_coeff = width * geometry.convolution;
                let qk_heads = (2 * geometry.key_width()) / width;
                tile.projector.row_parallelism().update_paired_chunks(
                    mixed,
                    width,
                    convolution,
                    head_hist,
                    |base_head, mixed_chunk, conv_chunk| {
                        for (offset, (head_mixed, head_conv)) in mixed_chunk
                            .chunks_exact_mut(width)
                            .zip(conv_chunk.chunks_exact_mut(head_hist))
                            .enumerate()
                        {
                            let head = base_head + offset;
                            let c_slice = layer
                                .convolution
                                .range(head * head_coeff..(head + 1) * head_coeff);
                            if matches!(arithmetic, Arithmetic::PinnedSwift) {
                                crate::kernels::pinned_convolution::step_silu_in_place_coefficients(
                                    head_conv,
                                    head_mixed,
                                    c_slice,
                                    geometry.convolution,
                                )?;
                            } else {
                                for (channel, value) in head_mixed.iter_mut().enumerate() {
                                    let projected = *value;
                                    let start = channel * hist_width;
                                    let coefficients = &c_slice.source()[channel
                                        * geometry.convolution
                                        ..(channel + 1) * geometry.convolution];
                                    *value = arithmetic.convolution_row(
                                        &head_conv[start..start + hist_width],
                                        projected,
                                        coefficients,
                                    )?;
                                    head_conv[start..start + hist_width].rotate_left(1);
                                    head_conv[start + hist_width - 1] = projected;
                                }
                                arithmetic.silu(head_mixed);
                            }
                            if head < qk_heads {
                                l2_norm(head_mixed, geometry.epsilon);
                            }
                        }
                        Ok(())
                    },
                )?;
            } else if matches!(arithmetic, Arithmetic::PinnedSwift) {
                crate::kernels::pinned_convolution::step_silu_in_place_coefficients(
                    convolution,
                    mixed,
                    layer.convolution.view(),
                    geometry.convolution,
                )?;
            } else {
                for (channel, value) in mixed.iter_mut().enumerate() {
                    let projected = *value;
                    let start = channel * hist_width;
                    let coefficients = &layer.convolution.view().source()
                        [channel * geometry.convolution..(channel + 1) * geometry.convolution];
                    *value = arithmetic.convolution_row(
                        &convolution[start..start + hist_width],
                        projected,
                        coefficients,
                    )?;
                    if geometry.convolution > 1 {
                        convolution[start..start + hist_width].rotate_left(1);
                        convolution[start + hist_width - 1] = projected;
                    }
                }
                arithmetic.silu(mixed);
            }
            resize_into(geometry.value_width(), &mut tile.attended[token])?;
            if !parallelize_post_conv {
                if !parallelize_conv {
                    for head in mixed[..2 * geometry.key_width()].chunks_exact_mut(width) {
                        l2_norm(head, geometry.epsilon);
                    }
                }
                for head in 0..geometry.ssm_values {
                    let (decay, beta) = gdn_decay_beta(
                        tile.alpha[token][head],
                        tile.beta[token][head],
                        layer.time_bias[head],
                        layer.decay[head],
                    );
                    tile.alpha[token][head] = decay;
                    tile.beta[token][head] = beta;
                }
            }
            check()?;
        }
    }
    let parallel_gdn_heads =
        tile.projector.row_parallelism().workers() > 1 && geometry.ssm_values > 1;
    let defer_decay_beta =
        (conv_head_major || parallelize_post_conv) && parallel_gdn_heads && folded.is_none();
    if conv_head_major || parallelize_post_conv {
        if !conv_head_major && !parallelize_conv {
            tile.projector.row_parallelism().update_chunks(
                &mut tile.mixed[..count],
                1,
                |_, mixed_chunk| {
                    for mixed in mixed_chunk {
                        for head in mixed[..2 * geometry.key_width()].chunks_exact_mut(width) {
                            l2_norm(head, geometry.epsilon);
                        }
                    }
                    Ok(())
                },
            )?;
        }
        if !defer_decay_beta {
            for (alpha, beta) in tile.alpha[..count].iter_mut().zip(&mut tile.beta[..count]) {
                for head in 0..geometry.ssm_values {
                    let (decay, next_beta) = gdn_decay_beta(
                        alpha[head],
                        beta[head],
                        layer.time_bias[head],
                        layer.decay[head],
                    );
                    alpha[head] = decay;
                    beta[head] = next_beta;
                }
            }
        }
    }
    if let Some(layer_tape) = folded.as_deref_mut() {
        layer_tape.capture_gdn_inputs(
            count,
            conv_head_major,
            &tile.gdn_conv_outputs,
            &tile.mixed[..count],
            &tile.alpha[..count],
            &tile.beta[..count],
        )?;
    }
    if use_shared_key_dots && !fuse_conv_key_dots {
        resize_into(geometry.ssm_keys * head_dot_stride, &mut tile.gdn_key_dots)?;
        let mixed_ref: &[Vec<f32>] = &tile.mixed[..count];
        let conv_ref: &[f32] = &tile.gdn_conv_outputs;
        let key_width = geometry.key_width();
        let head_out_len = count * width;
        tile.projector.row_parallelism().update_chunks(
            &mut tile.gdn_key_dots,
            head_dot_stride,
            |base_key, chunk| {
                for (offset, head_dots_all) in chunk.chunks_exact_mut(head_dot_stride).enumerate() {
                    let key_head = base_key + offset;
                    for (tokens, dot_range) in key_dot_chunks(count) {
                        let dots = &mut head_dots_all[dot_range];
                        if conv_head_major {
                            let c_start = tokens.start;
                            let c_end = tokens.end;
                            let q_head = &conv_ref[key_head * head_out_len + c_start * width
                                ..key_head * head_out_len + c_end * width];
                            let k_head_idx = geometry.ssm_keys + key_head;
                            let k_head = &conv_ref[k_head_idx * head_out_len + c_start * width
                                ..k_head_idx * head_out_len + c_end * width];
                            fill_key_dots_from_head_major(
                                arithmetic,
                                q_head,
                                k_head,
                                tokens.len(),
                                width,
                                dots,
                            )?;
                        } else {
                            fill_key_dots_from_token_major(
                                arithmetic,
                                &mixed_ref[tokens],
                                key_width,
                                width,
                                key_head,
                                dots,
                            )?;
                        }
                    }
                }
                Ok(())
            },
        )?;
    }
    let norm = RmsNormWeights::new(&layer.norm)?;
    let mut output_reuse = TileReuse::default();
    if parallel_gdn_heads {
        if chunkwise {
            for _ in 0..geometry.ssm_values {
                check()?;
            }
        }
        let head_state_len = width * width;
        let head_out_len = count * width;
        resize_into(
            geometry.ssm_values * head_out_len,
            &mut tile.gdn_head_outputs,
        )?;
        let value_width = geometry.value_width();
        let fused_hadamard_signs = if !adapters.has_target(&layer.output.name)
            && count <= GDN_INPUT_CAPACITY
            && let BlockHadamard::Eligible(valid_signs) =
                transforms.fuse_gdn_grouped_hadamard_48x8_signs(&layer.output, geometry)
        {
            for target in &mut tile.transformed[..count] {
                resize_into(value_width, target)?;
            }
            Some(valid_signs)
        } else {
            None
        };
        let mixed_ref: &[Vec<f32>] = &tile.mixed[..count];
        let conv_ref: Option<&[f32]> = conv_head_major.then_some(&tile.gdn_conv_outputs[..]);
        let alpha_ref: &[Vec<f32>] = &tile.alpha[..count];
        let beta_ref: &[Vec<f32>] = &tile.beta[..count];
        let gate_ref: &[Vec<f32>] = &tile.recurrent_gate[..count];
        let prev_ref: &[f32] = previous;
        let key_dots_ref: Option<&[f32]> = use_shared_key_dots.then_some(&tile.gdn_key_dots[..]);
        let ctx = PrefillParallelHeadContext {
            geometry,
            arithmetic,
            layer,
            norm,
            width,
            count,
            head_out_len,
            head_dot_stride,
            defer_decay_beta,
            chunkwise,
            mixed_ref,
            conv_ref,
            alpha_ref,
            beta_ref,
            gate_ref,
            prev_ref,
            key_dots_ref,
        };
        if let Some(valid_signs) = fused_hadamard_signs {
            let remaining: [std::sync::atomic::AtomicU8; 6] =
                std::array::from_fn(|_| std::sync::atomic::AtomicU8::new(8));
            let finished_heads: [std::sync::OnceLock<&mut [f32]>; 48] =
                std::array::from_fn(|_| std::sync::OnceLock::new());
            let mut tok_block_arrays: [[&mut [f32]; GDN_INPUT_CAPACITY]; 6] =
                std::array::from_fn(|_| std::array::from_fn(|_| &mut [][..]));
            for (tok, transformed_tok) in tile.transformed[..count].iter_mut().enumerate() {
                for (block_idx, block_slice) in transformed_tok
                    .as_chunks_mut::<1024>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    tok_block_arrays[block_idx][tok] = block_slice.as_mut_slice();
                }
            }
            let block_out_slots: [std::sync::Mutex<Option<[&mut [f32]; GDN_INPUT_CAPACITY]>>; 6] =
                tok_block_arrays.map(|arr| std::sync::Mutex::new(Some(arr)));
            let mut tasks: [Option<PrefillGdnHeadTask<'_>>; 48] = std::array::from_fn(|_| None);
            for (source_head, (head_matrix, head_out)) in matrix
                .chunks_exact_mut(head_state_len)
                .zip(tile.gdn_head_outputs.chunks_exact_mut(head_out_len))
                .enumerate()
            {
                let target_head = (source_head % 16) * 3 + (source_head / 16);
                tasks[target_head] = Some(PrefillGdnHeadTask {
                    target_head,
                    source_head,
                    head_matrix,
                    head_out: Some(head_out),
                    error: None,
                });
            }
            tile.projector.row_parallelism().dispatch_tasks_with_wait(
                &mut tasks,
                |_, slot| {
                    let Some(task) = slot else {
                        return;
                    };
                    let Some(head_out) = task.head_out.take() else {
                        task.error = Some(invalid("missing prefill GDN head output slice"));
                        return;
                    };
                    if let Err(err) = run_prefill_gdn_parallel_head(
                        &ctx,
                        task.source_head,
                        task.head_matrix,
                        head_out,
                    ) {
                        task.error = Some(err);
                        return;
                    }
                    if finished_heads[task.target_head].set(head_out).is_err() {
                        task.error = Some(invalid("duplicate prefill GDN head completion"));
                        return;
                    }
                    let block_idx = task.target_head / 8;
                    if remaining[block_idx].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                        let taken = {
                            let Ok(mut guard) = block_out_slots[block_idx].lock() else {
                                task.error =
                                    Some(invalid("prefill GDN block output lock poisoned"));
                                return;
                            };
                            guard.take()
                        };
                        let Some(mut tok_blocks) = taken else {
                            task.error = Some(invalid("missing prefill GDN block output slices"));
                            return;
                        };
                        for (tok, out_block) in tok_blocks[..count].iter_mut().enumerate() {
                            if let Err(err) = super::super::hadamard_grouped_block_from_heads(
                                &finished_heads,
                                block_idx,
                                tok,
                                valid_signs,
                                out_block,
                            ) {
                                task.error = Some(err);
                                return;
                            }
                        }
                    }
                },
                || {},
            )?;
            if let Some(err) = tasks
                .iter_mut()
                .find_map(|slot| slot.as_mut().and_then(|task| task.error.take()))
            {
                return Err(err);
            }
            output_reuse = TileReuse {
                basis: Some(&layer.output),
                prepared: None,
            };
        } else {
            tile.projector.row_parallelism().update_paired_chunks(
                matrix,
                head_state_len,
                &mut tile.gdn_head_outputs,
                head_out_len,
                |base_head, matrix_chunk, out_chunk| {
                    for (offset, (head_matrix, head_out)) in matrix_chunk
                        .chunks_exact_mut(head_state_len)
                        .zip(out_chunk.chunks_exact_mut(head_out_len))
                        .enumerate()
                    {
                        run_prefill_gdn_parallel_head(
                            &ctx,
                            base_head + offset,
                            head_matrix,
                            head_out,
                        )?;
                    }
                    Ok(())
                },
            )?;
            if !adapters.has_target(&layer.output.name)
                && let BlockHadamard::Eligible(valid_signs) =
                    transforms.grouped_block_hadamard_for(&layer.output, geometry)
            {
                let head_outputs = &tile.gdn_head_outputs;
                let parallelism = tile.projector.row_parallelism();
                if count > 1 {
                    let single_worker = RowParallelism::default();
                    parallelism.update_chunks(
                        &mut tile.transformed[..count],
                        1,
                        |base_tok, chunk| {
                            for (offset, target) in chunk.iter_mut().enumerate() {
                                let tok = base_tok + offset;
                                transforms
                                    .transform_grouped_strided_with_signs_into_with_parallelism(
                                        &head_outputs[tok * width..],
                                        head_out_len,
                                        geometry,
                                        valid_signs,
                                        &single_worker,
                                        target,
                                    )?;
                            }
                            Ok(())
                        },
                    )?;
                } else {
                    transforms.transform_grouped_strided_with_signs_into_with_parallelism(
                        head_outputs,
                        head_out_len,
                        geometry,
                        valid_signs,
                        parallelism,
                        &mut tile.transformed[0],
                    )?;
                }
                output_reuse = TileReuse {
                    basis: Some(&layer.output),
                    prepared: None,
                };
            } else if count > 1 {
                let head_outputs = &tile.gdn_head_outputs;
                let ssm_values = geometry.ssm_values;
                tile.projector.row_parallelism().update_chunks(
                    &mut tile.attended[..count],
                    1,
                    |base_tok, chunk| {
                        for (offset, attended_tok) in chunk.iter_mut().enumerate() {
                            let tok = base_tok + offset;
                            for head_index in 0..ssm_values {
                                let src_start = head_index * head_out_len + tok * width;
                                attended_tok[head_index * width..(head_index + 1) * width]
                                    .copy_from_slice(&head_outputs[src_start..src_start + width]);
                            }
                        }
                        Ok(())
                    },
                )?;
            } else {
                for head_index in 0..geometry.ssm_values {
                    let head_out = &tile.gdn_head_outputs
                        [head_index * head_out_len..(head_index + 1) * head_out_len];
                    tile.attended[0][head_index * width..(head_index + 1) * width]
                        .copy_from_slice(&head_out[..width]);
                }
            }
        }
        if chunkwise {
            tile.statistics.chunkwise_gdn_heads = tile
                .statistics
                .chunkwise_gdn_heads
                .saturating_add(u64::try_from(geometry.ssm_values)?);
        }
    } else {
        let mut inputs: [ChunkTokenInput<'_>; GDN_INPUT_CAPACITY] =
            std::array::from_fn(|_| ChunkTokenInput {
                query: &[],
                key: &[],
                value: &[],
                decay: 0.0,
                beta: 0.0,
            });
        let head_out_len = count * width;
        resize_into(head_out_len, &mut tile.gdn_head_outputs)?;
        with_worker_carry_state(|carry_state| -> Result<()> {
            for head_index in 0..geometry.ssm_values {
                if chunkwise {
                    check()?;
                }
                let key_head = head_index % geometry.ssm_keys;
                if conv_head_major {
                    let conv_ref: &[f32] = &tile.gdn_conv_outputs;
                    let q_head = &conv_ref[key_head * head_out_len..(key_head + 1) * head_out_len];
                    let k_head_idx = geometry.ssm_keys + key_head;
                    let k_head =
                        &conv_ref[k_head_idx * head_out_len..(k_head_idx + 1) * head_out_len];
                    let v_head_idx = 2 * geometry.ssm_keys + head_index;
                    let v_head =
                        &conv_ref[v_head_idx * head_out_len..(v_head_idx + 1) * head_out_len];
                    for (token, slot) in inputs[..count].iter_mut().enumerate() {
                        *slot = ChunkTokenInput {
                            query: &q_head[token * width..(token + 1) * width],
                            key: &k_head[token * width..(token + 1) * width],
                            value: &v_head[token * width..(token + 1) * width],
                            decay: tile.alpha[token][head_index],
                            beta: tile.beta[token][head_index],
                        };
                    }
                } else {
                    for (token, slot) in inputs[..count].iter_mut().enumerate() {
                        let mixed = &tile.mixed[token];
                        *slot = ChunkTokenInput {
                            query: &mixed[key_head * width..(key_head + 1) * width],
                            key: &mixed[geometry.key_width() + key_head * width
                                ..geometry.key_width() + (key_head + 1) * width],
                            value: &mixed[2 * geometry.key_width() + head_index * width
                                ..2 * geometry.key_width() + (head_index + 1) * width],
                            decay: tile.alpha[token][head_index],
                            beta: tile.beta[token][head_index],
                        };
                    }
                }
                let range = head_index * width * width..(head_index + 1) * width * width;
                if chunkwise {
                    let head_dots = use_shared_key_dots.then(|| {
                        &tile.gdn_key_dots
                            [key_head * head_dot_stride..(key_head + 1) * head_dot_stride]
                    });
                    chunkwise_head_subchunks_into(
                        arithmetic,
                        &previous[range.clone()],
                        &inputs[..count],
                        head_dots,
                        width,
                        carry_state,
                        &mut matrix[range],
                        &mut tile.gdn_head_outputs,
                    )?;
                } else {
                    sequential_head_into(
                        arithmetic,
                        &previous[range.clone()],
                        &inputs[..count],
                        &mut matrix[range],
                        &mut tile.gdn_head_outputs,
                    )?;
                }
                for token in 0..count {
                    let token_out = &tile.gdn_head_outputs[token * width..(token + 1) * width];
                    arithmetic.normalize_swiglu_into(
                        token_out,
                        norm,
                        geometry.epsilon,
                        &tile.recurrent_gate[token][head_index * width..(head_index + 1) * width],
                        &mut tile.attended[token][head_index * width..(head_index + 1) * width],
                    )?;
                }
                if chunkwise {
                    tile.statistics.chunkwise_gdn_heads =
                        tile.statistics.chunkwise_gdn_heads.saturating_add(1);
                }
            }
            Ok(())
        })?;
    }
    check()?;
    let _ = project_tile(
        transforms,
        geometry,
        arithmetic,
        adapters,
        adapter_scratch,
        projection_scratch,
        output_reuse,
        &layer.output,
        &tile.attended[..count],
        &mut tile.attention[..count],
        &mut tile.transformed[..count],
        &mut tile.projector,
        executor,
        check,
    )?;
    if folded.is_none() {
        finite(convolution, "convolution state")?;
        std::mem::swap(history, convolution);
        std::mem::swap(previous, matrix);
    }
    Ok(())
}

struct PrefillParallelHeadContext<'a> {
    geometry: &'a Geometry,
    arithmetic: Arithmetic,
    layer: &'a RecurrentAttention,
    norm: RmsNormWeights<'a>,
    width: usize,
    count: usize,
    head_out_len: usize,
    head_dot_stride: usize,
    defer_decay_beta: bool,
    chunkwise: bool,
    mixed_ref: &'a [Vec<f32>],
    conv_ref: Option<&'a [f32]>,
    alpha_ref: &'a [Vec<f32>],
    beta_ref: &'a [Vec<f32>],
    gate_ref: &'a [Vec<f32>],
    prev_ref: &'a [f32],
    key_dots_ref: Option<&'a [f32]>,
}

struct PrefillGdnHeadTask<'a> {
    target_head: usize,
    source_head: usize,
    head_matrix: &'a mut [f32],
    head_out: Option<&'a mut [f32]>,
    error: Option<crate::Error>,
}

fn populate_prefill_head_inputs<'a>(
    ctx: &'a PrefillParallelHeadContext<'a>,
    head_index: usize,
    key_head: usize,
    inputs: &mut [ChunkTokenInput<'a>],
) {
    let geometry = ctx.geometry;
    let width = ctx.width;
    let count = ctx.count;
    let head_out_len = ctx.head_out_len;
    let head_time_bias = ctx.layer.time_bias[head_index];
    let head_decay = ctx.layer.decay[head_index];
    for (token, slot) in inputs[..count].iter_mut().enumerate() {
        let (decay, beta) = if ctx.defer_decay_beta {
            gdn_decay_beta(
                ctx.alpha_ref[token][head_index],
                ctx.beta_ref[token][head_index],
                head_time_bias,
                head_decay,
            )
        } else {
            (
                ctx.alpha_ref[token][head_index],
                ctx.beta_ref[token][head_index],
            )
        };
        let (query, key, value) = ctx.conv_ref.map_or_else(
            || {
                let mixed = &ctx.mixed_ref[token];
                (
                    &mixed[key_head * width..(key_head + 1) * width],
                    &mixed[geometry.key_width() + key_head * width
                        ..geometry.key_width() + (key_head + 1) * width],
                    &mixed[2 * geometry.key_width() + head_index * width
                        ..2 * geometry.key_width() + (head_index + 1) * width],
                )
            },
            |conv_ref| {
                let q_head = &conv_ref[key_head * head_out_len..(key_head + 1) * head_out_len];
                let k_head_idx = geometry.ssm_keys + key_head;
                let k_head = &conv_ref[k_head_idx * head_out_len..(k_head_idx + 1) * head_out_len];
                let v_head_idx = 2 * geometry.ssm_keys + head_index;
                let v_head = &conv_ref[v_head_idx * head_out_len..(v_head_idx + 1) * head_out_len];
                (
                    &q_head[token * width..(token + 1) * width],
                    &k_head[token * width..(token + 1) * width],
                    &v_head[token * width..(token + 1) * width],
                )
            },
        );
        *slot = ChunkTokenInput {
            query,
            key,
            value,
            decay,
            beta,
        };
    }
}

fn run_prefill_gdn_parallel_head(
    ctx: &PrefillParallelHeadContext<'_>,
    head_index: usize,
    head_matrix: &mut [f32],
    head_out: &mut [f32],
) -> Result<()> {
    with_worker_carry_state(|carry_state| {
        let mut inputs: [ChunkTokenInput<'_>; GDN_INPUT_CAPACITY] =
            std::array::from_fn(|_| ChunkTokenInput {
                query: &[],
                key: &[],
                value: &[],
                decay: 0.0,
                beta: 0.0,
            });
        let geometry = ctx.geometry;
        let width = ctx.width;
        let count = ctx.count;
        let head_state_len = width * width;
        let key_head = head_index % geometry.ssm_keys;
        populate_prefill_head_inputs(ctx, head_index, key_head, &mut inputs);
        let prev_head =
            &ctx.prev_ref[head_index * head_state_len..(head_index + 1) * head_state_len];
        if ctx.chunkwise {
            let head_dots = ctx.key_dots_ref.map(|dots| {
                &dots[key_head * ctx.head_dot_stride..(key_head + 1) * ctx.head_dot_stride]
            });
            chunkwise_head_subchunks_into(
                ctx.arithmetic,
                prev_head,
                &inputs[..count],
                head_dots,
                width,
                carry_state,
                head_matrix,
                head_out,
            )?;
        } else {
            sequential_head_into(
                ctx.arithmetic,
                prev_head,
                &inputs[..count],
                head_matrix,
                head_out,
            )?;
        }
        for token in 0..count {
            let token_out = &mut head_out[token * width..(token + 1) * width];
            ctx.arithmetic.normalize_swiglu_in_place(
                token_out,
                ctx.norm,
                geometry.epsilon,
                &ctx.gate_ref[token][head_index * width..(head_index + 1) * width],
            )?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x1_temporal_gdn_prefill_consumer_matches_defensive_rows() -> Result<()> {
        let width = 128_usize;
        let previous: Vec<f32> = (0..width * width)
            .map(|i| {
                if i.is_multiple_of(3) {
                    -0.015_625
                } else {
                    0.03125
                }
            })
            .collect();
        let key = vec![0.25; width];
        let query = vec![-0.125; width];
        let values = vec![0.0625; width];
        let inputs = [
            ChunkTokenInput {
                query: &query,
                key: &key,
                value: &values,
                decay: 0.875,
                beta: 0.625,
            },
            ChunkTokenInput {
                query: &key,
                key: &query,
                value: &values,
                decay: -0.25,
                beta: 0.375,
            },
        ];
        let mut actual = vec![f32::NAN; previous.len()];
        let mut output = vec![f32::NAN; inputs.len() * width];
        sequential_head_into(
            Arithmetic::PinnedSwift,
            &previous,
            &inputs,
            &mut actual,
            &mut output,
        )?;
        let mut expected = vec![0.0_f32; previous.len()];
        let mut expected_output = vec![0.0_f32; output.len()];
        let scale = 1.0 / small_float(width)?.sqrt();
        for (row, (previous, expected)) in previous
            .chunks_exact(width)
            .zip(expected.chunks_exact_mut(width))
            .enumerate()
        {
            Arithmetic::PinnedSwift.gdn_step_row_tokens_from(
                previous,
                expected,
                &inputs,
                row,
                width,
                scale,
                &mut expected_output,
            )?;
        }
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            output
                .iter()
                .zip(&expected_output)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::suboptimal_flops,
        reason = "Independent ordinary recurrence uses explicit multiply/add rather than chunk identities."
    )]
    fn chunkwise_gdn_triangular_solve_matches_sequential_signed_and_zero_decay() -> Result<()> {
        let queries = [[0.5, -0.25], [-0.25, 0.5], [0.25, 0.125], [-0.5, -0.25]];
        let keys = [[0.25, -0.5], [-0.5, 0.25], [0.5, 0.25], [-0.125, -0.5]];
        let values = [[0.5, -0.75], [-1.0, 0.25], [0.125, -0.5], [-0.75, -0.125]];
        for decays in [[0.5, 0.75, 0.25, 0.875], [0.5, 0.0, 0.25, 0.875], [0.0; 4]] {
            let inputs: Vec<_> = (0..4)
                .map(|token| ChunkTokenInput {
                    query: &queries[token],
                    key: &keys[token],
                    value: &values[token],
                    decay: decays[token],
                    beta: [0.125, 0.25, 0.75, 0.5][token],
                })
                .collect();
            let previous = [0.125, -0.25, -0.5, 0.75];
            let mut expected = previous;
            let mut expected_outputs = Vec::new();
            for input in &inputs {
                for element in &mut expected {
                    *element *= input.decay;
                }
                for (row, &value) in expected.as_chunks_mut::<2>().0.iter_mut().zip(input.value) {
                    let predicted = row[0] * input.key[0] + row[1] * input.key[1];
                    let delta = (value - predicted) * input.beta;
                    for (element, &key) in row.iter_mut().zip(input.key) {
                        *element += delta * key;
                    }
                    expected_outputs
                        .push((row[0] * input.query[0] + row[1] * input.query[1]) / 2.0_f32.sqrt());
                }
            }
            for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
                let mut actual = [0.0; 4];
                let mut outputs = Vec::new();
                chunkwise_head(arithmetic, &previous, &inputs, &mut actual, &mut outputs)?;
                for (&actual, &expected) in actual
                    .iter()
                    .chain(&outputs)
                    .zip(expected.iter().chain(&expected_outputs))
                {
                    assert!((actual - expected).abs() <= 0.000_001);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_rejects_invalid_shapes_and_gates() {
        let input = ChunkTokenInput {
            query: &[1.0],
            key: &[1.0],
            value: &[1.0],
            decay: -0.5,
            beta: 0.5,
        };
        assert!(
            chunkwise_head(
                Arithmetic::Source,
                &[0.0],
                &[input],
                &mut [0.0],
                &mut Vec::new()
            )
            .is_err()
        );
        assert!(chunkwise_head(Arithmetic::Source, &[], &[], &mut [], &mut Vec::new()).is_err());
    }

    #[test]
    #[expect(
        clippy::suboptimal_flops,
        reason = "Verifies bit-for-bit parity against the single-row WY reference."
    )]
    fn chunkwise_gdn_four_row_and_vector_update_matches_single_row_bits() -> Result<()> {
        for width in [6, 16, 18, 32] {
            let count = 6;
            let q_buf: Vec<f32> = (0..count * width)
                .map(|i| {
                    let s = i16::try_from((i * 37 + 11) % 64).unwrap_or(0) - 32;
                    f32::from(s) * 0.03125
                })
                .collect();
            let k_buf: Vec<f32> = (0..count * width)
                .map(|i| {
                    let s = i16::try_from((i * 53 + 7) % 64).unwrap_or(0) - 32;
                    f32::from(s) * 0.03125
                })
                .collect();
            let v_buf: Vec<f32> = (0..count * width)
                .map(|i| {
                    let s = i16::try_from((i * 29 + 3) % 64).unwrap_or(0) - 32;
                    f32::from(s) * 0.03125
                })
                .collect();
            let prev: Vec<f32> = (0..width * width)
                .map(|i| {
                    let s = i16::try_from((i * 19 + 5) % 64).unwrap_or(0) - 32;
                    f32::from(s) * 0.015_625
                })
                .collect();
            let betas = [0.25_f32, 0.5, 0.375, 0.625, 0.75, 0.125];
            for decays in [
                [0.875_f32, 0.75, 0.625, 0.5, 0.9375, 0.8125],
                [0.875, 0.0, 0.625, -0.0, 0.9375, 0.8125],
                [f32::MIN_POSITIVE, 0.125, f32::MIN_POSITIVE, 1.0, 0.75, 0.25],
            ] {
                let inputs: Vec<_> = (0..count)
                    .map(|t| ChunkTokenInput {
                        query: &q_buf[t * width..(t + 1) * width],
                        key: &k_buf[t * width..(t + 1) * width],
                        value: &v_buf[t * width..(t + 1) * width],
                        decay: decays[t],
                        beta: betas[t],
                    })
                    .collect();

                for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
                    let mut actual_mat = vec![0.0_f32; width * width];
                    let mut actual_out = Vec::new();
                    chunkwise_head(arithmetic, &prev, &inputs, &mut actual_mat, &mut actual_out)?;

                    let mut ref_mat = vec![0.0_f32; width * width];
                    let mut ref_out = vec![0.0_f32; count * width];
                    let scale = 1.0 / small_float(width)?.sqrt();
                    for (r, state) in prev.chunks_exact(width).enumerate() {
                        let mut deltas = [0.0_f32; 32];
                        let mut cum = 1.0_f32;
                        for t in 0..count {
                            cum *= inputs[t].decay;
                            let (key_dot, query_dot) =
                                arithmetic.gdn_dot_pair(state, inputs[t].key, inputs[t].query)?;
                            let mut predicted = cum * key_dot;
                            for (p, &d) in deltas[..t].iter().enumerate() {
                                let mut prod = 1.0_f32;
                                for step in ((p + 1)..=t).rev() {
                                    prod *= inputs[step].decay;
                                }
                                let (_, k_dot) = arithmetic.gdn_dot_pair(
                                    inputs[p].key,
                                    inputs[t].query,
                                    inputs[t].key,
                                )?;
                                predicted += (prod * k_dot) * d;
                            }
                            deltas[t] = (inputs[t].value[r] - predicted) * inputs[t].beta;
                            let mut value = cum * query_dot;
                            for (p, &d) in deltas[..=t].iter().enumerate() {
                                let mut prod = 1.0_f32;
                                for step in ((p + 1)..=t).rev() {
                                    prod *= inputs[step].decay;
                                }
                                let q_dot = arithmetic.gdn_dot(inputs[p].key, inputs[t].query)?;
                                value += (prod * q_dot) * d;
                            }
                            ref_out[t * width + r] = value * scale;
                        }
                        let row_slice = &mut ref_mat[r * width..(r + 1) * width];
                        scale_slice_into(state, cum, row_slice);
                        for (p, &d) in deltas[..count].iter().enumerate() {
                            let mut prod = 1.0_f32;
                            for step in ((p + 1)..count).rev() {
                                prod *= inputs[step].decay;
                            }
                            add_scaled_slice_in_place(row_slice, inputs[p].key, prod * d);
                        }
                    }
                    for (a, b) in actual_mat.iter().zip(&ref_mat) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                    for (a, b) in actual_out.iter().zip(&ref_out) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    fn verify_eight_row_neon_case(width: usize, count: usize) -> Result<()> {
        let prev: Vec<f32> = (0..width * width)
            .map(|i| [0.125_f32, -0.0625, 0.03125, -0.0, 0.25][i % 5])
            .collect();
        let q_buf: Vec<f32> = (0..count * width)
            .map(|i| f32::from(i8::try_from((i * 19) % 31).unwrap_or(0) - 15) * 0.03125)
            .collect();
        let k_buf: Vec<f32> = (0..count * width)
            .map(|i| f32::from(i8::try_from((i * 23) % 31).unwrap_or(0) - 15) * 0.03125)
            .collect();
        let v_buf: Vec<f32> = (0..count * width)
            .map(|i| f32::from(i8::try_from((i * 29) % 31).unwrap_or(0) - 15) * 0.03125)
            .collect();
        let inputs: Vec<_> = (0..count)
            .map(|t| ChunkTokenInput {
                query: &q_buf[t * width..(t + 1) * width],
                key: &k_buf[t * width..(t + 1) * width],
                value: &v_buf[t * width..(t + 1) * width],
                decay: [0.875_f32, 0.75, 0.0, 0.9375, 0.5][t % 5],
                beta: [0.25_f32, 0.625, 1.0, 0.375, 0.5][t % 5],
            })
            .collect();
        let mut cross_key = [[0.0_f32; 32]; 32];
        let mut cross_query = [[0.0_f32; 32]; 32];
        let mut cumulative = [0.0_f32; 32];
        let mut last_products = [0.0_f32; 32];
        let mut acc = 1.0_f32;
        for t in 0..count {
            acc *= inputs[t].decay;
            cumulative[t] = acc;
            last_products[t] = if t == count - 1 { 1.0 } else { 0.85 };
            for p in 0..=t {
                cross_key[t][p] =
                    f32::from(i8::try_from((t * 7 + p * 3) % 9).unwrap_or(0) - 4) * 0.125;
                cross_query[t][p] =
                    f32::from(i8::try_from((t * 5 + p * 11) % 9).unwrap_or(0) - 4) * 0.125;
            }
        }
        let scale = 1.0 / small_float(width)?.sqrt();
        for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
            let mut scalar_out = vec![f32::NAN; count * width];
            let mut scalar_sd = [[0.0_f32; 8]; 32];
            let base_row = (width / 8 - 1) * 8;
            let states: [&[f32]; 8] =
                std::array::from_fn(|r| &prev[(base_row + r) * width..(base_row + r + 1) * width]);
            chunkwise_eight_rows_scalar(
                arithmetic,
                Some(&states),
                &inputs,
                &cumulative,
                &cross_key,
                &cross_query,
                &last_products,
                base_row,
                width,
                scale,
                &mut scalar_out,
                &mut scalar_sd,
            )?;
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            {
                let mut neon_out = vec![f32::NAN; count * width];
                let mut neon_sd = [[0.0_f32; 8]; 32];
                assert!(try_chunkwise_eight_rows_neon(
                    arithmetic,
                    Some(&states),
                    &inputs,
                    &cumulative,
                    &cross_key,
                    &cross_query,
                    &last_products,
                    base_row,
                    width,
                    scale,
                    &mut neon_out,
                    &mut neon_sd,
                )?);
                for tok in 0..count {
                    for sub in 0..8 {
                        let idx = tok * width + base_row + sub;
                        assert_eq!(neon_out[idx].to_bits(), scalar_out[idx].to_bits());
                    }
                }
                for (n_row, s_row) in neon_sd[..count].iter().zip(&scalar_sd[..count]) {
                    for (n_val, s_val) in n_row.iter().zip(s_row) {
                        assert_eq!(n_val.to_bits(), s_val.to_bits());
                    }
                }
            }
            let mut head_mat = vec![0.0_f32; width * width];
            let mut head_out = Vec::new();
            chunkwise_head(arithmetic, &prev, &inputs, &mut head_mat, &mut head_out)?;
            assert_eq!(head_out.len(), count * width);
        }
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_eight_row_neon_matches_scalar_at_zero_ulp() -> Result<()> {
        for width in [64_usize, 128] {
            for count in 1..=32_usize {
                verify_eight_row_neon_case(width, count)?;
            }
        }
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_cold_state_dots_preserve_output_and_state_bits() -> Result<()> {
        let width = 128;
        let count = 16;
        let mut query = vec![-0.0_f32; width];
        query[0] = -0.25;
        query[width - 1] = 0.25;
        let mut key = vec![0.0_f32; width];
        key[0] = -0.125;
        key[width - 1] = 0.125;
        let mut value = vec![-0.0_f32; width];
        value[0] = -0.5;
        value[width - 1] = 0.5;
        let inputs = vec![
            ChunkTokenInput {
                query: &query,
                key: &key,
                value: &value,
                decay: 0.875,
                beta: 0.5,
            };
            count
        ];
        let mut previous = vec![0.0_f32; width * width];
        let mut cold_matrix = vec![f32::NAN; previous.len()];
        let mut ordinary_matrix = cold_matrix.clone();
        let mut cold_output = vec![f32::NAN; count * width];
        let mut ordinary_output = cold_output.clone();
        chunkwise_head_into(
            Arithmetic::PinnedSwift,
            &previous,
            &inputs,
            None,
            &mut cold_matrix,
            &mut cold_output,
        )?;
        // Negative zero takes the original dot path. This lane gets a
        // nonzero update, so its input sign cannot affect the state bits.
        previous[width * width - 1] = -0.0;
        chunkwise_head_into(
            Arithmetic::PinnedSwift,
            &previous,
            &inputs,
            None,
            &mut ordinary_matrix,
            &mut ordinary_output,
        )?;
        assert!(ordinary_matrix[width * width - 1] > 0.0);
        assert!(
            cold_matrix
                .iter()
                .chain(&cold_output)
                .zip(ordinary_matrix.iter().chain(&ordinary_output))
                .all(|(cold, ordinary)| cold.to_bits() == ordinary.to_bits())
        );
        previous[width * width - 1] = 0.125;
        chunkwise_head_into(
            Arithmetic::PinnedSwift,
            &previous,
            &inputs,
            None,
            &mut ordinary_matrix,
            &mut ordinary_output,
        )?;
        assert_ne!(
            ordinary_output[width - 1].to_bits(),
            cold_output[width - 1].to_bits()
        );
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_cold_state_rejects_nonfinite_inputs_with_shared_dots() {
        let finite_row = [0.25_f32; 8];
        let mut poison_row = finite_row;
        poison_row[7] = f32::INFINITY;
        let first = ChunkTokenInput {
            query: &finite_row,
            key: &finite_row,
            value: &finite_row,
            decay: 0.5,
            beta: 0.5,
        };
        let previous = [0.0_f32; 64];
        let shared_dots = [0.0_f32; 4];
        for second in [
            ChunkTokenInput {
                query: &poison_row,
                ..first
            },
            ChunkTokenInput {
                key: &poison_row,
                ..first
            },
        ] {
            let mut matrix = previous;
            let mut output = [0.0_f32; 16];
            assert!(
                chunkwise_head_into(
                    Arithmetic::PinnedSwift,
                    &previous,
                    &[first, second],
                    Some(&shared_dots),
                    &mut matrix,
                    &mut output,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn chunkwise_gdn_rejects_truncated_shared_dots_before_writes() -> Result<()> {
        let input = ChunkTokenInput {
            query: &[0.125],
            key: &[0.25],
            value: &[0.5],
            decay: 1.0,
            beta: 1.0,
        };
        for (count, dot_count) in [(2, 4), (33, 1025)] {
            let inputs = vec![input; count];
            let dots = vec![0.0; dot_count - 1];
            let mut state = [0.5];
            let mut output = vec![0.25; count];
            let mut carry_state = Vec::new();
            let Err(error) = chunkwise_head_subchunks_into(
                Arithmetic::PinnedSwift,
                &[0.125],
                &inputs,
                Some(&dots),
                1,
                &mut carry_state,
                &mut state,
                &mut output,
            ) else {
                return Err(invalid("truncated shared key dots must be rejected"));
            };
            assert!(error.to_string().contains("shared key dot geometry"));
            assert_eq!(state.map(f32::to_bits), [0.5_f32.to_bits()]);
            assert!(
                output
                    .iter()
                    .all(|value| value.to_bits() == 0.25_f32.to_bits())
            );
            assert_eq!(carry_state.len(), 0);
        }
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_checks_wy_state_overflow_before_output() {
        for (width, row) in [(16, 15), (17, 15), (17, 16), (24, 23)] {
            let mut key = vec![0.0_f32; width];
            key[width - 1] = 2.0;
            let mut value = vec![0.0_f32; width];
            value[row] = f32::MAX;
            let previous = vec![0.0_f32; width * width];
            let mut matrix = vec![f32::NAN; previous.len()];
            let mut output = vec![f32::NAN; width];
            for query_last in [0.0, 2.0] {
                let mut query = vec![0.0_f32; width];
                query[width - 1] = query_last;
                let inputs = [ChunkTokenInput {
                    query: &query,
                    key: &key,
                    value: &value,
                    decay: 0.5,
                    beta: 1.0,
                }];
                let result = chunkwise_head_into(
                    Arithmetic::PinnedSwift,
                    &previous,
                    &inputs,
                    None,
                    &mut matrix,
                    &mut output,
                );
                assert!(
                    result.as_ref().is_err_and(|error| error
                        .to_string()
                        .contains("nonfinite values in chunkwise GDN state")),
                    "expected a nonfinite chunkwise GDN state error, got {result:?}"
                );
                assert!(matrix[(row + 1) * width - 1].is_infinite());
                assert_eq!(output[row].is_infinite(), query_last > 0.0);
            }
        }
    }

    fn build_folded_carry_tape(
        kept: usize,
        geometry: &Geometry,
    ) -> Result<FoldedRecurrentLayerTape> {
        let max_tokens = crate::speculative::MAX_SPECULATIVE_DRAFT_TOKENS;
        let conv_width = geometry.convolution_width();
        let mut tape = FoldedRecurrentLayerTape::new(max_tokens, geometry)?;
        for tok in 0..kept {
            for c in 0..conv_width {
                tape.carried_raw_conv
                    .push((f32::from(i8::try_from((tok + c) % 7).unwrap_or(0)) - 3.0) * 0.125);
            }
            for c in 0..geometry.key_width() {
                tape.carried_keys
                    .push((f32::from(i8::try_from((tok * 3 + c) % 9).unwrap_or(0)) - 4.0) * 0.0625);
            }
            for c in 0..geometry.value_width() {
                tape.carried_values
                    .push((f32::from(i8::try_from((tok * 5 + c) % 9).unwrap_or(0)) - 4.0) * 0.0625);
            }
            for h in 0..geometry.ssm_values {
                tape.carried_decay
                    .push([0.875_f32, 0.0, 0.5, 1.0][(tok + h) % 4]);
                tape.carried_beta
                    .push([0.625_f32, 0.25, 0.0, 0.75][(tok + h) % 4]);
            }
        }
        tape.carried_len = kept;
        Ok(tape)
    }

    fn expected_folded_carry_matrix(
        arithmetic: Arithmetic,
        initial_matrix: &[f32],
        tape: &FoldedRecurrentLayerTape,
        geometry: &Geometry,
    ) -> Result<Vec<f32>> {
        let width = geometry.ssm_head;
        let num_keys = geometry.ssm_keys;
        let num_values = geometry.ssm_values;
        let head_state_len = width * width;
        let mut ref_matrix = vec![0.0_f32; initial_matrix.len()];
        let mut ref_head_out = vec![0.0_f32; tape.carried_len * width];
        for head_idx in 0..num_values {
            let key_head = head_idx % num_keys;
            let head_inputs: Vec<ChunkTokenInput<'_>> = (0..tape.carried_len)
                .map(|tok| {
                    let ks = tok * tape.key_width + key_head * width;
                    let vs = tok * tape.value_width + head_idx * width;
                    let k = &tape.carried_keys[ks..ks + width];
                    ChunkTokenInput {
                        query: k,
                        key: k,
                        value: &tape.carried_values[vs..vs + width],
                        decay: tape.carried_decay[tok * num_values + head_idx],
                        beta: tape.carried_beta[tok * num_values + head_idx],
                    }
                })
                .collect();
            let r = head_idx * head_state_len..(head_idx + 1) * head_state_len;
            sequential_head_into(
                arithmetic,
                &initial_matrix[r.clone()],
                &head_inputs,
                &mut ref_matrix[r],
                &mut ref_head_out,
            )?;
        }
        Ok(ref_matrix)
    }

    fn check_folded_carry_flush_case(width: usize, kept: usize) -> Result<()> {
        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1_usize, 4];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1_usize];
        let num_keys = 2;
        let num_values = 4;
        let geometry = Geometry {
            embedding: 16,
            feed_forward: 16,
            heads: 1,
            kv_heads: 1,
            head: 16,
            rope: 4,
            rope_sections: [2, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: width,
            ssm_keys: num_keys,
            ssm_values: num_values,
            convolution: 2,
        };
        let conv_width = geometry.convolution_width();
        for arithmetic in [Arithmetic::PinnedSwift, Arithmetic::Source] {
            let mut initial_conv = vec![0.125_f32; conv_width];
            initial_conv[0] = -0.0;
            let mut initial_matrix = vec![0.0_f32; num_values * width * width];
            for (i, slot) in initial_matrix.iter_mut().enumerate() {
                *slot = (f32::from(i8::try_from(i % 13).unwrap_or(0)) - 6.0) * 0.03125;
            }
            let tape = build_folded_carry_tape(kept, &geometry)?;
            let ref_matrix =
                expected_folded_carry_matrix(arithmetic, &initial_matrix, &tape, &geometry)?;

            for workers in worker_counts {
                let mut test_tape = tape.clone();
                let mut state = LayerState::Recurrent {
                    convolution: initial_conv.clone(),
                    matrix: initial_matrix.clone(),
                };
                let mut delta = LayerDelta::Recurrent {
                    convolution: Vec::new(),
                    matrix: vec![f32::NAN; initial_matrix.len()],
                };
                let row_parallelism = RowParallelism::new(workers)?;
                flush_recurrent_carry_layer(
                    &mut test_tape,
                    &mut state,
                    &mut delta,
                    &geometry,
                    arithmetic,
                    &row_parallelism,
                )?;
                let LayerState::Recurrent { matrix, .. } = state else {
                    return Err(invalid("expected recurrent state"));
                };
                assert_eq!(
                    matrix.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_matrix.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "carry flush mismatch width={width} kept={kept} workers={workers}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn folded_carry_flush_state_only_matches_exact_head_zero_ulp() -> Result<()> {
        for width in [32_usize, 64, 128, 131] {
            for kept in 1..=crate::speculative::MAX_SPECULATIVE_DRAFT_TOKENS {
                check_folded_carry_flush_case(width, kept)?;
            }
        }
        Ok(())
    }

    #[test]
    fn folded_carry_flush_preserves_history_and_matrix_on_failure() -> Result<()> {
        let geometry = Geometry {
            embedding: 16,
            feed_forward: 16,
            heads: 1,
            kv_heads: 1,
            head: 16,
            rope: 4,
            rope_sections: [2, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 17,
            ssm_keys: 2,
            ssm_values: 4,
            convolution: 4,
        };
        let initial_conv =
            vec![0.125_f32; geometry.convolution_width() * (geometry.convolution - 1)];
        let matrix_len = geometry.ssm_values * geometry.ssm_head * geometry.ssm_head;
        let tape = build_folded_carry_tape(2, &geometry)?;
        let assert_rejected =
            |mut tape: FoldedRecurrentLayerTape, matrix_len, arithmetic, diagnostic: &str| {
                let initial_matrix = vec![0.25_f32; matrix_len];
                let mut state = LayerState::Recurrent {
                    convolution: initial_conv.clone(),
                    matrix: initial_matrix.clone(),
                };
                let mut delta = LayerDelta::Recurrent {
                    convolution: Vec::new(),
                    matrix: Vec::new(),
                };
                let Err(err) = flush_recurrent_carry_layer(
                    &mut tape,
                    &mut state,
                    &mut delta,
                    &geometry,
                    arithmetic,
                    &RowParallelism::default(),
                ) else {
                    return Err(invalid("invalid carry flush must fail"));
                };
                assert!(err.to_string().contains(diagnostic), "{err}");
                let LayerState::Recurrent {
                    convolution: after_conv,
                    matrix: after_matrix,
                } = state
                else {
                    return Err(invalid("expected recurrent state"));
                };
                assert_eq!(after_conv, initial_conv);
                assert_eq!(after_matrix, initial_matrix);
                assert_eq!(tape.carried_len, 2);
                Ok(())
            };

        let mut invalid_gate = tape.clone();
        invalid_gate.carried_decay[0] = f32::NAN;
        assert_rejected(invalid_gate, matrix_len, Arithmetic::Source, "gate bounds")?;
        for invalid_len in [matrix_len - 1, matrix_len + 1] {
            assert_rejected(
                tape.clone(),
                invalid_len,
                Arithmetic::Source,
                "matrix geometry",
            )?;
        }
        for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
            for column in [15, 16] {
                // Overflow in the last token and value head, in a full row
                // group. Exercise both a vector lane and the scalar tail.
                let mut overflow = tape.clone();
                let last_head = geometry.ssm_values - 1;
                overflow.carried_beta[last_head] = 0.0;
                overflow.carried_beta[geometry.ssm_values + last_head] = 1.0;
                let key_start = overflow.carried_keys.len() - geometry.ssm_head;
                overflow.carried_keys[key_start..].fill(0.0);
                overflow.carried_keys[key_start + column] = 2.0;
                let value_index = overflow.carried_values.len() - 2;
                overflow.carried_values[value_index] = f32::MAX;
                assert_rejected(overflow, matrix_len, arithmetic, "nonfinite")?;
            }
        }
        Ok(())
    }

    fn check_chunkwise_subchunks_case(count: usize, arithmetic: Arithmetic) -> Result<()> {
        let width = 16_usize;
        let state_len = width * width;
        let is_pinned = matches!(arithmetic, Arithmetic::PinnedSwift);
        let prev: Vec<f32> = (0..state_len)
            .map(|i| (f32::from(i8::try_from(i % 17).unwrap_or(0)) - 8.0) * 0.015_625)
            .collect();
        let make_rows = |a: usize, b: usize, m: usize, bias: f32| -> Vec<Vec<f32>> {
            (0..count)
                .map(|t| {
                    (0..width)
                        .map(|c| {
                            (f32::from(i8::try_from((t * a + c * b) % m).unwrap_or(0)) - bias)
                                * 0.03125
                        })
                        .collect()
                })
                .collect()
        };
        let q = make_rows(5, 3, 15, 0.0);
        let mut k = make_rows(7, 11, 13, 6.0);
        for row in &mut k {
            l2_norm(row, 1e-6);
        }
        let v = make_rows(13, 5, 19, 0.0);
        let inputs: Vec<ChunkTokenInput<'_>> = (0..count)
            .map(|t| ChunkTokenInput {
                query: &q[t],
                key: &k[t],
                value: &v[t],
                decay: [0.9_f32, 0.875, 0.85, 0.825, 0.8][t % 5],
                beta: [0.125_f32, 0.156_25, 0.1875, 0.218_75, 0.25][t % 5],
            })
            .collect();
        let mut dots_all = vec![f32::NAN; key_dot_len(count)];
        let q_flat: Vec<f32> = q.iter().flat_map(|row| row.iter().copied()).collect();
        let k_flat: Vec<f32> = k.iter().flat_map(|row| row.iter().copied()).collect();
        for (tokens, dot_range) in key_dot_chunks(count) {
            fill_key_dots_from_head_major(
                arithmetic,
                &q_flat[tokens.start * width..tokens.end * width],
                &k_flat[tokens.start * width..tokens.end * width],
                tokens.len(),
                width,
                &mut dots_all[dot_range],
            )?;
        }
        assert!(dots_all.iter().all(|dot| dot.is_finite()));
        let (mut ref_a, mut ref_b, mut ref_out) = (
            vec![0.0_f32; state_len],
            vec![0.0_f32; state_len],
            vec![0.0_f32; count * width],
        );
        chunkwise_head_into(
            arithmetic,
            &prev,
            &inputs[..WY_CHUNK_TOKENS],
            None,
            &mut ref_a,
            &mut ref_out[..WY_CHUNK_TOKENS * width],
        )?;
        chunkwise_head_into(
            arithmetic,
            &ref_a,
            &inputs[WY_CHUNK_TOKENS..],
            None,
            &mut ref_b,
            &mut ref_out[WY_CHUNK_TOKENS * width..],
        )?;
        let (mut carry_state, mut actual_state, mut actual_out) = (
            Vec::new(),
            vec![0.0_f32; state_len],
            vec![0.0_f32; count * width],
        );
        chunkwise_head_subchunks_into(
            arithmetic,
            &prev,
            &inputs,
            Some(&dots_all),
            width,
            &mut carry_state,
            &mut actual_state,
            &mut actual_out,
        )?;
        assert_eq!(
            actual_state.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref_b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "state mismatch count={count} pinned={is_pinned}"
        );
        assert_eq!(
            actual_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "output mismatch count={count} pinned={is_pinned}"
        );
        Ok(())
    }

    #[test]
    fn chunkwise_subchunks_64_matches_32_token_chunks_zero_ulp() -> Result<()> {
        for count in [33_usize, 40, 64] {
            for arithmetic in [Arithmetic::Source, Arithmetic::PinnedSwift] {
                check_chunkwise_subchunks_case(count, arithmetic)?;
            }
        }
        Ok(())
    }

    #[test]
    fn folded_tape_validate_and_promote_enforces_carry_and_truncation() -> Result<()> {
        let geometry = Geometry {
            embedding: 16,
            feed_forward: 16,
            heads: 1,
            kv_heads: 1,
            head: 16,
            rope: 4,
            rope_sections: [2, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head: 32,
            ssm_keys: 2,
            ssm_values: 4,
            convolution: 4,
        };
        let fill_pending = |tape: &mut FoldedRecurrentLayerTape, len: usize| {
            tape.pending_len = len;
            tape.pending_raw_conv.resize(len * tape.conv_width, 1.0);
            tape.pending_keys.resize(len * tape.key_width, 2.0);
            tape.pending_values.resize(len * tape.value_width, 3.0);
            tape.pending_decay.resize(len * tape.ssm_values, 4.0);
            tape.pending_beta.resize(len * tape.ssm_values, 5.0);
        };

        let mut tape = FoldedRecurrentLayerTape::new(4, &geometry)?;
        fill_pending(&mut tape, 3);
        tape.carried_len = 1;
        assert!(tape.validate_pending_promotion(1).is_err());
        tape.carried_len = 0;
        assert!(tape.validate_pending_promotion(4).is_err());

        for field in 0..5 {
            let mut bad = FoldedRecurrentLayerTape::new(4, &geometry)?;
            fill_pending(&mut bad, 3);
            match field {
                0 => bad.pending_raw_conv.pop(),
                1 => bad.pending_keys.pop(),
                2 => bad.pending_values.pop(),
                3 => bad.pending_decay.pop(),
                _ => bad.pending_beta.pop(),
            };
            assert!(bad.promote_pending_to_carried(3).is_err());
            assert_eq!(bad.pending_len, 3);
            assert_eq!(bad.carried_len, 0);
        }

        // kept == 0 clears pending without promoting carry.
        tape.promote_pending_to_carried(0)?;
        assert_eq!(tape.pending_len, 0);
        assert_eq!(tape.carried_len, 0);

        // kept == 2 promotes and truncates all 5 carried buffers cleanly.
        fill_pending(&mut tape, 3);
        tape.promote_pending_to_carried(2)?;
        assert_eq!(tape.pending_len, 0);
        assert_eq!(tape.carried_len, 2);
        assert_eq!(tape.carried_raw_conv.len(), 2 * tape.conv_width);
        assert_eq!(tape.carried_keys.len(), 2 * tape.key_width);
        assert_eq!(tape.carried_values.len(), 2 * tape.value_width);
        assert_eq!(tape.carried_decay.len(), 2 * tape.ssm_values);
        assert_eq!(tape.carried_beta.len(), 2 * tape.ssm_values);
        Ok(())
    }

    fn make_pattern_rows(
        count: usize,
        width: usize,
        a: usize,
        b: usize,
        bias: f32,
    ) -> Vec<Vec<f32>> {
        (0..count)
            .map(|t| {
                (0..width)
                    .map(|c| {
                        (f32::from(i8::try_from((t * a + c * b) % 17).unwrap_or(0)) - bias)
                            * 0.03125
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercises positive zero_state_init, -0.0 state/decay, and NaN/negative last_cumulative controls."
    )]
    fn chunkwise_zero_state_init_matches_source_zero_ulp_and_preserves_negative_nan_controls()
    -> Result<()> {
        for width in [8_usize, 12, 16, 20, 32] {
            for count in [2_usize, 8, 32] {
                let q = make_pattern_rows(count, width, 5, 3, 7.0);
                let k = make_pattern_rows(count, width, 7, 11, 6.0);
                let v = make_pattern_rows(count, width, 13, 5, 8.0);
                for decay_mode in [0_u8, 1, 2] {
                    let inputs: Vec<ChunkTokenInput<'_>> = (0..count)
                        .map(|t| ChunkTokenInput {
                            query: &q[t],
                            key: &k[t],
                            value: if decay_mode == 2 { &q[t] } else { &v[t] },
                            decay: match decay_mode {
                                1 if t + 1 == count => 0.0,
                                2 if t + 1 == count => -0.0,
                                _ => [0.875_f32, 0.75, 0.625, 0.5][t % 4],
                            },
                            beta: if decay_mode == 2 {
                                0.0
                            } else {
                                [0.125_f32, 0.25, 0.375, 0.5][t % 4]
                            },
                        })
                        .collect();

                    for use_neg_zero_state in [false, true] {
                        let mut previous = vec![0.0_f32; width * width];
                        if use_neg_zero_state {
                            previous[0] = -0.0;
                        }
                        let mut src_matrix = vec![f32::NAN; width * width];
                        let mut src_out = vec![f32::NAN; count * width];
                        chunkwise_head_into(
                            Arithmetic::Source,
                            &previous,
                            &inputs,
                            None,
                            &mut src_matrix,
                            &mut src_out,
                        )?;

                        let mut pin_matrix = vec![f32::NAN; width * width];
                        let mut pin_out = vec![f32::NAN; count * width];
                        chunkwise_head_into(
                            Arithmetic::PinnedSwift,
                            &previous,
                            &inputs,
                            None,
                            &mut pin_matrix,
                            &mut pin_out,
                        )?;

                        assert_eq!(
                            pin_matrix.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            src_matrix.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "zero_state_init matrix mismatch width={width} count={count} decay_mode={decay_mode} neg0={use_neg_zero_state}"
                        );
                        assert_eq!(
                            pin_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            src_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "zero_state_init output mismatch width={width} count={count} decay_mode={decay_mode} neg0={use_neg_zero_state}"
                        );
                    }
                }
            }
        }

        // Negative control on gdn_wy_update_eight_rows_token_major:
        // NaN or negative last_cumulative must NOT skip state multiplication, while
        // finite sign-positive last_cumulative with None matches Some(zero_states) at 0 ULP.
        for width in [8_usize, 12, 16, 20, 31, 32] {
            let zero_row = vec![0.0_f32; width];
            let zero_states = [zero_row.as_slice(); 8];
            let key_rows = make_pattern_rows(4, width, 3, 7, 5.0);
            let dummy = vec![0.0_f32; width];
            let inputs: Vec<ChunkTokenInput<'_>> = key_rows
                .iter()
                .map(|k| ChunkTokenInput {
                    query: &dummy,
                    key: k,
                    value: &dummy,
                    decay: 0.5,
                    beta: 0.25,
                })
                .collect();
            let mut scaled_deltas = [[0.0_f32; 8]; 32];
            for (t, row) in scaled_deltas[..4].iter_mut().enumerate() {
                for (r, slot) in row.iter_mut().enumerate() {
                    *slot = f32::from(i8::try_from((t * 5 + r * 3) % 9).unwrap_or(0) - 4) * 0.0625;
                }
            }

            for pos_cum in [0.0_f32, 0.75] {
                let mut some_buf = vec![f32::NAN; 8 * width];
                let mut none_buf = vec![f32::NAN; 8 * width];
                let mut some_vec: Vec<&mut [f32]> = some_buf.chunks_exact_mut(width).collect();
                let [s0, s1, s2, s3, s4, s5, s6, s7] = some_vec.as_mut_slice() else {
                    return Err(invalid("bad slice split"));
                };
                let some_fin = crate::kernels::pinned_gdn::gdn_wy_update_eight_rows_token_major(
                    Some(zero_states),
                    pos_cum,
                    &inputs,
                    &scaled_deltas,
                    [s0, s1, s2, s3, s4, s5, s6, s7],
                );
                let mut none_vec: Vec<&mut [f32]> = none_buf.chunks_exact_mut(width).collect();
                let [n0, n1, n2, n3, n4, n5, n6, n7] = none_vec.as_mut_slice() else {
                    return Err(invalid("bad slice split"));
                };
                let none_fin = crate::kernels::pinned_gdn::gdn_wy_update_eight_rows_token_major(
                    None,
                    pos_cum,
                    &inputs,
                    &scaled_deltas,
                    [n0, n1, n2, n3, n4, n5, n6, n7],
                );
                assert_ne!(some_fin, Some(false));
                assert_eq!(some_fin, none_fin);
                assert_eq!(
                    none_buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    some_buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "None vs Some(zero) mismatch width={width} pos_cum={pos_cum}"
                );
            }

            // NaN last_cumulative with zero state + zero deltas must produce NaN (0.0 * NaN = NaN).
            let zero_deltas = [[0.0_f32; 8]; 32];
            let mut nan_buf = vec![0.0_f32; 8 * width];
            let mut nan_vec: Vec<&mut [f32]> = nan_buf.chunks_exact_mut(width).collect();
            let [a0, a1, a2, a3, a4, a5, a6, a7] = nan_vec.as_mut_slice() else {
                return Err(invalid("bad slice split"));
            };
            let nan_fin = crate::kernels::pinned_gdn::gdn_wy_update_eight_rows_token_major(
                Some(zero_states),
                f32::NAN,
                &inputs,
                &zero_deltas,
                [a0, a1, a2, a3, a4, a5, a6, a7],
            );
            assert!(nan_buf.iter().all(|v| v.is_nan()));
            if let Some(finite) = nan_fin {
                assert!(!finite);
            }

            // Negative last_cumulative with zero state + zero updates must preserve -0.0
            // (whereas skipping state reads with None would produce +0.0).
            let mut neg_buf = vec![0.0_f32; 8 * width];
            let mut neg_vec: Vec<&mut [f32]> = neg_buf.chunks_exact_mut(width).collect();
            let [b0, b1, b2, b3, b4, b5, b6, b7] = neg_vec.as_mut_slice() else {
                return Err(invalid("bad slice split"));
            };
            let _ = crate::kernels::pinned_gdn::gdn_wy_update_eight_rows_token_major(
                Some(zero_states),
                -1.0,
                &inputs[..0],
                &zero_deltas,
                [b0, b1, b2, b3, b4, b5, b6, b7],
            );
            assert!(neg_buf.iter().all(|v| v.to_bits() == (-0.0_f32).to_bits()));

            let mut none_neg_buf = vec![f32::NAN; 8 * width];
            let mut none_neg_vec: Vec<&mut [f32]> = none_neg_buf.chunks_exact_mut(width).collect();
            let [c0, c1, c2, c3, c4, c5, c6, c7] = none_neg_vec.as_mut_slice() else {
                return Err(invalid("bad slice split"));
            };
            let _ = crate::kernels::pinned_gdn::gdn_wy_update_eight_rows_token_major(
                None,
                -1.0,
                &inputs[..0],
                &zero_deltas,
                [c0, c1, c2, c3, c4, c5, c6, c7],
            );
            assert!(none_neg_buf.iter().all(|v| v.to_bits() == 0_u32));
        }
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_non_multiple_widths_match_source_zero_ulp() -> Result<()> {
        for width in [11_usize, 12, 19, 20, 24, 25, 28] {
            let mut previous: Vec<f32> = (0..width * width)
                .map(|i| (f32::from(i8::try_from((i * 7) % 19).unwrap_or(0)) - 9.0) * 0.015_625)
                .collect();
            previous[0] = -0.0;
            previous[width * width - 1] = f32::from_bits(1);

            for count in [2_usize, 7, 13, 32] {
                let q = make_pattern_rows(count, width, 5, 9, 6.0);
                let k = make_pattern_rows(count, width, 11, 3, 7.0);
                let v = make_pattern_rows(count, width, 13, 7, 8.0);
                let inputs: Vec<ChunkTokenInput<'_>> = (0..count)
                    .map(|t| ChunkTokenInput {
                        query: &q[t],
                        key: &k[t],
                        value: &v[t],
                        decay: [0.9_f32, 0.8125, 0.75, 0.625][t % 4],
                        beta: [0.125_f32, 0.25, 0.375, 0.5][t % 4],
                    })
                    .collect();
                let mut src_matrix = vec![f32::NAN; width * width];
                let mut src_out = vec![f32::NAN; count * width];
                chunkwise_head_into(
                    Arithmetic::Source,
                    &previous,
                    &inputs,
                    None,
                    &mut src_matrix,
                    &mut src_out,
                )?;
                let mut pin_matrix = vec![f32::NAN; width * width];
                let mut pin_out = vec![f32::NAN; count * width];
                chunkwise_head_into(
                    Arithmetic::PinnedSwift,
                    &previous,
                    &inputs,
                    None,
                    &mut pin_matrix,
                    &mut pin_out,
                )?;
                assert_eq!(
                    pin_matrix.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    src_matrix.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "non-multiple matrix mismatch width={width} count={count}"
                );
                assert_eq!(
                    pin_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    src_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "non-multiple output mismatch width={width} count={count}"
                );
            }
        }
        Ok(())
    }

    fn f32_tensor(name: &str, cols: usize, rows: usize, seed: usize) -> crate::model::Tensor {
        let mut bytes = Vec::with_capacity(cols * rows * 4);
        for i in 0..cols * rows {
            let val = (f32::from(i8::try_from((i * 7 + seed) % 13).unwrap_or(0)) - 6.0) * 0.03125;
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        crate::model::Tensor {
            name: name.to_owned(),
            dimensions: vec![cols, rows],
            kind: 0,
            data: std::sync::Arc::<[u8]>::from(bytes).into(),
        }
    }

    fn build_recurrent_fixture(
        arithmetic: Arithmetic,
        ssm_keys: usize,
        ssm_values: usize,
        ssm_head: usize,
    ) -> (Geometry, RecurrentAttention) {
        let embedding = 32_usize;
        let geometry = Geometry {
            embedding,
            feed_forward: 32,
            heads: 1,
            kv_heads: 1,
            head: 32,
            rope: 4,
            rope_sections: [2, 0, 0, 0],
            rope_base: 10_000.0,
            epsilon: 1e-6,
            ssm_head,
            ssm_keys,
            ssm_values,
            convolution: 4,
        };
        let conv_width = geometry.convolution_width();
        let coeffs: Vec<f32> = (0..conv_width * geometry.convolution)
            .map(|i| (f32::from(i8::try_from(i % 11).unwrap_or(0)) - 5.0) * 0.0625)
            .collect();
        let layer = RecurrentAttention {
            qkv: f32_tensor("qkv", embedding, conv_width, 1),
            gate: f32_tensor("gate", embedding, geometry.value_width(), 2),
            beta: f32_tensor("beta", embedding, ssm_values, 3),
            alpha: f32_tensor("alpha", embedding, ssm_values, 4),
            convolution: crate::kernels::pinned_convolution::Coefficients::new(
                coeffs,
                geometry.convolution,
                matches!(arithmetic, Arithmetic::PinnedSwift),
            ),
            time_bias: (0..ssm_values)
                .map(|i| (f32::from(u8::try_from(i % 5).unwrap_or(0)) - 2.0) * 0.125)
                .collect(),
            decay: (0..ssm_values)
                .map(|i| f32::mul_add(f32::from(u8::try_from(i % 4).unwrap_or(0)), -0.0625, -0.25))
                .collect(),
            norm: vec![1.125; ssm_head],
            output: f32_tensor("output", geometry.value_width(), embedding, 5),
        };
        (geometry, layer)
    }

    #[test]
    fn singleton_state_only_decode_group_matches_defensive_rows_and_retries() -> Result<()> {
        let arithmetic = Arithmetic::PinnedSwift;
        for width in [4, 17, 128] {
            let previous: Vec<_> = (0..width * width)
                .map(|index| {
                    f32::from(u8::try_from(index % 13).unwrap_or(0)).mul_add(0.03125, -0.25)
                })
                .collect();
            let key = &previous[..width];
            let mut value = previous[width..2 * width].to_vec();
            let mut expected = previous.clone();
            let mut actual = vec![f32::NAN; previous.len()];
            let input = StateStepInput {
                key,
                value: &value,
                decay: 0.875,
                beta: 0.625,
            };
            super::super::step_recurrent_state_only_rows_single(
                arithmetic,
                &[input],
                0,
                width,
                &previous,
                &mut expected,
            )?;
            super::super::step_recurrent_state_only_head_pinned(
                arithmetic,
                &[input],
                width,
                &previous,
                &mut actual,
            )?;
            assert!(
                expected
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );

            value[width - 1] = f32::NAN;
            let bad = StateStepInput {
                key,
                value: &value,
                decay: 0.875,
                beta: 0.625,
            };
            assert!(
                super::super::step_recurrent_state_only_head_pinned(
                    arithmetic,
                    &[bad],
                    width,
                    &previous,
                    &mut actual,
                )
                .is_err()
            );
            value[width - 1] = previous[2 * width - 1];
            let input = StateStepInput {
                key,
                value: &value,
                decay: 0.875,
                beta: 0.625,
            };
            super::super::step_recurrent_state_only_head_pinned(
                arithmetic,
                &[input],
                width,
                &previous,
                &mut actual,
            )?;
            assert!(
                expected
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        Ok(())
    }

    #[test]
    fn borrowed_gdn_hadamard_heads_match_gathered_bits_with_token_stride() -> Result<()> {
        let storage: Vec<_> = (0..8)
            .map(|head| {
                let mut tokens = vec![f32::NAN; 256];
                for (index, value) in tokens[128..].iter_mut().enumerate() {
                    *value = f32::from(i16::try_from((head * 128 + index) % 97).unwrap_or(0) - 48)
                        * 0.03125;
                }
                tokens[128] = -0.0;
                tokens
            })
            .collect();
        let heads: [&[f32]; 8] = std::array::from_fn(|head| &storage[7 - head][128..]);
        let gathered: Vec<_> = heads.into_iter().flatten().copied().collect();
        let signs: Vec<_> = (0..1024)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        for signs in [None, Some(signs.as_slice())] {
            let mut expected = vec![0.0; 1024];
            let mut actual = vec![f32::NAN; 1024];
            crate::kernels::hadamard_grouped_strided_block_into(
                &gathered,
                128,
                signs,
                0,
                8,
                1,
                1,
                128,
                &mut expected,
            )?;
            crate::kernels::hadamard_borrowed_gdn_heads_into(heads, signs, &mut actual)?;
            assert!(
                expected
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let mut actual = vec![-5.0; 1024];
        let mut malformed = heads;
        malformed[7] = &heads[7][..127];
        assert!(
            crate::kernels::hadamard_borrowed_gdn_heads_into(malformed, None, &mut actual).is_err()
        );
        assert!(
            actual
                .iter()
                .all(|value| value.to_bits() == (-5.0_f32).to_bits())
        );
        malformed[7] = &storage[7][..128];
        assert!(
            crate::kernels::hadamard_borrowed_gdn_heads_into(malformed, None, &mut actual).is_err()
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Compares 64-task fused Conv1d + key_dots against unfused path across workers and tile sizes."
    )]
    fn fused_conv_and_key_dots_matches_unfused_zero_ulp() -> Result<()> {
        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1_usize, 4];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1_usize];

        for arithmetic in [Arithmetic::PinnedSwift, Arithmetic::Source] {
            let (geometry, layer) = build_recurrent_fixture(arithmetic, 16, 48, 16);
            let conv_hist_len = geometry.convolution_width() * (geometry.convolution - 1);
            let matrix_len = geometry.ssm_values * geometry.ssm_head * geometry.ssm_head;
            let initial_hist: Vec<f32> = (0..conv_hist_len)
                .map(|i| (f32::from(i8::try_from(i % 9).unwrap_or(0)) - 4.0) * 0.0625)
                .collect();
            let initial_matrix: Vec<f32> = (0..matrix_len)
                .map(|i| (f32::from(i8::try_from((i * 3) % 13).unwrap_or(0)) - 6.0) * 0.015_625)
                .collect();

            for count in [16_usize, 35] {
                let mut ref_hist = Vec::new();
                let mut ref_matrix = Vec::new();
                let mut ref_attention = Vec::new();

                for &workers in &worker_counts {
                    for allow_fused in [false, true] {
                        let parallelism = RowParallelism::new(workers)?;
                        let max_w = geometry
                            .embedding
                            .max(geometry.convolution_width())
                            .max(geometry.value_width());
                        let mut tile = TiledPrefill::new(
                            count,
                            max_w,
                            0,
                            crate::kernels::MatvecBackend::Auto,
                            parallelism.clone(),
                        )?;
                        tile.chunkwise_gdn = true;
                        for (t, row) in tile.normalized[..count].iter_mut().enumerate() {
                            row.resize(geometry.embedding, 0.0);
                            for (c, slot) in row.iter_mut().enumerate() {
                                *slot =
                                    (f32::from(i8::try_from((t * 5 + c * 3) % 15).unwrap_or(0))
                                        - 7.0)
                                        * 0.0625;
                            }
                        }
                        let mut state = LayerState::Recurrent {
                            convolution: initial_hist.clone(),
                            matrix: initial_matrix.clone(),
                        };
                        let mut delta = LayerDelta::Recurrent {
                            convolution: Vec::new(),
                            matrix: Vec::new(),
                        };
                        let transforms = Transforms::default();
                        let mut adapter_scratch = AdapterScratch::default();
                        let mut projection_scratch = crate::kernels::MatvecScratch::default();
                        projection_scratch.set_row_parallelism(parallelism);

                        recurrent_tile_with_tape(
                            &layer,
                            &mut state,
                            &mut delta,
                            &geometry,
                            arithmetic,
                            &transforms,
                            ActiveAdapters::default(),
                            &mut adapter_scratch,
                            &mut projection_scratch,
                            TileReuse::default(),
                            count,
                            &|| Ok(()),
                            &mut tile,
                            None,
                            None,
                            allow_fused,
                            true,
                        )?;
                        let expected_dots_per_head = if count == 16 { 256 } else { 1024 + 9 };
                        assert_eq!(
                            tile.gdn_key_dots.len(),
                            geometry.ssm_keys * expected_dots_per_head
                        );

                        let LayerState::Recurrent {
                            convolution: out_hist,
                            matrix: out_matrix,
                        } = state
                        else {
                            return Err(invalid("expected recurrent state"));
                        };
                        if !allow_fused && workers == 1 {
                            ref_hist = out_hist;
                            ref_matrix = out_matrix;
                            ref_attention = tile.attention[..count].to_vec();
                        } else {
                            assert_eq!(
                                out_hist.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                ref_hist.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                "history mismatch workers={workers} fused={allow_fused} count={count}"
                            );
                            assert_eq!(
                                out_matrix.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                ref_matrix.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                "matrix mismatch workers={workers} fused={allow_fused} count={count}"
                            );
                            for (t, (act, exp)) in tile.attention[..count]
                                .iter()
                                .zip(&ref_attention)
                                .enumerate()
                            {
                                assert_eq!(
                                    act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                    exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                    "attention mismatch tok={t} workers={workers} fused={allow_fused} count={count}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies cancellation rollback, non-finite rollback, and subsequent clean recovery."
    )]
    fn fused_conv_and_key_dots_preserves_state_on_cancellation_and_nonfinite_rollback() -> Result<()>
    {
        #[cfg(feature = "parallel-rows")]
        let workers = 4_usize;
        #[cfg(not(feature = "parallel-rows"))]
        let workers = 1_usize;

        let (geometry, layer) = build_recurrent_fixture(Arithmetic::PinnedSwift, 16, 48, 16);
        let count = 8_usize;
        let conv_hist_len = geometry.convolution_width() * (geometry.convolution - 1);
        let matrix_len = geometry.ssm_values * geometry.ssm_head * geometry.ssm_head;
        let initial_hist = vec![0.125_f32; conv_hist_len];
        let initial_matrix = vec![0.0625_f32; matrix_len];
        let init_hist_bits: Vec<u32> = initial_hist.iter().map(|v| v.to_bits()).collect();
        let init_mat_bits: Vec<u32> = initial_matrix.iter().map(|v| v.to_bits()).collect();

        let parallelism = RowParallelism::new(workers)?;
        let max_w = geometry
            .embedding
            .max(geometry.convolution_width())
            .max(geometry.value_width());
        let mut tile = TiledPrefill::new(
            count,
            max_w,
            0,
            crate::kernels::MatvecBackend::Auto,
            parallelism.clone(),
        )?;
        tile.chunkwise_gdn = true;
        let fill_clean = |tile: &mut TiledPrefill| {
            for (t, row) in tile.normalized[..count].iter_mut().enumerate() {
                row.resize(geometry.embedding, 0.0);
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot = (f32::from(i8::try_from((t * 3 + c) % 11).unwrap_or(0)) - 5.0) * 0.0625;
                }
            }
        };
        fill_clean(&mut tile);

        let mut state = LayerState::Recurrent {
            convolution: initial_hist,
            matrix: initial_matrix,
        };
        let mut delta = LayerDelta::Recurrent {
            convolution: Vec::new(),
            matrix: Vec::new(),
        };
        let transforms = Transforms::default();
        let mut adapter_scratch = AdapterScratch::default();
        let mut projection_scratch = crate::kernels::MatvecScratch::default();
        projection_scratch.set_row_parallelism(parallelism);

        // 1. Cancellation during fused dispatch leaves state uncommitted.
        let checks = std::sync::atomic::AtomicUsize::new(0);
        let cancel_err = recurrent_tile(
            &layer,
            &mut state,
            &mut delta,
            &geometry,
            Arithmetic::PinnedSwift,
            &transforms,
            ActiveAdapters::default(),
            &mut adapter_scratch,
            &mut projection_scratch,
            TileReuse::default(),
            count,
            &|| {
                if checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 4 {
                    Err(invalid("cancelled fused gdn"))
                } else {
                    Ok(())
                }
            },
            &mut tile,
            None,
            true,
        );
        assert_eq!(
            cancel_err.map_err(|e| e.to_string()),
            Err("cancelled fused gdn".to_owned())
        );
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &state
        {
            assert_eq!(
                convolution.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                init_hist_bits
            );
            assert_eq!(
                matrix.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                init_mat_bits
            );
        }

        // 2. Non-finite input propagating through fused Conv1d + key_dots leaves state uncommitted.
        tile.normalized[3][0] = f32::NAN;
        let nan_err = recurrent_tile(
            &layer,
            &mut state,
            &mut delta,
            &geometry,
            Arithmetic::PinnedSwift,
            &transforms,
            ActiveAdapters::default(),
            &mut adapter_scratch,
            &mut projection_scratch,
            TileReuse::default(),
            count,
            &|| Ok(()),
            &mut tile,
            None,
            true,
        );
        assert!(nan_err.is_err());
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &state
        {
            assert_eq!(
                convolution.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                init_hist_bits
            );
            assert_eq!(
                matrix.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                init_mat_bits
            );
        }

        // 3. Subsequent clean call succeeds cleanly without residual dirty delta corruption.
        fill_clean(&mut tile);
        recurrent_tile(
            &layer,
            &mut state,
            &mut delta,
            &geometry,
            Arithmetic::PinnedSwift,
            &transforms,
            ActiveAdapters::default(),
            &mut adapter_scratch,
            &mut projection_scratch,
            TileReuse::default(),
            count,
            &|| Ok(()),
            &mut tile,
            None,
            true,
        )?;
        if let LayerState::Recurrent {
            convolution,
            matrix,
        } = &state
        {
            assert!(convolution.iter().all(|v| v.is_finite()));
            assert!(matrix.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Compares fused 48-head post-GDN grouped Hadamard prefill against unfused path across workers, tile counts, and error abort."
    )]
    fn fused_post_gdn_grouped_hadamard_matches_unfused_zero_ulp() -> Result<()> {
        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1_usize, 4];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1_usize];

        let run_case = |arithmetic: Arithmetic, count: usize, workers: usize| -> Result<()> {
            let (geometry, mut layer) = build_recurrent_fixture(arithmetic, 16, 48, 128);
            layer.output.name = "blk.0.ssm_out.weight".to_owned();

            let value_width = geometry.value_width();
            let signs: Vec<f32> = (0..value_width)
                .map(|i| if (i * 7 + 3) % 5 < 2 { -1.0 } else { 1.0 })
                .collect();
            let transforms = Transforms {
                block: 1024,
                weights: std::collections::BTreeSet::from(["blk.0.ssm_out.weight".to_owned()]),
                grouped_values: true,
                signs: std::collections::BTreeMap::from([(value_width, signs)]),
                ..Transforms::default()
            };
            assert!(transforms.can_fuse_gdn_grouped_hadamard_48x8(&layer.output, &geometry));

            let conv_hist_len = geometry.convolution_width() * (geometry.convolution - 1);
            let matrix_len = geometry.ssm_values * geometry.ssm_head * geometry.ssm_head;
            let initial_hist: Vec<f32> = (0..conv_hist_len)
                .map(|i| (f32::from(i8::try_from(i % 9).unwrap_or(0)) - 4.0) * 0.0625)
                .collect();
            let initial_matrix: Vec<f32> = (0..matrix_len)
                .map(|i| (f32::from(i8::try_from((i * 3) % 13).unwrap_or(0)) - 6.0) * 0.015_625)
                .collect();
            let max_w = geometry
                .embedding
                .max(geometry.convolution_width())
                .max(value_width);

            let setup_tile = |workers_count: usize| -> Result<TiledPrefill> {
                let parallelism = RowParallelism::new(workers_count)?;
                let mut tile = TiledPrefill::new(
                    count,
                    max_w,
                    0,
                    crate::kernels::MatvecBackend::Auto,
                    parallelism,
                )?;
                tile.chunkwise_gdn = true;
                for (t, row) in tile.normalized[..count].iter_mut().enumerate() {
                    row.resize(geometry.embedding, 0.0);
                    for (c, slot) in row.iter_mut().enumerate() {
                        *slot = (f32::from(i8::try_from((t * 5 + c * 3) % 15).unwrap_or(0)) - 7.0)
                            * 0.0625;
                    }
                }
                Ok(tile)
            };

            let mut tile_ref = setup_tile(1)?;
            let mut state_ref = LayerState::Recurrent {
                convolution: initial_hist.clone(),
                matrix: initial_matrix.clone(),
            };
            let mut delta_ref = LayerDelta::Recurrent {
                convolution: Vec::new(),
                matrix: Vec::new(),
            };
            let mut adapter_scratch = AdapterScratch::default();
            let mut proj_ref = crate::kernels::MatvecScratch::default();
            recurrent_tile_with_tape(
                &layer,
                &mut state_ref,
                &mut delta_ref,
                &geometry,
                arithmetic,
                &transforms,
                ActiveAdapters::default(),
                &mut adapter_scratch,
                &mut proj_ref,
                TileReuse::default(),
                count,
                &|| Ok(()),
                &mut tile_ref,
                None,
                None,
                false,
                true,
            )?;

            let mut tile_fused = setup_tile(workers)?;
            let mut state_fused = LayerState::Recurrent {
                convolution: initial_hist.clone(),
                matrix: initial_matrix.clone(),
            };
            let mut delta_fused = LayerDelta::Recurrent {
                convolution: Vec::new(),
                matrix: Vec::new(),
            };
            let mut proj_fused = crate::kernels::MatvecScratch::default();
            proj_fused.set_row_parallelism(RowParallelism::new(workers)?);
            recurrent_tile_with_tape(
                &layer,
                &mut state_fused,
                &mut delta_fused,
                &geometry,
                arithmetic,
                &transforms,
                ActiveAdapters::default(),
                &mut adapter_scratch,
                &mut proj_fused,
                TileReuse::default(),
                count,
                &|| Ok(()),
                &mut tile_fused,
                None,
                None,
                true,
                true,
            )?;

            let (
                LayerState::Recurrent {
                    convolution: rc,
                    matrix: rm,
                },
                LayerState::Recurrent {
                    convolution: fc,
                    matrix: fm,
                },
            ) = (&state_ref, &state_fused)
            else {
                return Err(invalid("expected recurrent states"));
            };
            assert_eq!(
                fc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            assert_eq!(
                fm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            for t in 0..count {
                assert_eq!(
                    tile_fused.transformed[t]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    tile_ref.transformed[t]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "fused transformed mismatch tok={t} count={count} workers={workers}"
                );
                assert_eq!(
                    tile_fused.attention[t]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    tile_ref.attention[t]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "fused attention mismatch tok={t} count={count} workers={workers}"
                );
            }

            // Inject NaN into the final token and ensure failure aborts without state mutation.
            tile_fused.normalized[count - 1][0] = f32::NAN;
            let mut state_err = LayerState::Recurrent {
                convolution: initial_hist.clone(),
                matrix: initial_matrix.clone(),
            };
            let err = recurrent_tile_with_tape(
                &layer,
                &mut state_err,
                &mut delta_fused,
                &geometry,
                arithmetic,
                &transforms,
                ActiveAdapters::default(),
                &mut adapter_scratch,
                &mut proj_fused,
                TileReuse::default(),
                count,
                &|| Ok(()),
                &mut tile_fused,
                None,
                None,
                true,
                true,
            );
            assert!(err.is_err());
            if let LayerState::Recurrent {
                convolution,
                matrix,
            } = &state_err
            {
                assert_eq!(
                    convolution.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    initial_hist.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    matrix.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    initial_matrix
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
            Ok(())
        };

        for arithmetic in [Arithmetic::PinnedSwift, Arithmetic::Source] {
            for count in [1_usize, 4] {
                for &workers in &worker_counts {
                    run_case(arithmetic, count, workers)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exhaustive 0-ULP parity test across widths 16..=256 and counts 1..=32 against independent scalar WY reference."
    )]
    fn chunkwise_gdn_fused_single_pass_wy_matches_scalar_zero_ulp() -> Result<()> {
        for width in [16_usize, 32, 64, 128, 256] {
            let mut state_seed = 0x517c_c1b7_u32;
            let mut next_val = || {
                state_seed = state_seed
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                let signed = (state_seed & 1) == 0;
                let mag = f32::from_bits((state_seed & 0x007f_ffff) | 0x3c80_0000);
                if signed { -mag } else { mag }
            };
            let mut previous: Vec<f32> = (0..width * width).map(|_| next_val()).collect();
            previous[0] = -0.0;
            previous[width - 1] = f32::from_bits(1);
            previous[width] = -f32::MIN_POSITIVE;
            let keys_all: Vec<f32> = (0..32 * width).map(|_| next_val()).collect();
            let queries_all: Vec<f32> = (0..32 * width).map(|_| next_val()).collect();
            let values_all: Vec<f32> = (0..32 * width).map(|_| next_val()).collect();
            for count in [1_usize, 2, 3, 4, 7, 8, 15, 16, 31, 32] {
                let inputs: Vec<ChunkTokenInput<'_>> = (0..count)
                    .map(|t| ChunkTokenInput {
                        key: &keys_all[t * width..(t + 1) * width],
                        query: &queries_all[t * width..(t + 1) * width],
                        value: &values_all[t * width..(t + 1) * width],
                        decay: [0.9375, 0.75, 0.5, 0.0, 1.0][t % 5],
                        beta: [0.625, 0.375, 1.0, 0.0, 0.25][t % 5],
                    })
                    .collect();
                let mut products = [0.0_f32; 32];
                let mut cumulative = [0.0_f32; 32];
                let mut cross_key = [[0.0_f32; 32]; 32];
                let mut cross_query = [[0.0_f32; 32]; 32];
                let mut decay = 1.0_f32;
                for token in 0..count {
                    decay *= inputs[token].decay;
                    cumulative[token] = decay;
                    products[token] = 1.0;
                    for prior in (0..token).rev() {
                        products[prior] = products[prior + 1] * inputs[prior + 1].decay;
                    }
                    for prior in 0..=token {
                        let q_dot = Arithmetic::PinnedSwift
                            .gdn_dot(inputs[prior].key, inputs[token].query)?;
                        cross_query[token][prior] = products[prior] * q_dot;
                        if prior < token {
                            let k_dot = Arithmetic::PinnedSwift
                                .gdn_dot(inputs[prior].key, inputs[token].key)?;
                            cross_key[token][prior] = products[prior] * k_dot;
                        }
                    }
                }
                let scale = 1.0 / small_float(width)?.sqrt();
                let last_cumulative = cumulative[count - 1];
                let mut expected_out = vec![f32::NAN; count * width];
                let mut expected_mat = vec![f32::NAN; width * width];
                for block_idx in 0..(width / 8) {
                    let base_row = block_idx * 8;
                    let states: [&[f32]; 8] = std::array::from_fn(|r| {
                        &previous[(base_row + r) * width..(base_row + r + 1) * width]
                    });
                    let mut scaled_deltas = [[0.0_f32; 8]; 32];
                    chunkwise_eight_rows_scalar(
                        Arithmetic::PinnedSwift,
                        Some(&states),
                        &inputs,
                        &cumulative,
                        &cross_key,
                        &cross_query,
                        &products,
                        base_row,
                        width,
                        scale,
                        &mut expected_out,
                        &mut scaled_deltas,
                    )?;
                    let mut row_major_deltas = [[0.0_f32; 32]; 8];
                    for (prior, sd_row) in scaled_deltas[..count].iter().enumerate() {
                        for (row_deltas, &val) in row_major_deltas.iter_mut().zip(sd_row) {
                            row_deltas[prior] = val;
                        }
                    }
                    let slice = &mut expected_mat[base_row * width..(base_row + 8) * width];
                    let (h0, h1) = slice.split_at_mut(4 * width);
                    let (m01, m23) = h0.split_at_mut(2 * width);
                    let (m45, m67) = h1.split_at_mut(2 * width);
                    let (m0, m1) = m01.split_at_mut(width);
                    let (m2, m3) = m23.split_at_mut(width);
                    let (m4, m5) = m45.split_at_mut(width);
                    let (m6, m7) = m67.split_at_mut(width);
                    gdn_wy_update_eight_rows(
                        states,
                        last_cumulative,
                        &inputs,
                        &row_major_deltas,
                        [m0, m1, m2, m3, m4, m5, m6, m7],
                    );
                }

                let mut actual_out = vec![f32::NAN; count * width];
                let mut actual_mat = vec![f32::NAN; width * width];
                chunkwise_head_into(
                    Arithmetic::PinnedSwift,
                    &previous,
                    &inputs,
                    None,
                    &mut actual_mat,
                    &mut actual_out,
                )?;
                assert_eq!(
                    actual_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "fused WY output mismatch width={width} count={count}"
                );
                assert_eq!(
                    actual_mat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_mat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "fused WY matrix mismatch width={width} count={count}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn chunkwise_gdn_fused_single_pass_nonfinite_dot_leaves_matrix_untouched() {
        let width = 128_usize;
        let mut previous = vec![1.0_f32; width * width];
        previous[15 * width + 7] = f32::MAX;
        let key = vec![2.0_f32; width];
        let query = vec![0.5_f32; width];
        let value = vec![0.25_f32; width];
        let inputs = [ChunkTokenInput {
            key: &key,
            query: &query,
            value: &value,
            decay: 0.5,
            beta: 0.5,
        }];
        let mut matrix = vec![-3.0_f32; width * width];
        let mut output = vec![-7.0_f32; width];
        let res = chunkwise_head_into(
            Arithmetic::PinnedSwift,
            &previous,
            &inputs,
            None,
            &mut matrix,
            &mut output,
        );
        assert!(res.is_err());
        assert!(
            matrix[8 * width..16 * width]
                .iter()
                .all(|v| v.to_bits() == (-3.0_f32).to_bits()),
            "failing 8-row block matrix must remain untouched when dot overflows"
        );
    }
}
