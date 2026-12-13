//! Baseline NEON six-head sharing with unchanged native FMA and reduction order.

use fearless_simd::{Neon, f32x4, prelude::*};

use crate::{Result, invalid};

use super::super::padded_dot_steps;

pub(super) fn dot_neon<const HEADS: usize>(
    neon: Neon,
    key: &[u16],
    queries: [&[f32]; HEADS],
) -> Result<[f32; HEADS]> {
    let zero = f32x4::splat(neon, 0.0);
    let mut s0 = [zero; HEADS];
    let mut s1 = [zero; HEADS];
    let mut s2 = [zero; HEADS];
    let mut s3 = [zero; HEADS];
    // Update the low and high eight-element halves sequentially inside each
    // 16-element stride so six heads keep peak live registers <= 27 with zero spills.
    let (chunks, remainder) = key.as_chunks::<16>();
    for (index, chunk) in chunks.iter().enumerate() {
        let base = index * 16;
        let (halves, _) = chunk.as_chunks::<8>();
        let (first, second) = crate::kernels::neon::f16_bits_to_f32_x8(neon, &halves[0]);
        for head in 0..HEADS {
            let query = &queries[head][base..base + 8];
            s0[head] = first.mul_add_precise(f32x4::from_slice(neon, &query[..4]), s0[head]);
            s1[head] = second.mul_add_precise(f32x4::from_slice(neon, &query[4..]), s1[head]);
        }
        let (third, fourth) = crate::kernels::neon::f16_bits_to_f32_x8(neon, &halves[1]);
        for head in 0..HEADS {
            let query = &queries[head][base + 8..base + 16];
            s2[head] = third.mul_add_precise(f32x4::from_slice(neon, &query[..4]), s2[head]);
            s3[head] = fourth.mul_add_precise(f32x4::from_slice(neon, &query[4..]), s3[head]);
        }
    }
    let vector_steps = chunks.len() * 16;
    let (tail_chunks, _) = remainder.as_chunks::<8>();
    if let Some(chunk) = tail_chunks.first() {
        let (first, second) = crate::kernels::neon::f16_bits_to_f32_x8(neon, chunk);
        for head in 0..HEADS {
            let query = &queries[head][vector_steps..vector_steps + 8];
            s0[head] = first.mul_add_precise(f32x4::from_slice(neon, &query[..4]), s0[head]);
            s1[head] = second.mul_add_precise(f32x4::from_slice(neon, &query[4..]), s1[head]);
        }
    }
    let vector_steps = vector_steps + tail_chunks.len() * 8;
    finish_dot_registers(neon, key, queries, s0, s1, s2, s3, vector_steps)
}

/// Computes two-token × six-head attention scores across one cached F16 key in two
/// half-stride passes (`[0..8]` then `[8..16]`) to hold <= 28 live NEON registers
/// without spills while preserving the 4-accumulator reduction tree bit-for-bit.
pub(super) fn dot_pair_six_neon(
    neon: Neon,
    key: &[u16],
    queries: [[&[f32]; 6]; 2],
) -> Result<[[f32; 6]; 2]> {
    let [first, second] = queries;
    let flat_queries: [&[f32]; 12] = std::array::from_fn(|head| {
        if head < 6 {
            first[head]
        } else {
            second[head - 6]
        }
    });
    let (chunks8, _) = key.as_chunks::<8>();
    let (s0, s1) = dot_single_key_pass(neon, chunks8, 0, flat_queries);
    let (s2, s3) = dot_single_key_pass(neon, chunks8, 1, flat_queries);
    let values = finish_dot_registers(neon, key, flat_queries, s0, s1, s2, s3, chunks8.len() * 8)?;
    Ok(std::array::from_fn(|token| {
        std::array::from_fn(|head| values[token * 6 + head])
    }))
}

#[inline]
fn dot_single_key_pass<const HEADS: usize>(
    neon: Neon,
    chunks8: &[[u16; 8]],
    start_chunk: usize,
    queries: [&[f32]; HEADS],
) -> ([f32x4<Neon>; HEADS], [f32x4<Neon>; HEADS]) {
    let zero = f32x4::splat(neon, 0.0);
    let mut s_even = [zero; HEADS];
    let mut s_odd = [zero; HEADS];
    for pair_idx in (start_chunk..chunks8.len()).step_by(2) {
        let base = pair_idx * 8;
        let (v0, v1) = crate::kernels::neon::f16_bits_to_f32_x8(neon, &chunks8[pair_idx]);
        for head in 0..HEADS {
            let query = &queries[head][base..base + 8];
            s_even[head] = v0.mul_add_precise(f32x4::from_slice(neon, &query[..4]), s_even[head]);
            s_odd[head] = v1.mul_add_precise(f32x4::from_slice(neon, &query[4..]), s_odd[head]);
        }
    }
    (s_even, s_odd)
}

/// Computes two cached F16 keys × `HEADS` query-head dot products in two half-stride
/// passes (`[0..8]` then `[8..16]`), loading each query vector once across both keys
/// while holding <= 29 NEON registers and preserving 0-ULP parity.
pub(super) fn dot_two_keys_six_neon<const HEADS: usize>(
    neon: Neon,
    keys: [&[u16]; 2],
    queries: [&[f32]; HEADS],
) -> Result<[[f32; HEADS]; 2]> {
    let (k0_chunks8, _) = keys[0].as_chunks::<8>();
    let (k1_chunks8, _) = keys[1].as_chunks::<8>();
    let (s0, s1) = dot_two_keys_pass(neon, k0_chunks8, k1_chunks8, 0, queries);
    let (s2, s3) = dot_two_keys_pass(neon, k0_chunks8, k1_chunks8, 1, queries);
    let [s0_0, s0_1] = s0;
    let [s1_0, s1_1] = s1;
    let [s2_0, s2_1] = s2;
    let [s3_0, s3_1] = s3;
    let vector_steps = k0_chunks8.len() * 8;
    Ok([
        finish_dot_registers(neon, keys[0], queries, s0_0, s1_0, s2_0, s3_0, vector_steps)?,
        finish_dot_registers(neon, keys[1], queries, s0_1, s1_1, s2_1, s3_1, vector_steps)?,
    ])
}

type TwoKeysPassAccumulators<const HEADS: usize> =
    ([[f32x4<Neon>; HEADS]; 2], [[f32x4<Neon>; HEADS]; 2]);

#[inline]
fn dot_two_keys_pass<const HEADS: usize>(
    neon: Neon,
    k0_chunks8: &[[u16; 8]],
    k1_chunks8: &[[u16; 8]],
    start_chunk: usize,
    queries: [&[f32]; HEADS],
) -> TwoKeysPassAccumulators<HEADS> {
    let zero = f32x4::splat(neon, 0.0);
    let mut s_even = [[zero; HEADS]; 2];
    let mut s_odd = [[zero; HEADS]; 2];
    for pair_idx in (start_chunk..k0_chunks8.len()).step_by(2) {
        let base = pair_idx * 8;
        let (k0_v0, k0_v1) = crate::kernels::neon::f16_bits_to_f32_x8(neon, &k0_chunks8[pair_idx]);
        let (k1_v0, k1_v1) = crate::kernels::neon::f16_bits_to_f32_x8(neon, &k1_chunks8[pair_idx]);
        for head in 0..HEADS {
            let query = &queries[head][base..base + 8];
            let qv0 = f32x4::from_slice(neon, &query[..4]);
            s_even[0][head] = k0_v0.mul_add_precise(qv0, s_even[0][head]);
            s_even[1][head] = k1_v0.mul_add_precise(qv0, s_even[1][head]);
            let qv1 = f32x4::from_slice(neon, &query[4..]);
            s_odd[0][head] = k0_v1.mul_add_precise(qv1, s_odd[0][head]);
            s_odd[1][head] = k1_v1.mul_add_precise(qv1, s_odd[1][head]);
        }
    }
    (s_even, s_odd)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Combines the 4 half-stride accumulator arrays and exact tail/padding rules without duplication."
)]
#[inline]
fn finish_dot_registers<const HEADS: usize>(
    neon: Neon,
    key: &[u16],
    queries: [&[f32]; HEADS],
    mut s0: [f32x4<Neon>; HEADS],
    mut s1: [f32x4<Neon>; HEADS],
    mut s2: [f32x4<Neon>; HEADS],
    mut s3: [f32x4<Neon>; HEADS],
    vector_steps: usize,
) -> Result<[f32; HEADS]> {
    let zero = f32x4::splat(neon, 0.0);
    let mut output = [0.0; HEADS];
    // Swift's complete 16-element key blocks need no scalar tail. Keep the
    // four native registers through padding and the original reduction tree,
    // rather than extracting sixteen lanes per head before adding them.
    if key.len().is_multiple_of(16) {
        let padded = padded_dot_steps(key.len()) != key.len();
        for head in 0..HEADS {
            if padded {
                // An aligned row's retained masked cycle visits every lane
                // once. Preserve the +0 FMA that normalizes a possible -0.
                s0[head] = zero.mul_add_precise(zero, s0[head]);
                s1[head] = zero.mul_add_precise(zero, s1[head]);
                s2[head] = zero.mul_add_precise(zero, s2[head]);
                s3[head] = zero.mul_add_precise(zero, s3[head]);
            }
            let lanes = ((s0[head] + s2[head]) + (s1[head] + s3[head])).to_array();
            output[head] = crate::kernels::finite((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))?;
        }
        return Ok(output);
    }
    for head in 0..HEADS {
        let mut scalar = [
            s0[head].to_array(),
            s1[head].to_array(),
            s2[head].to_array(),
            s3[head].to_array(),
        ];
        for index in vector_steps..padded_dot_steps(key.len()) {
            let (value, weight) = if index < key.len() {
                (
                    bonsai_ternary::half_to_float(key[index]),
                    queries[head][index],
                )
            } else {
                (0.0, 0.0)
            };
            let lane = &mut scalar[index % 16 / 4][index % 4];
            *lane = value.mul_add(weight, *lane);
        }
        let lanes: [f32; 4] = std::array::from_fn(|lane| {
            (scalar[0][lane] + scalar[2][lane]) + (scalar[1][lane] + scalar[3][lane])
        });
        output[head] = crate::kernels::finite((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))?;
    }
    Ok(output)
}

fn gate_and_store<const HEADS: usize>(
    neon: Neon,
    staged: &[[f32x4<Neon>; super::VALUE_TILE / 4]; HEADS],
    finite: fearless_simd::mask32x4<Neon>,
    outputs: [&mut [f32]; HEADS],
    gates: [&[f32]; HEADS],
) -> Result<()> {
    if !finite.all_true() {
        return Err(invalid("nonfinite pinned attention value reduction"));
    }
    let one = f32x4::splat(neon, 1.0);
    for (head, output) in outputs.into_iter().enumerate() {
        for (group, output) in output.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let exponentials = f32x4::load_array(
                neon,
                std::array::from_fn(|lane| (-gates[head][group * 4 + lane]).exp()),
            );
            (staged[head][group] * (one / (one + exponentials))).store_slice(output);
        }
    }
    Ok(())
}

#[inline]
fn decode_single_group_weights<const HEADS: usize>(neon: Neon, w: [u16; HEADS]) -> [f32; HEADS] {
    if HEADS <= 4 {
        let mut bits = [0_u16; 4];
        bits[..HEADS].copy_from_slice(&w);
        let decoded = crate::kernels::neon::f16_bits_to_f32_x4(neon, bits).to_array();
        return std::array::from_fn(|head| decoded[head]);
    }
    let mut bits = [0_u16; 8];
    bits[..HEADS].copy_from_slice(&w);
    let (low, high) = crate::kernels::neon::f16_bits_to_f32_x8(neon, &bits);
    let low_arr = low.to_array();
    let high_arr = high.to_array();
    std::array::from_fn(|head| {
        if head < 4 {
            low_arr[head]
        } else {
            high_arr[head - 4]
        }
    })
}

#[inline]
fn decode_pair_group_weights<const HEADS: usize>(
    neon: Neon,
    w0: [u16; HEADS],
    w1: [u16; HEADS],
) -> ([f32; HEADS], [f32; HEADS]) {
    if HEADS <= 4 {
        let mut bits = [0_u16; 8];
        bits[..HEADS].copy_from_slice(&w0);
        bits[4..4 + HEADS].copy_from_slice(&w1);
        let (first, second) = crate::kernels::neon::f16_bits_to_f32_x8(neon, &bits);
        let first_arr = first.to_array();
        let second_arr = second.to_array();
        return (
            std::array::from_fn(|head| first_arr[head]),
            std::array::from_fn(|head| second_arr[head]),
        );
    }
    // The remaining admitted shape is six heads. Two rows occupy exactly
    // twelve halves. Widen eight plus four without padding either row.
    let (a, b) = super::decode_six_pair_neon(
        neon,
        std::array::from_fn(|i| w0[i]),
        std::array::from_fn(|i| w1[i]),
    );
    (std::array::from_fn(|i| a[i]), std::array::from_fn(|i| b[i]))
}

type ChannelSums<const HEADS: usize> = [[f32x4<Neon>; HEADS]; super::VALUE_TILE / 4];

#[inline]
fn accumulate_channels<const HEADS: usize>(
    sums: &mut [f32x4<Neon>; HEADS],
    value: f32x4<Neon>,
    weights: &[f32x4<Neon>; HEADS],
) {
    for (sum, &weight) in sums.iter_mut().zip(weights) {
        *sum = value.mul_add_precise(weight, *sum);
    }
}

#[inline]
fn accumulate_cached_channels<const HEADS: usize>(
    neon: Neon,
    row: &[u16],
    weights: [f32; HEADS],
    sums: &mut ChannelSums<HEADS>,
) {
    let weights = weights.map(|weight| f32x4::splat(neon, weight));
    let (pairs, tail) = row.as_chunks::<8>();
    for (pair, channels) in pairs.iter().zip(sums.as_chunks_mut::<2>().0) {
        let (first, second) = crate::kernels::neon::f16_bits_to_f32_x8(neon, pair);
        accumulate_channels(&mut channels[0], first, &weights);
        accumulate_channels(&mut channels[1], second, &weights);
    }
    if let [last] = tail.as_chunks::<4>().0 {
        let value = crate::kernels::neon::f16_bits_to_f32_x4(neon, *last);
        accumulate_channels(&mut sums[pairs.len() * 2], value, &weights);
    }
}

#[expect(
    clippy::large_stack_arrays,
    reason = "The fixed six-head temporal accumulator is bounded to 24 KiB."
)]
pub(super) fn value_tile_neon<'a>(
    neon: Neon,
    mut past: impl Iterator<Item = &'a [u16]>,
    current: &[f32],
    weights: [&[f32]; 6],
    range: &std::ops::Range<usize>,
    outputs: [&mut [f32]; 6],
    gates: [&[f32]; 6],
) -> Result<()> {
    let zero = f32x4::splat(neon, 0.0);
    let mut sums: [ChannelSums<6>; 16] = [[[zero; 6]; super::VALUE_TILE / 4]; 16];
    let past_len = weights[0].len() - 1;
    for token in 0..past_len {
        let row = past
            .next()
            .and_then(|row| row.get(range.clone()))
            .ok_or_else(|| invalid("pinned attention value row is short"))?;
        accumulate_cached_channels(neon, row, weights.map(|w| w[token]), &mut sums[token % 16]);
    }
    if past.next().is_some() {
        return Err(invalid("pinned attention value row is long"));
    }
    finish_channels(
        neon,
        &mut sums,
        current,
        weights.map(|w| w[past_len]),
        past_len,
        outputs,
        gates,
    )
}

// Stream the entire tile in token order. Even a six-head group fits the
// existing 24 KiB temporal budget. Each row and probability is read once
// regardless of context length, with no directory of borrowed rows.
pub(super) fn value_tile_group_packed_neon<'a, const HEADS: usize>(
    neon: Neon,
    mut past: impl Iterator<Item = &'a [u16]>,
    current: &[f32],
    weights: &[[u16; HEADS]],
    range: &std::ops::Range<usize>,
    outputs: [&mut [f32]; HEADS],
    gates: [&[f32]; HEADS],
) -> Result<()> {
    let zero = f32x4::splat(neon, 0.0);
    let mut sums: [ChannelSums<HEADS>; 16] = [[[zero; HEADS]; super::VALUE_TILE / 4]; 16];
    let past_len = weights.len() - 1;
    let past_weights = &weights[..past_len];
    let mut next_row = || {
        past.next()
            .and_then(|row| row.get(range.clone()))
            .ok_or_else(|| invalid("pinned attention value row is short"))
    };
    let (pairs, tail) = past_weights.as_chunks::<2>();
    for (pair, &[w0, w1]) in pairs.iter().enumerate() {
        let (w0, w1) = decode_pair_group_weights(neon, w0, w1);
        let lane = (pair * 2) % 16;
        accumulate_cached_channels(neon, next_row()?, w0, &mut sums[lane]);
        accumulate_cached_channels(neon, next_row()?, w1, &mut sums[lane + 1]);
    }
    if let Some(&bits) = tail.first() {
        let weights = decode_single_group_weights(neon, bits);
        accumulate_cached_channels(neon, next_row()?, weights, &mut sums[(past_len - 1) % 16]);
    }
    if past.next().is_some() {
        return Err(invalid("pinned attention value row is long"));
    }

    let last = decode_single_group_weights(neon, weights[past_len]);
    finish_channels(neon, &mut sums, current, last, past_len, outputs, gates)
}

fn finish_channels<const HEADS: usize>(
    neon: Neon,
    sums: &mut [ChannelSums<HEADS>; 16],
    current: &[f32],
    last: [f32; HEADS],
    past_len: usize,
    outputs: [&mut [f32]; HEADS],
    gates: [&[f32]; HEADS],
) -> Result<()> {
    let zero = f32x4::splat(neon, 0.0);
    let current_weights = last.map(|value| f32x4::splat(neon, value));
    let (current, _) = current.as_chunks::<4>();
    for (chunk, channels) in current.iter().zip(&mut sums[past_len % 16]) {
        accumulate_channels(channels, f32x4::load_array(neon, *chunk), &current_weights);
    }
    for token in past_len + 1..padded_dot_steps(past_len + 1) {
        for channels in &mut sums[token % 16][..current.len()] {
            accumulate_channels(channels, zero, &[zero; HEADS]);
        }
    }

    let mut staged = [[zero; super::VALUE_TILE / 4]; HEADS];
    let mut finite = zero.is_finite();
    for (head, output) in staged.iter_mut().enumerate() {
        for (channel, result) in output[..current.len()].iter_mut().enumerate() {
            let lanes: [f32x4<Neon>; 4] = std::array::from_fn(|lane| {
                (sums[lane][channel][head] + sums[8 + lane][channel][head])
                    + (sums[4 + lane][channel][head] + sums[12 + lane][channel][head])
            });
            *result = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            finite &= result.is_finite();
        }
    }
    gate_and_store(neon, &staged, finite, outputs, gates)
}
