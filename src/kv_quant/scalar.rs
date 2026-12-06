//! Canonical scalar arithmetic and byte packing, independent of native helpers.

use super::{HEAD_DIM, finite_values};
use crate::{Result, invalid};

pub(super) const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut word = *state;
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The wire format explicitly rounds finite binary64 arithmetic to binary32, rejecting overflow."
)]
pub(super) fn checked_f32(value: f64) -> Result<f32> {
    let rounded = value as f32;
    if !rounded.is_finite() {
        return Err(invalid("KV codec binary32 arithmetic overflow"));
    }
    Ok(rounded)
}

pub(super) fn hadamard(row: &mut [f32; HEAD_DIM]) -> Result<()> {
    let mut next = *row;
    let mut half = 1;
    while half < HEAD_DIM {
        for block in next.chunks_exact_mut(half * 2) {
            let (left, right) = block.split_at_mut(half);
            for (left, right) in left.iter_mut().zip(right) {
                let first = *left;
                let second = *right;
                *left = first + second;
                *right = first - second;
            }
        }
        half *= 2;
    }
    for value in &mut next {
        *value *= 1.0 / 16.0;
    }
    finite_values(&next)?;
    *row = next;
    Ok(())
}

pub(super) fn nearest(value: f32, centroids: &[f32; 16], levels: u8) -> u8 {
    let mut code = 0_u8;
    let mut distance = (value - centroids[0]).abs();
    for candidate in 1..levels {
        let candidate_distance = (value - centroids[usize::from(candidate)]).abs();
        if candidate_distance < distance {
            code = candidate;
            distance = candidate_distance;
        }
    }
    code
}

/// The codec's active centroids are strictly increasing. Bracket the nearest
/// pair without calculating every distance, retaining the original rounded
/// absolute-distance comparison and first-code tie rule.
#[expect(
    clippy::float_cmp,
    reason = "Exact rounded-distance equality identifies the codec's first-code tie plateau."
)]
pub(super) fn nearest_ordered(value: f32, centroids: &[f32; 16], levels: u8) -> u8 {
    let mut low = 0;
    let mut high = levels;
    while low < high {
        let middle = u8::midpoint(low, high);
        if centroids[usize::from(middle)] < value {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    let upper = low;
    let mut code = upper.saturating_sub(1);
    let mut distance = (value - centroids[usize::from(code)]).abs();
    if upper < levels {
        let upper_distance = (value - centroids[usize::from(upper)]).abs();
        if upper_distance < distance {
            code = upper;
            distance = upper_distance;
        }
    }
    // Large coordinates can round several distinct distances to the same
    // binary32 value. The adjacent mathematical neighbor is then insufficient:
    // recover the earliest code in that rounded minimum-distance plateau.
    if code > 0 && (value - centroids[usize::from(code - 1)]).abs() == distance {
        low = 0;
        high = code;
        while low < high {
            let middle = u8::midpoint(low, high);
            if (value - centroids[usize::from(middle)]).abs() > distance {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        code = low;
    }
    code
}

pub(super) fn write_code(bytes: &mut [u8], bits: u8, index: usize, code: u8) {
    let offset = index * usize::from(bits);
    let byte = offset / 8;
    let shift = offset % 8;
    bytes[byte] |= code << shift;
    if shift + usize::from(bits) > 8 {
        bytes[byte + 1] |= code >> (8 - shift);
    }
}

pub(super) fn read_code(bytes: &[u8], bits: u8, index: usize) -> usize {
    let offset = index * usize::from(bits);
    let byte = offset / 8;
    let shift = offset % 8;
    let mut code = bytes[byte] >> shift;
    if shift + usize::from(bits) > 8 {
        code |= bytes[byte + 1] << (8 - shift);
    }
    usize::from(code & ((1_u8 << bits) - 1))
}

#[expect(
    clippy::suboptimal_flops,
    reason = "The canonical scalar/native contract requires separate binary64 products and additions with a fixed four-lane reduction."
)]
pub(super) fn dot(
    codes: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    query: &[f32; HEAD_DIM],
) -> Result<f32> {
    let mut lanes = [0.0_f64; 4];
    for (index, &query) in query.iter().enumerate() {
        let centroid = centroids[read_code(codes, bits, index)];
        lanes[index % 4] += f64::from(query) * f64::from(centroid);
    }
    checked_f32(((lanes[0] + lanes[1]) + lanes[2]) + lanes[3])
}

/// Decode each centroid once for a prepared group (or causal pair). Keep the
/// four ordered binary64 lanes independent for every query, just as `dot`.
pub(super) fn dot_groups<const G: usize, const T: usize>(
    codes: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    queries: [[&[f32; HEAD_DIM]; G]; T],
) -> Result<[[f32; G]; T]> {
    dot_groups_then(codes, bits, centroids, queries, Ok)
}

// Finish each group before checking the next group's rounded dots. Strided
// pair scoring historically checks the scale of group zero before even
// testing group one's raw dots. Sharing the decode must preserve that order.
#[expect(
    clippy::suboptimal_flops,
    reason = "Use the scalar reference's separate binary64 products and additions and fixed reduction order."
)]
pub(super) fn dot_groups_then<const G: usize, const T: usize>(
    codes: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    queries: [[&[f32; HEAD_DIM]; G]; T],
    finish_group: impl Fn([f32; G]) -> Result<[f32; G]>,
) -> Result<[[f32; G]; T]> {
    let mut lanes = [[[0.0_f64; 4]; G]; T];
    for index in 0..HEAD_DIM {
        let centroid = f64::from(centroids[read_code(codes, bits, index)]);
        for (query_group, group_lanes) in queries.iter().zip(&mut lanes) {
            for (query, query_lanes) in query_group.iter().zip(group_lanes) {
                query_lanes[index % 4] += f64::from(query[index]) * centroid;
            }
        }
    }
    let mut out = [[0.0; G]; T];
    for (group_out, group_lanes) in out.iter_mut().zip(lanes) {
        for (dst, [a, b, c, d]) in group_out.iter_mut().zip(group_lanes) {
            *dst = checked_f32(((a + b) + c) + d)?;
        }
        *group_out = finish_group(*group_out)?;
    }
    Ok(out)
}

pub(super) fn accumulate(
    codes: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scale: f32,
    out: &mut [f32; HEAD_DIM],
) -> Result<()> {
    let mut next = *out;
    accumulate_in_place(codes, bits, centroids, scale, &mut next)?;
    *out = next;
    Ok(())
}

/// Only scan-owned provisional sums use the nontransactional inner update.
pub(super) fn accumulate_in_place(
    codes: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scale: f32,
    out: &mut [f32; HEAD_DIM],
) -> Result<()> {
    let mut finite = true;
    for (index, value) in out.iter_mut().enumerate() {
        let increment = scale * centroids[read_code(codes, bits, index)];
        *value += increment;
        finite &= value.is_finite();
    }
    if !finite {
        return Err(invalid("KV codec row must contain only finite values"));
    }
    Ok(())
}
