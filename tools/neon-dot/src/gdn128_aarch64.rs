//! Two-row recurrent decode for the 128-column Bonsai state.

use core::arch::aarch64::{
    float32x2_t, float32x4_t, vabsq_f32, vandq_u32, vcltq_f32, vcombine_f32, vdup_n_f32,
    vdupq_lane_f32, vdupq_n_f32, vfmaq_f32, vget_low_f32, vminvq_u32, vmul_n_f32, vmulq_n_f32,
    vsub_f32,
};

use super::{gdn_reduce_row_pair, load_f32x2_dup_neon, load_f32x4_neon, store_f32x4_neon};

type Block = [float32x4_t; 4];
type RowPair = [Block; 2];

#[inline]
#[target_feature(enable = "neon")]
fn decayed_block(source: &[f32; 16], decay: f32) -> Block {
    let (lanes, _) = source.as_chunks::<4>();
    std::array::from_fn(|lane| vmulq_n_f32(load_f32x4_neon(&lanes[lane]), decay))
}

#[inline]
#[target_feature(enable = "neon")]
fn accumulate_key(sums: &mut RowPair, decayed: RowPair, key: &[f32; 16]) {
    for (lane, key) in key.as_chunks::<4>().0.iter().enumerate() {
        let key = load_f32x4_neon(key);
        for row in 0..2 {
            sums[row][lane] = vfmaq_f32(sums[row][lane], decayed[row][lane], key);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn update_block(
    sums: &mut RowPair,
    mut decayed: RowPair,
    key: &[f32; 16],
    query: &[f32; 16],
    scales: [float32x4_t; 2],
    target: [&mut [f32; 16]; 2],
) {
    for (lane, (key, query)) in key
        .as_chunks::<4>()
        .0
        .iter()
        .zip(query.as_chunks::<4>().0)
        .enumerate()
    {
        let key = load_f32x4_neon(key);
        let query = load_f32x4_neon(query);
        for row in 0..2 {
            let state = vfmaq_f32(decayed[row][lane], key, scales[row]);
            decayed[row][lane] = state;
            sums[row][lane] = vfmaq_f32(sums[row][lane], state, query);
        }
    }
    for ([a, b, c, d], dest) in decayed.into_iter().zip(target) {
        // SAFETY: The exclusive block contains exactly 64 writable bytes.
        // Match the existing wide-row kernel's non-temporal state stores.
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                "stnp {c:q}, {d:q}, [{dst}, #32]",
                dst = in(reg) dest.as_mut_ptr(),
                a = in(vreg) a, b = in(vreg) b, c = in(vreg) c, d = in(vreg) d,
                options(nostack, preserves_flags),
            );
        }
    }
}

/// Keeps the first 32 decayed cells of each row across the key reduction.
/// The key and query vectors remain shared by both rows, and both reductions
/// visit each 16-cell block in the original order. Only disposable head
/// state may use this path, since its caller checks the completed query dots.
#[inline]
#[target_feature(enable = "neon")]
fn step_pair(
    previous: [&[f32; 128]; 2],
    target: [&mut [f32; 128]; 2],
    key: &[f32; 128],
    query: &[f32; 128],
    decay: f32,
    values: [f32; 2],
    beta: f32,
) -> float32x2_t {
    let [p0, p1] = previous.map(|row| row.as_chunks::<16>().0);
    let [s0, s1] = target.map(|row| row.as_chunks_mut::<16>().0);
    let keys = key.as_chunks::<16>().0;
    let queries = query.as_chunks::<16>().0;
    let zero = [[vdupq_n_f32(0.0); 4]; 2];
    let mut sums = zero;
    let mut block = |index: usize| {
        let pair = [
            decayed_block(&p0[index], decay),
            decayed_block(&p1[index], decay),
        ];
        accumulate_key(&mut sums, pair, &keys[index]);
        pair
    };
    let retained = [block(0), block(1)];
    for index in 2..8 {
        block(index);
    }
    let dots = gdn_reduce_row_pair(sums[0], sums[1]);
    let values = vget_low_f32(load_f32x2_dup_neon(&values));
    let scales = vmul_n_f32(vsub_f32(values, dots), beta);
    let scales = [vdupq_lane_f32::<0>(scales), vdupq_lane_f32::<1>(scales)];

    let mut sums = zero;
    for (index, pair) in retained.into_iter().enumerate() {
        update_block(
            &mut sums,
            pair,
            &keys[index],
            &queries[index],
            scales,
            [&mut s0[index], &mut s1[index]],
        );
    }
    for index in 2..8 {
        let pair = [
            decayed_block(&p0[index], decay),
            decayed_block(&p1[index], decay),
        ];
        update_block(
            &mut sums,
            pair,
            &keys[index],
            &queries[index],
            scales,
            [&mut s0[index], &mut s1[index]],
        );
    }
    gdn_reduce_row_pair(sums[0], sums[1])
}

/// Only unpublished rows enter this helper. Keep all four result pairs
/// packed through the one finite check at the eight-row publication boundary.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn step_group(
    previous: &[[f32; 128]; 8],
    states: &mut [[f32; 128]; 8],
    key: &[f32; 128],
    query: &[f32; 128],
    decay: f32,
    values: [f32; 8],
    beta: f32,
) -> Option<[f32; 8]> {
    let mut pairs = [vdup_n_f32(0.0); 4];
    for ((([p0, p1], [s0, s1]), value), output) in previous
        .as_chunks::<2>()
        .0
        .iter()
        .zip(states.as_chunks_mut::<2>().0)
        .zip(values.as_chunks::<2>().0)
        .zip(&mut pairs)
    {
        *output = step_pair([p0, p1], [s0, s1], key, query, decay, *value, beta);
    }

    let low = vcombine_f32(pairs[0], pairs[1]);
    let high = vcombine_f32(pairs[2], pairs[3]);
    let limit = vdupq_n_f32(f32::INFINITY);
    let finite = vandq_u32(
        vcltq_f32(vabsq_f32(low), limit),
        vcltq_f32(vabsq_f32(high), limit),
    );
    if vminvq_u32(finite) == 0 {
        return None;
    }
    let mut outputs = [0.0; 8];
    let halves = outputs.as_chunks_mut::<4>().0;
    store_f32x4_neon(low, &mut halves[0]);
    store_f32x4_neon(high, &mut halves[1]);
    Some(outputs)
}
