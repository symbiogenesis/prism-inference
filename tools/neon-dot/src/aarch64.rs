#![expect(
    clippy::redundant_pub_crate,
    reason = "Explicit parent-only visibility keeps the ARM64 intrinsics inside the audited module boundary."
)]

use core::arch::aarch64::{
    int8x16_t, int32x4_t, uint8x8_t, uint8x16_t, vaddq_s32, vaddvq_s32, vandq_u8, vcgeq_u8,
    vcltq_u8, vcombine_s8, vcombine_s32, vcombine_u8, vdotq_s32, vdupq_n_s32, vdupq_n_u8,
    vget_high_s8, vget_high_s32, vget_low_s8, vget_low_s32, vld1_u8, vld1q_s8, vld1q_s32, vld1q_u8,
    vmulq_u8, vnegq_s32, vpaddlq_s8, vpaddlq_s16, vreinterpret_u8_u16, vreinterpretq_s8_u8,
    vshrq_n_u8, vst1q_s8, vst1q_s32, vsubq_s8, vsubq_s32, vuzp1q_s8, vuzp2q_s8,
};
use std::sync::atomic::{AtomicU8, Ordering};

#[path = "gdn128_aarch64.rs"]
mod gdn128;

const UNINIT: u8 = 0;
const ABSENT: u8 = 1;
const PRESENT: u8 = 2;

static DOTPROD_STATE: AtomicU8 = AtomicU8::new(UNINIT);
static I8MM_STATE: AtomicU8 = AtomicU8::new(UNINIT);
static SVE_STATE: AtomicU8 = AtomicU8::new(UNINIT);

// FCVTL is part of baseline AArch64 NEON, independently of the optional FP16
// arithmetic extension. Its exact finite widening ignores FZ16. Sanitizing via
// the integer exceptional check also avoids AHP/DN and signaling-NaN changes.
#[cfg(target_feature = "neon")]
#[inline]
pub(super) fn widen_f16_four(bits: [u16; 4]) -> [f32; 4] {
    // SAFETY: this wrapper is compiled only for targets with baseline NEON.
    // The fixed array supplies every input element and no memory is retained.
    unsafe { widen_f16_four_neon(bits) }
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn widen_f16_four_neon(bits: [u16; 4]) -> [f32; 4] {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vld1_u16, vmaxv_u16, vreinterpret_f16_u16, vst1q_f32,
    };
    // SAFETY: fixed-array extent covers the unaligned load. This function is
    // compiled only when baseline NEON is enabled for its AArch64 target.
    let raw = unsafe { vld1_u16(bits.as_ptr()) };
    if vmaxv_u16(vand_u16(raw, vdup_n_u16(0x7fff))) >= 0x7c00 {
        return bits.map(bonsai_ternary::half_to_float);
    }
    let value = vcvt_f32_f16(vreinterpret_f16_u16(raw));
    let mut output = [0.0; 4];
    // SAFETY: output is a unique valid four-element array; unaligned stores
    // are supported, and the vector contains four initialized values.
    unsafe { vst1q_f32(output.as_mut_ptr(), value) };
    output
}

#[cfg(target_feature = "neon")]
#[inline]
pub(super) fn widen_f16_eight(bits: &[u16; 8]) -> [[f32; 4]; 2] {
    // SAFETY: this wrapper is compiled only when baseline NEON is available;
    // fixed-size input and output arrays cover every unaligned access.
    unsafe { widen_f16_eight_neon(bits) }
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn widen_f16_eight_neon(bits: &[u16; 8]) -> [[f32; 4]; 2] {
    use core::arch::aarch64::{
        vandq_u16, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_u16, vget_low_f16, vld1q_u16,
        vmaxvq_u16, vreinterpretq_f16_u16, vst1q_f32,
    };
    // SAFETY: fixed-array extent covers the unaligned load. The enclosing
    // cfg ensures baseline AArch64 NEON; no optional FP16 arithmetic is used.
    let raw = unsafe { vld1q_u16(bits.as_ptr()) };
    if vmaxvq_u16(vandq_u16(raw, vdupq_n_u16(0x7fff))) >= 0x7c00 {
        return super::half::portable_eight(bits);
    }
    let half = vreinterpretq_f16_u16(raw);
    let first = vcvt_f32_f16(vget_low_f16(half));
    let second = vcvt_high_f32_f16(half);
    let mut output = [[0.0; 4]; 2];
    // SAFETY: the first output is a valid unique four-element array, and
    // `first` contains four initialized values; unaligned stores are valid.
    unsafe { vst1q_f32(output[0].as_mut_ptr(), first) };
    // SAFETY: the second output is a disjoint valid four-element array, and
    // `second` contains four initialized values; unaligned stores are valid.
    unsafe { vst1q_f32(output[1].as_mut_ptr(), second) };
    output
}

#[inline]
pub(super) fn has_dotprod() -> bool {
    if cfg!(target_feature = "dotprod") {
        return true;
    }
    match DOTPROD_STATE.load(Ordering::Relaxed) {
        PRESENT => true,
        ABSENT => false,
        _ => {
            let detected = std::arch::is_aarch64_feature_detected!("dotprod");
            DOTPROD_STATE.store(if detected { PRESENT } else { ABSENT }, Ordering::Relaxed);
            detected
        }
    }
}

#[inline]
pub(super) fn has_i8mm() -> bool {
    if cfg!(target_feature = "i8mm") {
        return true;
    }
    match I8MM_STATE.load(Ordering::Relaxed) {
        PRESENT => true,
        ABSENT => false,
        _ => {
            let detected = std::arch::is_aarch64_feature_detected!("i8mm");
            I8MM_STATE.store(if detected { PRESENT } else { ABSENT }, Ordering::Relaxed);
            detected
        }
    }
}

#[cfg(target_os = "windows")]
fn probe_sve() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn IsProcessorFeaturePresent(processor_feature: u32) -> i32;
    }
    const PF_ARM_SVE_INSTRUCTIONS_AVAILABLE: u32 = 46;
    // SAFETY: `IsProcessorFeaturePresent` is a read-only Windows OS query.
    unsafe { IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0 }
}

#[cfg(not(target_os = "windows"))]
fn probe_sve() -> bool {
    std::arch::is_aarch64_feature_detected!("sve")
}

#[inline]
pub(super) fn has_sve() -> bool {
    if cfg!(target_feature = "sve") {
        return true;
    }
    match SVE_STATE.load(Ordering::Relaxed) {
        PRESENT => true,
        ABSENT => false,
        _ => {
            let detected = probe_sve();
            SVE_STATE.store(if detected { PRESENT } else { ABSENT }, Ordering::Relaxed);
            detected
        }
    }
}

#[inline]
fn prefetch_l1(ptr: *const u8) {
    // SAFETY: `prfm pldl1keep` is a non-faulting architectural read prefetch hint.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
}

#[inline]
fn prefetch_row_blocks<const ROWS: usize, const BYTES: usize>(
    row_chunks: &[&[[u8; BYTES]]; ROWS],
    block_idx: usize,
    block_count: usize,
) {
    if block_idx + 2 < block_count {
        for chunk in row_chunks {
            prefetch_l1(chunk[block_idx + 2].as_ptr());
        }
    }
}

#[inline]
fn prefetch_pq2_tokens_block(
    tokens: &[&[super::Pq2Activation]],
    block_idx: usize,
    block_count: usize,
) {
    if block_idx + 1 < block_count {
        for tok in tokens {
            let ptr = tok[block_idx + 1].values.as_ptr().cast::<u8>();
            prefetch_l1(ptr);
            prefetch_l1(ptr.wrapping_add(64));
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u8x16(bytes: &[u8; 16]) -> uint8x16_t {
    // SAFETY: `bytes` is a valid 16-byte array reference and `vld1q_u8` requires no alignment.
    unsafe { vld1q_u8(bytes.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u8x8(bytes: &[u8; 8]) -> uint8x8_t {
    // SAFETY: `bytes` is a valid 8-byte array reference and `vld1_u8` requires no alignment.
    unsafe { vld1_u8(bytes.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_s8x16(bytes: &[i8; 16]) -> int8x16_t {
    // SAFETY: `bytes` is a valid 16-byte `i8` array reference and `vld1q_s8` requires no alignment.
    unsafe { vld1q_s8(bytes.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_s8x16(vec: int8x16_t, out: &mut [i8; 16]) {
    // SAFETY: `out` is a valid mutable 16-byte `i8` array reference and `vst1q_s8` requires no alignment.
    unsafe { vst1q_s8(out.as_mut_ptr(), vec) };
}

#[inline]
#[target_feature(enable = "neon")]
fn load_s32x4(values: &[i32; 4]) -> int32x4_t {
    // SAFETY: `values` is a valid 4-element `i32` array reference and `vld1q_s32` requires no alignment.
    unsafe { vld1q_s32(values.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_s32x4(vec: int32x4_t, out: &mut [i32; 4]) {
    // SAFETY: `out` is a valid mutable 4-element `i32` array reference and `vst1q_s32` requires no alignment.
    unsafe { vst1q_s32(out.as_mut_ptr(), vec) };
}

#[inline]
#[target_feature(enable = "neon")]
fn load_f32x4_neon(values: &[f32; 4]) -> core::arch::aarch64::float32x4_t {
    // SAFETY: `values` is a valid 4-element `f32` array reference and `vld1q_f32` requires no alignment.
    unsafe { core::arch::aarch64::vld1q_f32(values.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_f32x2_dup_neon(scales: &[f32; 2]) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{vcombine_f32, vld1_f32};
    // SAFETY: `scales` is a valid 2-element `f32` array reference and `vld1_f32` requires no alignment.
    let pair = unsafe { vld1_f32(scales.as_ptr()) };
    vcombine_f32(pair, pair)
}

#[inline]
#[target_feature(enable = "neon")]
fn store_f32x4_neon(vec: core::arch::aarch64::float32x4_t, out: &mut [f32; 4]) {
    // SAFETY: `out` is a valid mutable 4-element `f32` array reference and `vst1q_f32` requires no alignment.
    unsafe { core::arch::aarch64::vst1q_f32(out.as_mut_ptr(), vec) };
}

/// Extracts signed trits (`-1..=1`) from unsigned fractional base-3 residues `v`:
/// `((u16::from(v) * 3) >> 8) as i8 - 1` equals `-1` for `v < 86`, `0` for `86..171`,
/// and `+1` for `v >= 171`. Since NEON `vcltq_u8` / `vcgeq_u8` yield `0xFF` (`-1_i8`)
/// when true and `0x00` (`0_i8`) when false, `lt_86 - ge_171` computes all 16 signed
/// trits in 3 instructions without widening.
#[inline]
#[target_feature(enable = "neon")]
fn extract_trit_s8x16_consts(v: uint8x16_t, c86: uint8x16_t, c171: uint8x16_t) -> int8x16_t {
    let lt_86 = vreinterpretq_s8_u8(vcltq_u8(v, c86));
    let ge_171 = vreinterpretq_s8_u8(vcgeq_u8(v, c171));
    vsubq_s8(lt_86, ge_171)
}

/// Given `next = (3 * v) mod 256`, the high byte of `3 * v` is
/// `(v >> 7) + (next < v)`. The first term counts the carry from doubling
/// and the second counts the carry from adding v to that low byte. Subtract
/// one by using the complementary comparison's all-ones mask. CMHS and USRA
/// therefore recover the signed trit wherever we already need both residues.
#[inline]
#[target_feature(enable = "neon")]
fn trit_from_residues(v: uint8x16_t, next: uint8x16_t) -> int8x16_t {
    use core::arch::aarch64::vsraq_n_u8;
    vreinterpretq_s8_u8(vsraq_n_u8::<7>(vcgeq_u8(next, v), v))
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_ptq1_vectors(packed: &[u8; 28]) -> [int8x16_t; 8] {
    use core::arch::aarch64::vdup_n_u16;
    const POW3_MID_01: [u8; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3];
    const POW3_MID_23: [u8; 16] = [9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27];
    const POW3_TAIL: [u8; 16] = [81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 3, 3, 9, 9, 27, 27];

    let c86 = vdupq_n_u8(86);
    let c171 = vdupq_n_u8(171);
    let q0 = load_u8x16(&packed[..16].as_chunks::<16>().0[0]);
    let q1 = vmulq_u8(q0, vdupq_n_u8(3));
    let q2 = vmulq_u8(q0, vdupq_n_u8(9));
    let q3 = vmulq_u8(q0, vdupq_n_u8(27));
    let q4 = vmulq_u8(q0, vdupq_n_u8(81));
    let t0 = trit_from_residues(q0, q1);
    let t1 = trit_from_residues(q1, q2);
    let t2 = trit_from_residues(q2, q3);
    let t3 = trit_from_residues(q3, q4);
    let t4 = extract_trit_s8x16_consts(q4, c86, c171);

    let q_mid_half = load_u8x8(&packed[16..24].as_chunks::<8>().0[0]);
    let q_mid = vcombine_u8(q_mid_half, q_mid_half);
    let t5 = extract_trit_s8x16_consts(vmulq_u8(q_mid, load_u8x16(&POW3_MID_01)), c86, c171);
    let t6 = extract_trit_s8x16_consts(vmulq_u8(q_mid, load_u8x16(&POW3_MID_23)), c86, c171);

    let tail_half = vreinterpret_u8_u16(vdup_n_u16(u16::from_le_bytes([packed[24], packed[25]])));
    let q_tail = vcombine_u8(q_mid_half, tail_half);
    let t7 = extract_trit_s8x16_consts(vmulq_u8(q_tail, load_u8x16(&POW3_TAIL)), c86, c171);

    [t0, t1, t2, t3, t4, t5, t6, t7]
}

#[target_feature(enable = "neon")]
fn decode_ptq1_trits_neon(packed: &[u8; 28]) -> [[i8; 16]; 8] {
    let vectors = unpack_ptq1_vectors(packed);
    let mut out = [[0_i8; 16]; 8];
    for (vec, dst) in vectors.into_iter().zip(&mut out) {
        store_s8x16(vec, dst);
    }
    out
}

#[inline]
pub(super) fn decode_ptq1_trits_i8(packed: &[u8; 28]) -> [[i8; 16]; 8] {
    // SAFETY: Baseline NEON is mandatory on all 64-bit ARM (`aarch64`) targets.
    unsafe { decode_ptq1_trits_neon(packed) }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sdot32_vec(w0: int8x16_t, w1: int8x16_t, a0: int8x16_t, a1: int8x16_t) -> int32x4_t {
    let acc0 = vdotq_s32(vdupq_n_s32(0), w0, a0);
    vdotq_s32(acc0, w1, a1)
}

#[target_feature(enable = "neon,dotprod")]
fn dot32_s8_lanes_dotprod(w0: &[i8; 16], w1: &[i8; 16], a0: &[i8; 16], a1: &[i8; 16]) -> [i32; 4] {
    let acc = sdot32_vec(
        load_s8x16(w0),
        load_s8x16(w1),
        load_s8x16(a0),
        load_s8x16(a1),
    );
    let mut out = [0_i32; 4];
    store_s32x4(acc, &mut out);
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot32_s8_sum_dotprod(w0: &[i8; 16], w1: &[i8; 16], a0: &[i8; 16], a1: &[i8; 16]) -> i32 {
    let acc = sdot32_vec(
        load_s8x16(w0),
        load_s8x16(w1),
        load_s8x16(a0),
        load_s8x16(a1),
    );
    vaddvq_s32(acc)
}

#[inline]
pub(super) fn dot32_s8_lanes(
    w0: &[i8; 16],
    w1: &[i8; 16],
    a0: &[i8; 16],
    a1: &[i8; 16],
) -> Option<[i32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot32_s8_lanes_dotprod(w0, w1, a0, a1) })
}

#[inline]
pub(super) fn dot32_s8_sum(
    w0: &[i8; 16],
    w1: &[i8; 16],
    a0: &[i8; 16],
    a1: &[i8; 16],
) -> Option<i32> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot32_s8_sum_dotprod(w0, w1, a0, a1) })
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_block_lanes_dotprod(packed: &[u8; 28], activations: [&[i8; 32]; 4]) -> [[i32; 4]; 4] {
    let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(packed);
    let pairs = [(t0, t1), (t2, t3), (t4, t5), (t6, t7)];
    let mut out = [[0_i32; 4]; 4];
    for (group, ((w0, w1), act)) in pairs.into_iter().zip(activations).enumerate() {
        let a_halves = act.as_chunks::<16>().0;
        let acc = sdot32_vec(w0, w1, load_s8x16(&a_halves[0]), load_s8x16(&a_halves[1]));
        store_s32x4(acc, &mut out[group]);
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_block_groups_dotprod(packed: &[u8; 28], activations: [&[i8; 32]; 4]) -> [i32; 4] {
    let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(packed);
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let g0 = sdot32_vec(t0, t1, load_s8x16(&a0[0]), load_s8x16(&a0[1]));
    let g1 = sdot32_vec(t2, t3, load_s8x16(&a1[0]), load_s8x16(&a1[1]));
    let g2 = sdot32_vec(t4, t5, load_s8x16(&a2[0]), load_s8x16(&a2[1]));
    let g3 = sdot32_vec(t6, t7, load_s8x16(&a3[0]), load_s8x16(&a3[1]));
    let mut out = [0_i32; 4];
    store_s32x4(reduce4_s32x4_addp(g0, g1, g2, g3), &mut out);
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_rows_lanes_dotprod<const ROWS: usize>(
    packed: [&[u8; 28]; ROWS],
    activations: [&[i8; 32]; 4],
) -> [[[i32; 4]; 4]; ROWS] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act_pairs = [
        (load_s8x16(&a0[0]), load_s8x16(&a0[1])),
        (load_s8x16(&a1[0]), load_s8x16(&a1[1])),
        (load_s8x16(&a2[0]), load_s8x16(&a2[1])),
        (load_s8x16(&a3[0]), load_s8x16(&a3[1])),
    ];
    let mut out = [[[0_i32; 4]; 4]; ROWS];
    for (row, block) in packed.into_iter().enumerate() {
        let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(block);
        let pairs = [(t0, t1), (t2, t3), (t4, t5), (t6, t7)];
        for (group, ((w0, w1), (act0, act1))) in pairs.into_iter().zip(act_pairs).enumerate() {
            let acc = sdot32_vec(w0, w1, act0, act1);
            store_s32x4(acc, &mut out[row][group]);
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_rows_groups_dotprod<const ROWS: usize>(
    packed: [&[u8; 28]; ROWS],
    activations: [&[i8; 32]; 4],
) -> [[i32; 4]; ROWS] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act_pairs = [
        (load_s8x16(&a0[0]), load_s8x16(&a0[1])),
        (load_s8x16(&a1[0]), load_s8x16(&a1[1])),
        (load_s8x16(&a2[0]), load_s8x16(&a2[1])),
        (load_s8x16(&a3[0]), load_s8x16(&a3[1])),
    ];
    let mut out = [[0_i32; 4]; ROWS];
    for (row, block) in packed.into_iter().enumerate() {
        let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(block);
        let g0 = sdot32_vec(t0, t1, act_pairs[0].0, act_pairs[0].1);
        let g1 = sdot32_vec(t2, t3, act_pairs[1].0, act_pairs[1].1);
        let g2 = sdot32_vec(t4, t5, act_pairs[2].0, act_pairs[2].1);
        let g3 = sdot32_vec(t6, t7, act_pairs[3].0, act_pairs[3].1);
        store_s32x4(reduce4_s32x4_addp(g0, g1, g2, g3), &mut out[row]);
    }
    out
}

#[inline]
pub(super) fn dot_ptq1_sixteen_rows_lanes(
    packed: [&[u8; 28]; 16],
    activations: [&[i8; 32]; 4],
) -> Option<[[[i32; 4]; 4]; 16]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_rows_lanes_dotprod(packed, activations) })
}

#[inline]
pub(super) fn dot_ptq1_sixteen_rows_groups(
    packed: [&[u8; 28]; 16],
    activations: [&[i8; 32]; 4],
) -> Option<[[i32; 4]; 16]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_rows_groups_dotprod(packed, activations) })
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_four_rows_lanes_dotprod(
    packed: [&[u8; 28]; 4],
    activations: [&[i8; 32]; 4],
) -> [[[i32; 4]; 4]; 4] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act_pairs = [
        (load_s8x16(&a0[0]), load_s8x16(&a0[1])),
        (load_s8x16(&a1[0]), load_s8x16(&a1[1])),
        (load_s8x16(&a2[0]), load_s8x16(&a2[1])),
        (load_s8x16(&a3[0]), load_s8x16(&a3[1])),
    ];
    let mut out = [[[0_i32; 4]; 4]; 4];
    for (row, block) in packed.into_iter().enumerate() {
        let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(block);
        let pairs = [(t0, t1), (t2, t3), (t4, t5), (t6, t7)];
        for (group, ((w0, w1), (act0, act1))) in pairs.into_iter().zip(act_pairs).enumerate() {
            let acc = sdot32_vec(w0, w1, act0, act1);
            store_s32x4(acc, &mut out[row][group]);
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_four_rows_groups_dotprod(
    packed: [&[u8; 28]; 4],
    activations: [&[i8; 32]; 4],
) -> [[i32; 4]; 4] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act00 = load_s8x16(&a0[0]);
    let act01 = load_s8x16(&a0[1]);
    let act10 = load_s8x16(&a1[0]);
    let act11 = load_s8x16(&a1[1]);
    let act20 = load_s8x16(&a2[0]);
    let act21 = load_s8x16(&a2[1]);
    let act30 = load_s8x16(&a3[0]);
    let act31 = load_s8x16(&a3[1]);
    let mut out = [[0_i32; 4]; 4];
    for (row, block) in packed.into_iter().enumerate() {
        let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(block);
        let g0 = sdot32_vec(t0, t1, act00, act01);
        let g1 = sdot32_vec(t2, t3, act10, act11);
        let g2 = sdot32_vec(t4, t5, act20, act21);
        let g3 = sdot32_vec(t6, t7, act30, act31);
        store_s32x4(reduce4_s32x4_addp(g0, g1, g2, g3), &mut out[row]);
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_eight_rows_lanes_dotprod(
    packed: [&[u8; 28]; 8],
    activations: [&[i8; 32]; 4],
) -> [[[i32; 4]; 4]; 8] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act_pairs = [
        (load_s8x16(&a0[0]), load_s8x16(&a0[1])),
        (load_s8x16(&a1[0]), load_s8x16(&a1[1])),
        (load_s8x16(&a2[0]), load_s8x16(&a2[1])),
        (load_s8x16(&a3[0]), load_s8x16(&a3[1])),
    ];
    let mut out = [[[0_i32; 4]; 4]; 8];
    for (row, block) in packed.into_iter().enumerate() {
        let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(block);
        let pairs = [(t0, t1), (t2, t3), (t4, t5), (t6, t7)];
        for (group, ((w0, w1), (act0, act1))) in pairs.into_iter().zip(act_pairs).enumerate() {
            let acc = sdot32_vec(w0, w1, act0, act1);
            store_s32x4(acc, &mut out[row][group]);
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_eight_rows_groups_dotprod(
    packed: [&[u8; 28]; 8],
    activations: [&[i8; 32]; 4],
) -> [[i32; 4]; 8] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act00 = load_s8x16(&a0[0]);
    let act01 = load_s8x16(&a0[1]);
    let act10 = load_s8x16(&a1[0]);
    let act11 = load_s8x16(&a1[1]);
    let act20 = load_s8x16(&a2[0]);
    let act21 = load_s8x16(&a2[1]);
    let act30 = load_s8x16(&a3[0]);
    let act31 = load_s8x16(&a3[1]);
    let mut out = [[0_i32; 4]; 8];
    for (row, block) in packed.into_iter().enumerate() {
        let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(block);
        let g0 = sdot32_vec(t0, t1, act00, act01);
        let g1 = sdot32_vec(t2, t3, act10, act11);
        let g2 = sdot32_vec(t4, t5, act20, act21);
        let g3 = sdot32_vec(t6, t7, act30, act31);
        store_s32x4(reduce4_s32x4_addp(g0, g1, g2, g3), &mut out[row]);
    }
    out
}

#[inline]
pub(super) fn dot_ptq1_eight_rows_lanes(
    packed: [&[u8; 28]; 8],
    activations: [&[i8; 32]; 4],
) -> Option<[[[i32; 4]; 4]; 8]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_eight_rows_lanes_dotprod(packed, activations) })
}

#[inline]
pub(super) fn dot_ptq1_eight_rows_groups(
    packed: [&[u8; 28]; 8],
    activations: [&[i8; 32]; 4],
) -> Option<[[i32; 4]; 8]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_eight_rows_groups_dotprod(packed, activations) })
}

#[inline]
pub(super) fn dot_ptq1_block_lanes(
    packed: &[u8; 28],
    activations: [&[i8; 32]; 4],
) -> Option<[[i32; 4]; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_block_lanes_dotprod(packed, activations) })
}

#[inline]
pub(super) fn dot_ptq1_block_groups(
    packed: &[u8; 28],
    activations: [&[i8; 32]; 4],
) -> Option<[i32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_block_groups_dotprod(packed, activations) })
}

#[inline]
pub(super) fn dot_ptq1_four_rows_lanes(
    packed: [&[u8; 28]; 4],
    activations: [&[i8; 32]; 4],
) -> Option<[[[i32; 4]; 4]; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_four_rows_lanes_dotprod(packed, activations) })
}

#[inline]
pub(super) fn dot_ptq1_four_rows_groups(
    packed: [&[u8; 28]; 4],
    activations: [&[i8; 32]; 4],
) -> Option<[[i32; 4]; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_four_rows_groups_dotprod(packed, activations) })
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn pq2_half_unsigned_sdot_masked(
    acc: int32x4_t,
    w: uint8x16_t,
    p0: int8x16_t,
    p1: int8x16_t,
    p2: int8x16_t,
    p3: int8x16_t,
    mask: uint8x16_t,
) -> int32x4_t {
    let w0 = vreinterpretq_s8_u8(vandq_u8(w, mask));
    let w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(w), mask));
    let w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(w), mask));
    let w3 = vreinterpretq_s8_u8(vshrq_n_u8::<6>(w));
    let acc = vdotq_s32(acc, w0, p0);
    let acc = vdotq_s32(acc, w1, p1);
    let acc = vdotq_s32(acc, w2, p2);
    vdotq_s32(acc, w3, p3)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn pq2_half_unsigned_sdot(
    acc: int32x4_t,
    w: uint8x16_t,
    p0: int8x16_t,
    p1: int8x16_t,
    p2: int8x16_t,
    p3: int8x16_t,
) -> int32x4_t {
    pq2_half_unsigned_sdot_masked(acc, w, p0, p1, p2, p3, vdupq_n_u8(3))
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_consumption_dotprod(packed: &[u8; 32], planes: &[i8; 128], activation_sum: i32) -> i32 {
    let mut acc = vdupq_n_s32(0);
    for (bytes, half_planes) in packed
        .as_chunks::<16>()
        .0
        .iter()
        .zip(planes.as_chunks::<64>().0)
    {
        let w = load_u8x16(bytes);
        let p = half_planes.as_chunks::<16>().0;
        acc = pq2_half_unsigned_sdot(
            acc,
            w,
            load_s8x16(&p[0]),
            load_s8x16(&p[1]),
            load_s8x16(&p[2]),
            load_s8x16(&p[3]),
        );
    }
    vaddvq_s32(acc) - activation_sum
}

#[inline]
#[target_feature(enable = "neon")]
fn reduce4_s32x4_addp(v0: int32x4_t, v1: int32x4_t, v2: int32x4_t, v3: int32x4_t) -> int32x4_t {
    use core::arch::aarch64::vpaddq_s32;
    vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3))
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_four_consumption_dotprod(
    packed: [&[u8; 32]; 4],
    planes: &[i8; 128],
    activation_sum: i32,
) -> [i32; 4] {
    let mut acc = [vdupq_n_s32(0); 4];
    for (half, half_planes) in planes.as_chunks::<64>().0.iter().enumerate() {
        let p = half_planes.as_chunks::<16>().0;
        let p0 = load_s8x16(&p[0]);
        let p1 = load_s8x16(&p[1]);
        let p2 = load_s8x16(&p[2]);
        let p3 = load_s8x16(&p[3]);
        for row in 0..4 {
            let bytes = &packed[row].as_chunks::<16>().0[half];
            acc[row] = pq2_half_unsigned_sdot(acc[row], load_u8x16(bytes), p0, p1, p2, p3);
        }
    }
    let reduced = reduce4_s32x4_addp(acc[0], acc[1], acc[2], acc[3]);
    let mut out = [0_i32; 4];
    store_s32x4(reduced, &mut out);
    out.map(|v| v - activation_sum)
}

#[target_feature(enable = "neon")]
fn sum_s8_128_neon(planes: &[i8; 128]) -> i32 {
    let mut acc = vdupq_n_s32(0);
    for chunk in planes.as_chunks::<16>().0 {
        let v = load_s8x16(chunk);
        acc = vaddq_s32(acc, vpaddlq_s16(vpaddlq_s8(v)));
    }
    vaddvq_s32(acc)
}

#[inline]
pub(super) fn dot_pq2_consumption_block(
    packed: &[u8; 32],
    planes: &[i8; 128],
    activation_sum: i32,
) -> Option<i32> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_pq2_consumption_dotprod(packed, planes, activation_sum) })
}

#[inline]
pub(super) fn dot_pq2_four_consumption_precomputed(
    packed: [&[u8; 32]; 4],
    planes: &[i8; 128],
    activation_sum: i32,
) -> Option<[i32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_pq2_four_consumption_dotprod(packed, planes, activation_sum) })
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_eight_consumption_dotprod(
    packed: [&[u8; 32]; 8],
    planes: &[i8; 128],
    activation_sum: i32,
) -> [i32; 8] {
    let mut acc = [vdupq_n_s32(0); 8];
    for (half, half_planes) in planes.as_chunks::<64>().0.iter().enumerate() {
        let p = half_planes.as_chunks::<16>().0;
        let p0 = load_s8x16(&p[0]);
        let p1 = load_s8x16(&p[1]);
        let p2 = load_s8x16(&p[2]);
        let p3 = load_s8x16(&p[3]);
        for row in 0..8 {
            let bytes = &packed[row].as_chunks::<16>().0[half];
            acc[row] = pq2_half_unsigned_sdot(acc[row], load_u8x16(bytes), p0, p1, p2, p3);
        }
    }
    let sum_vec = vdupq_n_s32(activation_sum);
    let reduced_lo = vsubq_s32(reduce4_s32x4_addp(acc[0], acc[1], acc[2], acc[3]), sum_vec);
    let reduced_hi = vsubq_s32(reduce4_s32x4_addp(acc[4], acc[5], acc[6], acc[7]), sum_vec);
    let mut out_lo = [0_i32; 4];
    let mut out_hi = [0_i32; 4];
    store_s32x4(reduced_lo, &mut out_lo);
    store_s32x4(reduced_hi, &mut out_hi);
    [
        out_lo[0], out_lo[1], out_lo[2], out_lo[3], out_hi[0], out_hi[1], out_hi[2], out_hi[3],
    ]
}

macro_rules! pq2_scale_accum_asm {
    ($sum:literal, $scale:literal, $dot:literal, fused) => {
        concat!("fmla ", $sum, ".4s, ", $scale, ".4s, ", $dot, ".4s\n")
    };
    ($sum:literal, $scale:literal, $dot:literal, nonfused) => {
        concat!(
            "fmul ", $dot, ".4s, ", $scale, ".4s, ", $dot, ".4s\n", "fadd ", $sum, ".4s, ", $sum,
            ".4s, ", $dot, ".4s\n",
        )
    };
}

macro_rules! pq2_load_act_asm {
    () => {
        concat!(
            "ldr s6, [{act}], #4\n",
            "ldp q10, q11, [{act}, #32]\n",
            "ldp q12, q13, [{act}, #64]\n",
            "ldp q14, q15, [{act}, #96]\n",
            "ldp q8, q9, [{act}], #128\n",
            "ld1r {{v7.4s}}, [{act}], #4\n",
        )
    };
}

// Leave digits one and two at their packed bit positions. Their SDOT operands
// range from 0 to 12 and 0 to 48, so signed-byte multiplication remains exact.
// Accumulating each into its own vector lets the three dot chains issue
// independently. Each middle sum is exactly divisible by its power of four,
// including negative sums, and even 32 products of 48 * -128 fit an i32 lane.
macro_rules! pq2_row_sdot_asm {
    ($p:literal, $acc:literal) => {
        concat!(
            "ldp q24, q25, [{",
            $p,
            "}], #32\n",
            "movi ",
            $acc,
            ".2d, #0\n",
            "movi v28.2d, #0\n",
            "movi v29.2d, #0\n",
            "and v31.16b, v24.16b, v5.16b\n",
            "sdot ",
            $acc,
            ".4s, v31.16b, v8.16b\n",
            "and v31.16b, v24.16b, v26.16b\n",
            "sdot v28.4s, v31.16b, v9.16b\n",
            "and v31.16b, v24.16b, v27.16b\n",
            "sdot v29.4s, v31.16b, v10.16b\n",
            "ushr v24.16b, v24.16b, #6\n",
            "sdot ",
            $acc,
            ".4s, v24.16b, v11.16b\n",
            "and v31.16b, v25.16b, v5.16b\n",
            "sdot ",
            $acc,
            ".4s, v31.16b, v12.16b\n",
            "and v31.16b, v25.16b, v26.16b\n",
            "sdot v28.4s, v31.16b, v13.16b\n",
            "and v31.16b, v25.16b, v27.16b\n",
            "sdot v29.4s, v31.16b, v14.16b\n",
            "ushr v25.16b, v25.16b, #6\n",
            "sdot ",
            $acc,
            ".4s, v25.16b, v15.16b\n",
            "ssra ",
            $acc,
            ".4s, v28.4s, #2\n",
            "ssra ",
            $acc,
            ".4s, v29.4s, #4\n",
        )
    };
}

// In a full quartet, schedule one independent integer chain per row. For each
// chain form 16*D2 from both halves, shift to 4*D2, add 4*D1 and shift once
// more. Both signed right shifts divide exactly, including negative products.
// D0 and D3 then add at unit scale. Each lane has at most 32 products bounded
// by 48*128. The two middle digits no longer need their own zeroed sums.
macro_rules! pq2_masked_quad_asm {
    ($a:literal, $b:literal, $c:literal, $d:literal, $mask:literal, $act:literal) => {
        concat!(
            "and v31.16b, ",
            $a,
            ".16b, ",
            $mask,
            ".16b\n",
            "sdot v16.4s, v31.16b, ",
            $act,
            ".16b\n",
            "and v31.16b, ",
            $b,
            ".16b, ",
            $mask,
            ".16b\n",
            "sdot v17.4s, v31.16b, ",
            $act,
            ".16b\n",
            "and v31.16b, ",
            $c,
            ".16b, ",
            $mask,
            ".16b\n",
            "sdot v18.4s, v31.16b, ",
            $act,
            ".16b\n",
            "and v31.16b, ",
            $d,
            ".16b, ",
            $mask,
            ".16b\n",
            "sdot v19.4s, v31.16b, ",
            $act,
            ".16b\n",
        )
    };
}

macro_rules! pq2_quad_sdot_asm {
    ($p0:literal, $p1:literal, $p2:literal, $p3:literal) => {
        concat!(
            "ldp q20, q21, [{",
            $p0,
            "}], #32\n",
            "ldp q22, q23, [{",
            $p1,
            "}], #32\n",
            "ldp q24, q25, [{",
            $p2,
            "}], #32\n",
            "ldp q28, q29, [{",
            $p3,
            "}], #32\n",
            "movi v16.2d, #0\n",
            "movi v17.2d, #0\n",
            "movi v18.2d, #0\n",
            "movi v19.2d, #0\n",
            pq2_masked_quad_asm!("v20", "v22", "v24", "v28", "v27", "v10"),
            pq2_masked_quad_asm!("v21", "v23", "v25", "v29", "v27", "v14"),
            "sshr v16.4s, v16.4s, #2\n",
            "sshr v17.4s, v17.4s, #2\n",
            "sshr v18.4s, v18.4s, #2\n",
            "sshr v19.4s, v19.4s, #2\n",
            pq2_masked_quad_asm!("v20", "v22", "v24", "v28", "v26", "v9"),
            pq2_masked_quad_asm!("v21", "v23", "v25", "v29", "v26", "v13"),
            "sshr v16.4s, v16.4s, #2\n",
            "sshr v17.4s, v17.4s, #2\n",
            "sshr v18.4s, v18.4s, #2\n",
            "sshr v19.4s, v19.4s, #2\n",
            pq2_masked_quad_asm!("v20", "v22", "v24", "v28", "v5", "v8"),
            pq2_masked_quad_asm!("v21", "v23", "v25", "v29", "v5", "v12"),
            "ushr v20.16b, v20.16b, #6\n",
            "ushr v22.16b, v22.16b, #6\n",
            "ushr v24.16b, v24.16b, #6\n",
            "ushr v28.16b, v28.16b, #6\n",
            "sdot v16.4s, v20.16b, v11.16b\n",
            "sdot v17.4s, v22.16b, v11.16b\n",
            "sdot v18.4s, v24.16b, v11.16b\n",
            "sdot v19.4s, v28.16b, v11.16b\n",
            "ushr v21.16b, v21.16b, #6\n",
            "ushr v23.16b, v23.16b, #6\n",
            "ushr v25.16b, v25.16b, #6\n",
            "ushr v29.16b, v29.16b, #6\n",
            "sdot v16.4s, v21.16b, v15.16b\n",
            "sdot v17.4s, v23.16b, v15.16b\n",
            "sdot v18.4s, v25.16b, v15.16b\n",
            "sdot v19.4s, v29.16b, v15.16b\n",
            "addp v16.4s, v16.4s, v17.4s\n",
            "addp v18.4s, v18.4s, v19.4s\n",
            "addp v16.4s, v16.4s, v18.4s\n",
            "sub v16.4s, v16.4s, v7.4s\n",
            "scvtf v16.4s, v16.4s\n",
        )
    };
}

// PQ2 and Q8_0 both store a half scale before each 32-byte payload. Load
// independent low/high quartets, leaving each pointer at its payload. Only the
// final lane insert depends on both chains of halfword loads.
// The shifted magnitude in v31 compares against 0xf800 for either sign.
macro_rules! load_scale_octet_asm {
    ($p0:literal, $p1:literal, $p2:literal, $p3:literal,
     $p4:literal, $p5:literal, $p6:literal, $p7:literal) => {
        concat!(
            "ldr h30, [{",
            $p0,
            "}], #2\n",
            "ldr h31, [{",
            $p4,
            "}], #2\n",
            "ld1 {{v30.h}}[1], [{",
            $p1,
            "}], #2\n",
            "ld1 {{v31.h}}[1], [{",
            $p5,
            "}], #2\n",
            "ld1 {{v30.h}}[2], [{",
            $p2,
            "}], #2\n",
            "ld1 {{v31.h}}[2], [{",
            $p6,
            "}], #2\n",
            "ld1 {{v30.h}}[3], [{",
            $p3,
            "}], #2\n",
            "ld1 {{v31.h}}[3], [{",
            $p7,
            "}], #2\n",
            "ins v30.d[1], v31.d[0]\n",
            "shl v31.8h, v30.8h, #1\n",
        )
    };
}

macro_rules! pq2_octet_block_asm {
    (
        $p0:literal,
        $p1:literal,
        $p2:literal,
        $p3:literal,
        $p4:literal,
        $p5:literal,
        $p6:literal,
        $p7:literal,
        $sum0:literal,
        $sum1:literal,
        $fused:ident
    ) => {
        concat!(
            load_scale_octet_asm!($p0, $p1, $p2, $p3, $p4, $p5, $p6, $p7),
            "umax v4.8h, v4.8h, v31.8h\n",
            pq2_quad_sdot_asm!($p0, $p1, $p2, $p3),
            "fcvtl v31.4s, v30.4h\n",
            "fmul v31.4s, v31.4s, v6.s[0]\n",
            pq2_scale_accum_asm!($sum0, "v31", "v16", $fused),
            pq2_quad_sdot_asm!($p4, $p5, $p6, $p7),
            "fcvtl2 v30.4s, v30.8h\n",
            "fmul v30.4s, v30.4s, v6.s[0]\n",
            pq2_scale_accum_asm!($sum1, "v30", "v16", $fused),
        )
    };
}

macro_rules! pq2_1row_block_asm {
    (fused) => {
        concat!(
            "ldr h30, [{p0}], #2\n",
            "shl v31.4h, v30.4h, #1\n",
            "umax v4.4h, v4.4h, v31.4h\n",
            pq2_load_act_asm!(),
            pq2_row_sdot_asm!("p0", "v16"),
            "addv s16, v16.4s\n",
            "sub v16.2s, v16.2s, v7.2s\n",
            "scvtf s16, s16\n",
            "fcvt s30, h30\n",
            "fmul s30, s30, s6\n",
            "fmadd s0, s30, s16, s0\n",
        )
    };
    (nonfused) => {
        concat!(
            "ldr h30, [{p0}], #2\n",
            "shl v31.4h, v30.4h, #1\n",
            "umax v4.4h, v4.4h, v31.4h\n",
            pq2_load_act_asm!(),
            pq2_row_sdot_asm!("p0", "v16"),
            "addv s16, v16.4s\n",
            "sub v16.2s, v16.2s, v7.2s\n",
            "scvtf s16, s16\n",
            "fcvt s30, h30\n",
            "fmul s30, s30, s6\n",
            "fmul s16, s30, s16\n",
            "fadd s0, s0, s16\n",
        )
    };
}

macro_rules! pq2_4rows_block_asm {
    ($fused:ident) => {
        concat!(
            "ldr h30, [{p0}], #2\n",
            "ld1 {{v30.h}}[1], [{p1}], #2\n",
            "ld1 {{v30.h}}[2], [{p2}], #2\n",
            "ld1 {{v30.h}}[3], [{p3}], #2\n",
            "shl v31.4h, v30.4h, #1\n",
            "umax v4.4h, v4.4h, v31.4h\n",
            pq2_load_act_asm!(),
            pq2_quad_sdot_asm!("p0", "p1", "p2", "p3"),
            "fcvtl v30.4s, v30.4h\n",
            "fmul v30.4s, v30.4s, v6.s[0]\n",
            pq2_scale_accum_asm!("v0", "v30", "v16", $fused),
        )
    };
}

macro_rules! pq2_8rows_block_asm {
    ($fused:ident) => {
        concat!(
            pq2_load_act_asm!(),
            pq2_octet_block_asm!(
                "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "v0", "v1", $fused
            ),
        )
    };
}

macro_rules! pq2_16rows_block_asm {
    ($fused:ident) => {
        concat!(
            pq2_load_act_asm!(),
            pq2_octet_block_asm!(
                "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "v0", "v1", $fused
            ),
            pq2_octet_block_asm!(
                "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15", "v2", "v3", $fused
            ),
        )
    };
}

// Reuse the second half of the unrolled loop for an odd leading block.
// For 2n+1 blocks the first subtraction leaves 2n-1, followed by n pairs.
// SUBS / B.HI ends on either 2 - 2 (zero) or 1 - 2 (borrow), so the final
// wrapped counter never drives a load. Every kernel rejects zero on entry.
// UMAXV zeroes the unused bits, leaving the largest shifted half magnitude.
const PQ2_NONFINITE_MAGNITUDE: usize = 0x7c00 << 1;

#[target_feature(enable = "neon,dotprod")]
fn pq2_scaled_1row_asm<const FUSED: bool>(
    row: &[u8],
    activation: &[super::Pq2Activation],
) -> Option<[f32; 1]> {
    use core::arch::aarch64::{vdupq_n_f32, vgetq_lane_f32};
    let block_count = activation.len();
    if block_count == 0 || row.len() != block_count * 34 {
        return None;
    }
    let mut sum0 = vdupq_n_f32(0.0);
    let p0 = row.as_ptr();
    let act = activation.as_ptr();
    let max_magnitude: usize;
    macro_rules! run_1row_asm {
        ($fused:ident) => {
            // SAFETY: Caller verified `row` covers `block_count * 34` bytes and
            // `activation` covers `block_count` `Pq2Activation` elements.
            unsafe {
                core::arch::asm!(
                    "movi v4.2d, #0",
                    "movi v5.16b, #3",
                    "movi v26.16b, #12",
                    "movi v27.16b, #48",
                    "tbnz {cnt}, #0, 2f",
                    "1:",
                    "prfm pldl1keep, [{p0}, #136]",
                    "prfm pldl1keep, [{act}, #272]",
                    "prfm pldl1keep, [{act}, #336]",
                    pq2_1row_block_asm!($fused),
                    "2:",
                    pq2_1row_block_asm!($fused),
                    "subs {cnt}, {cnt}, #2",
                    "b.hi 1b",
                    "umaxv h28, v4.4h",
                    "fmov {cnt:w}, s28",
                    p0 = inout(reg) p0 => _,
                    act = inout(reg) act => _,
                    cnt = inout(reg) block_count => max_magnitude,
                    inout("v0") sum0,
                    out("v4") _,
                    out("v5") _,
                    out("v6") _,
                    out("v7") _,
                    out("v8") _,
                    out("v9") _,
                    out("v10") _,
                    out("v11") _,
                    out("v12") _,
                    out("v13") _,
                    out("v14") _,
                    out("v15") _,
                    out("v16") _,
                    out("v24") _,
                    out("v25") _,
                    out("v26") _,
                    out("v27") _,
                    out("v28") _,
                    out("v29") _,
                    out("v30") _,
                    out("v31") _,
                    options(nostack, readonly),
                );
            }
        };
    }
    if FUSED {
        run_1row_asm!(fused);
    } else {
        run_1row_asm!(nonfused);
    }
    if max_magnitude >= PQ2_NONFINITE_MAGNITUDE {
        return None;
    }
    let out = vgetq_lane_f32::<0>(sum0);
    out.is_finite().then_some([out])
}

// Dropping the sign bit by shifting left preserves unsigned IEEE magnitude
// ordering. Both signs of infinity and every NaN exceed all finite magnitudes.
#[inline]
#[target_feature(enable = "neon")]
fn projection_quads_finite(sums: &[core::arch::aarch64::float32x4_t]) -> bool {
    use core::arch::aarch64::{
        vdupq_n_u32, vmaxq_u32, vmaxvq_u32, vreinterpretq_u32_f32, vshlq_n_u32,
    };
    let mut largest = vdupq_n_u32(0);
    for &sum in sums {
        largest = vmaxq_u32(largest, vshlq_n_u32::<1>(vreinterpretq_u32_f32(sum)));
    }
    vmaxvq_u32(largest) < (f32::INFINITY.to_bits() << 1)
}

#[inline]
#[target_feature(enable = "neon")]
fn finish_sdot_rows<const ROWS: usize>(
    sums: &[core::arch::aarch64::float32x4_t],
) -> Option<[f32; ROWS]> {
    let mut output = [0.0; ROWS];
    let (quads, tail) = output.as_chunks_mut::<4>();
    if !tail.is_empty() || quads.len() != sums.len() || !projection_quads_finite(sums) {
        return None;
    }
    for (dst, &sum) in quads.iter_mut().zip(sums) {
        store_f32x4_neon(sum, dst);
    }
    Some(output)
}

#[target_feature(enable = "neon,dotprod")]
fn pq2_scaled_4rows_asm<const FUSED: bool>(
    rows: [&[u8]; 4],
    activation: &[super::Pq2Activation],
) -> Option<[f32; 4]> {
    use core::arch::aarch64::vdupq_n_f32;
    let block_count = activation.len();
    let expected = block_count.checked_mul(34)?;
    if block_count == 0 || rows.iter().any(|r| r.len() != expected) {
        return None;
    }
    let mut sum0 = vdupq_n_f32(0.0);
    let p0 = rows[0].as_ptr();
    let p1 = rows[1].as_ptr();
    let p2 = rows[2].as_ptr();
    let p3 = rows[3].as_ptr();
    let act = activation.as_ptr();
    let max_magnitude: usize;
    macro_rules! run_4rows_asm {
        ($fused:ident) => {
            // SAFETY: Caller verified every row covers `block_count * 34` bytes and
            // `activation` covers `block_count` `Pq2Activation` elements.
            unsafe {
                core::arch::asm!(
                    "movi v4.2d, #0",
                    "movi v5.16b, #3",
                    "movi v26.16b, #12",
                    "movi v27.16b, #48",
                    "tbnz {cnt}, #0, 2f",
                    "1:",
                    "prfm pldl1keep, [{p0}, #136]",
                    "prfm pldl1keep, [{p1}, #136]",
                    "prfm pldl1keep, [{p2}, #136]",
                    "prfm pldl1keep, [{p3}, #136]",
                    "prfm pldl1keep, [{act}, #272]",
                    "prfm pldl1keep, [{act}, #336]",
                    pq2_4rows_block_asm!($fused),
                    "2:",
                    pq2_4rows_block_asm!($fused),
                    "subs {cnt}, {cnt}, #2",
                    "b.hi 1b",
                    "umaxv h28, v4.4h",
                    "fmov {cnt:w}, s28",
                    p0 = inout(reg) p0 => _,
                    p1 = inout(reg) p1 => _,
                    p2 = inout(reg) p2 => _,
                    p3 = inout(reg) p3 => _,
                    act = inout(reg) act => _,
                    cnt = inout(reg) block_count => max_magnitude,
                    inout("v0") sum0,
                    out("v4") _,
                    out("v5") _,
                    out("v6") _,
                    out("v7") _,
                    out("v8") _,
                    out("v9") _,
                    out("v10") _,
                    out("v11") _,
                    out("v12") _,
                    out("v13") _,
                    out("v14") _,
                    out("v15") _,
                    out("v16") _,
                    out("v17") _,
                    out("v18") _,
                    out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _,
                    out("v25") _,
                    out("v26") _,
                    out("v27") _,
                    out("v28") _,
                    out("v29") _,
                    out("v30") _,
                    out("v31") _,
                    options(nostack, readonly),
                );
            }
        };
    }
    if FUSED {
        run_4rows_asm!(fused);
    } else {
        run_4rows_asm!(nonfused);
    }
    if max_magnitude >= PQ2_NONFINITE_MAGNITUDE {
        return None;
    }
    finish_sdot_rows(&[sum0])
}

#[target_feature(enable = "neon,dotprod")]
fn pq2_scaled_8rows_asm<const FUSED: bool>(
    rows: [&[u8]; 8],
    activation: &[super::Pq2Activation],
) -> Option<[f32; 8]> {
    use core::arch::aarch64::vdupq_n_f32;
    let block_count = activation.len();
    let expected = block_count.checked_mul(34)?;
    if block_count == 0 || rows.iter().any(|r| r.len() != expected) {
        return None;
    }
    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    let p0 = rows[0].as_ptr();
    let p1 = rows[1].as_ptr();
    let p2 = rows[2].as_ptr();
    let p3 = rows[3].as_ptr();
    let p4 = rows[4].as_ptr();
    let p5 = rows[5].as_ptr();
    let p6 = rows[6].as_ptr();
    let p7 = rows[7].as_ptr();
    let act = activation.as_ptr();
    let max_magnitude: usize;
    macro_rules! run_8rows_asm {
        ($fused:ident) => {
            // SAFETY: Caller verified every row covers `block_count * 34` bytes and
            // `activation` covers `block_count` `Pq2Activation` elements.
            unsafe {
                core::arch::asm!(
                    "movi v4.2d, #0",
                    "movi v5.16b, #3",
                    "movi v26.16b, #12",
                    "movi v27.16b, #48",
                    "tbnz {cnt}, #0, 2f",
                    "1:",
                    "prfm pldl1keep, [{p0}, #136]",
                    "prfm pldl1keep, [{p1}, #136]",
                    "prfm pldl1keep, [{p2}, #136]",
                    "prfm pldl1keep, [{p3}, #136]",
                    "prfm pldl1keep, [{p4}, #136]",
                    "prfm pldl1keep, [{p5}, #136]",
                    "prfm pldl1keep, [{p6}, #136]",
                    "prfm pldl1keep, [{p7}, #136]",
                    "prfm pldl1keep, [{act}, #272]",
                    "prfm pldl1keep, [{act}, #336]",
                    pq2_8rows_block_asm!($fused),
                    "2:",
                    pq2_8rows_block_asm!($fused),
                    "subs {cnt}, {cnt}, #2",
                    "b.hi 1b",
                    "umaxv h28, v4.8h",
                    "fmov {cnt:w}, s28",
                    p0 = inout(reg) p0 => _,
                    p1 = inout(reg) p1 => _,
                    p2 = inout(reg) p2 => _,
                    p3 = inout(reg) p3 => _,
                    p4 = inout(reg) p4 => _,
                    p5 = inout(reg) p5 => _,
                    p6 = inout(reg) p6 => _,
                    p7 = inout(reg) p7 => _,
                    act = inout(reg) act => _,
                    cnt = inout(reg) block_count => max_magnitude,
                    inout("v0") sum0,
                    inout("v1") sum1,
                    out("v4") _,
                    out("v5") _,
                    out("v6") _,
                    out("v7") _,
                    out("v8") _,
                    out("v9") _,
                    out("v10") _,
                    out("v11") _,
                    out("v12") _,
                    out("v13") _,
                    out("v14") _,
                    out("v15") _,
                    out("v16") _,
                    out("v17") _,
                    out("v18") _,
                    out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _,
                    out("v25") _,
                    out("v26") _,
                    out("v27") _,
                    out("v28") _,
                    out("v29") _,
                    out("v30") _,
                    out("v31") _,
                    options(nostack, readonly),
                );
            }
        };
    }
    if FUSED {
        run_8rows_asm!(fused);
    } else {
        run_8rows_asm!(nonfused);
    }
    if max_magnitude >= PQ2_NONFINITE_MAGNITUDE {
        return None;
    }
    finish_sdot_rows(&[sum0, sum1])
}

#[expect(
    clippy::too_many_lines,
    reason = "Zero-spill 16-row PQ2 inline-asm decode kernel keeps activation.values in v8..v15 across both octets and 2x K-unroll."
)]
#[target_feature(enable = "neon,dotprod")]
fn pq2_scaled_16rows_asm<const FUSED: bool>(
    rows: [&[u8]; 16],
    activation: &[super::Pq2Activation],
) -> Option<[f32; 16]> {
    use core::arch::aarch64::vdupq_n_f32;
    let block_count = activation.len();
    let expected = block_count.checked_mul(34)?;
    if block_count == 0 || rows.iter().any(|r| r.len() != expected) {
        return None;
    }
    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    let mut sum2 = vdupq_n_f32(0.0);
    let mut sum3 = vdupq_n_f32(0.0);
    let p0 = rows[0].as_ptr();
    let p1 = rows[1].as_ptr();
    let p2 = rows[2].as_ptr();
    let p3 = rows[3].as_ptr();
    let p4 = rows[4].as_ptr();
    let p5 = rows[5].as_ptr();
    let p6 = rows[6].as_ptr();
    let p7 = rows[7].as_ptr();
    let p8 = rows[8].as_ptr();
    let p9 = rows[9].as_ptr();
    let p10 = rows[10].as_ptr();
    let p11 = rows[11].as_ptr();
    let p12 = rows[12].as_ptr();
    let p13 = rows[13].as_ptr();
    let p14 = rows[14].as_ptr();
    let p15 = rows[15].as_ptr();
    let act = activation.as_ptr();
    let max_magnitude: usize;
    macro_rules! run_16rows_asm {
        ($fused:ident) => {
            // SAFETY: Caller verified every row covers `block_count * 34` bytes and
            // `activation` covers `block_count` `Pq2Activation` elements.
            unsafe {
                core::arch::asm!(
                    "movi v4.2d, #0",
                    "movi v5.16b, #3",
                    "movi v26.16b, #12",
                    "movi v27.16b, #48",
                    "tbnz {cnt}, #0, 2f",
                    "1:",
                    "prfm pldl1keep, [{p0}, #136]",
                    "prfm pldl1keep, [{p1}, #136]",
                    "prfm pldl1keep, [{p2}, #136]",
                    "prfm pldl1keep, [{p3}, #136]",
                    "prfm pldl1keep, [{p4}, #136]",
                    "prfm pldl1keep, [{p5}, #136]",
                    "prfm pldl1keep, [{p6}, #136]",
                    "prfm pldl1keep, [{p7}, #136]",
                    "prfm pldl1keep, [{p8}, #136]",
                    "prfm pldl1keep, [{p9}, #136]",
                    "prfm pldl1keep, [{p10}, #136]",
                    "prfm pldl1keep, [{p11}, #136]",
                    "prfm pldl1keep, [{p12}, #136]",
                    "prfm pldl1keep, [{p13}, #136]",
                    "prfm pldl1keep, [{p14}, #136]",
                    "prfm pldl1keep, [{p15}, #136]",
                    "prfm pldl1keep, [{act}, #272]",
                    "prfm pldl1keep, [{act}, #336]",
                    pq2_16rows_block_asm!($fused),
                    "2:",
                    pq2_16rows_block_asm!($fused),
                    "subs {cnt}, {cnt}, #2",
                    "b.hi 1b",
                    "umaxv h28, v4.8h",
                    "fmov {cnt:w}, s28",
                    p0 = inout(reg) p0 => _,
                    p1 = inout(reg) p1 => _,
                    p2 = inout(reg) p2 => _,
                    p3 = inout(reg) p3 => _,
                    p4 = inout(reg) p4 => _,
                    p5 = inout(reg) p5 => _,
                    p6 = inout(reg) p6 => _,
                    p7 = inout(reg) p7 => _,
                    p8 = inout(reg) p8 => _,
                    p9 = inout(reg) p9 => _,
                    p10 = inout(reg) p10 => _,
                    p11 = inout(reg) p11 => _,
                    p12 = inout(reg) p12 => _,
                    p13 = inout(reg) p13 => _,
                    p14 = inout(reg) p14 => _,
                    p15 = inout(reg) p15 => _,
                    act = inout(reg) act => _,
                    cnt = inout(reg) block_count => max_magnitude,
                    inout("v0") sum0,
                    inout("v1") sum1,
                    inout("v2") sum2,
                    inout("v3") sum3,
                    out("v4") _,
                    out("v5") _,
                    out("v6") _,
                    out("v7") _,
                    out("v8") _,
                    out("v9") _,
                    out("v10") _,
                    out("v11") _,
                    out("v12") _,
                    out("v13") _,
                    out("v14") _,
                    out("v15") _,
                    out("v16") _,
                    out("v17") _,
                    out("v18") _,
                    out("v19") _,
                    out("v20") _,
                    out("v21") _,
                    out("v22") _,
                    out("v23") _,
                    out("v24") _,
                    out("v25") _,
                    out("v26") _,
                    out("v27") _,
                    out("v28") _,
                    out("v29") _,
                    out("v30") _,
                    out("v31") _,
                    options(nostack, readonly),
                );
            }
        };
    }
    if FUSED {
        run_16rows_asm!(fused);
    } else {
        run_16rows_asm!(nonfused);
    }
    if max_magnitude >= PQ2_NONFINITE_MAGNITUDE {
        return None;
    }
    finish_sdot_rows(&[sum0, sum1, sum2, sum3])
}

macro_rules! pq2_masked_quad_sve_asm {
    ($a:literal, $b:literal, $c:literal, $d:literal, $mask:literal, $act:literal) => {
        concat!(
            "and z2.d, ",
            $a,
            ".d, ",
            $mask,
            ".d\n",
            "and z3.d, ",
            $b,
            ".d, ",
            $mask,
            ".d\n",
            "and z31.d, ",
            $c,
            ".d, ",
            $mask,
            ".d\n",
            "sdot v16.4s, v2.16b, ",
            $act,
            ".16b\n",
            "sdot v17.4s, v3.16b, ",
            $act,
            ".16b\n",
            "sdot v18.4s, v31.16b, ",
            $act,
            ".16b\n",
            "and z2.d, ",
            $d,
            ".d, ",
            $mask,
            ".d\n",
            "sdot v19.4s, v2.16b, ",
            $act,
            ".16b\n",
        )
    };
}

macro_rules! pq2_quad_sdot_sve_asm {
    ($p0:literal, $p1:literal, $p2:literal, $p3:literal) => {
        concat!(
            "ldp q20, q21, [{",
            $p0,
            "}], #32\n",
            "ldp q22, q23, [{",
            $p1,
            "}], #32\n",
            "ldp q24, q25, [{",
            $p2,
            "}], #32\n",
            "ldp q28, q29, [{",
            $p3,
            "}], #32\n",
            "movi v16.2d, #0\n",
            "movi v17.2d, #0\n",
            "movi v18.2d, #0\n",
            "movi v19.2d, #0\n",
            pq2_masked_quad_sve_asm!("z20", "z22", "z24", "z28", "z27", "v10"),
            pq2_masked_quad_sve_asm!("z21", "z23", "z25", "z29", "z27", "v14"),
            "sshr v16.4s, v16.4s, #2\n",
            "sshr v17.4s, v17.4s, #2\n",
            "sshr v18.4s, v18.4s, #2\n",
            "sshr v19.4s, v19.4s, #2\n",
            pq2_masked_quad_sve_asm!("z20", "z22", "z24", "z28", "z26", "v9"),
            pq2_masked_quad_sve_asm!("z21", "z23", "z25", "z29", "z26", "v13"),
            "sshr v16.4s, v16.4s, #2\n",
            "sshr v17.4s, v17.4s, #2\n",
            "sshr v18.4s, v18.4s, #2\n",
            "sshr v19.4s, v19.4s, #2\n",
            pq2_masked_quad_sve_asm!("z20", "z22", "z24", "z28", "z5", "v8"),
            pq2_masked_quad_sve_asm!("z21", "z23", "z25", "z29", "z5", "v12"),
            "lsr z20.b, p0/m, z20.b, #6\n",
            "lsr z22.b, p0/m, z22.b, #6\n",
            "lsr z24.b, p0/m, z24.b, #6\n",
            "lsr z28.b, p0/m, z28.b, #6\n",
            "sdot v16.4s, v20.16b, v11.16b\n",
            "sdot v17.4s, v22.16b, v11.16b\n",
            "sdot v18.4s, v24.16b, v11.16b\n",
            "sdot v19.4s, v28.16b, v11.16b\n",
            "lsr z21.b, p0/m, z21.b, #6\n",
            "lsr z23.b, p0/m, z23.b, #6\n",
            "lsr z25.b, p0/m, z25.b, #6\n",
            "lsr z29.b, p0/m, z29.b, #6\n",
            "sdot v16.4s, v21.16b, v15.16b\n",
            "sdot v17.4s, v23.16b, v15.16b\n",
            "sdot v18.4s, v25.16b, v15.16b\n",
            "sdot v19.4s, v29.16b, v15.16b\n",
            "addp v16.4s, v16.4s, v17.4s\n",
            "addp v18.4s, v18.4s, v19.4s\n",
            "addp v16.4s, v16.4s, v18.4s\n",
            "sub v16.4s, v16.4s, v7.4s\n",
            "scvtf v16.4s, v16.4s\n",
        )
    };
}

macro_rules! pq2_8rows_block_sve_asm {
    ($fused:ident) => {
        concat!(
            pq2_load_act_asm!(),
            load_scale_octet_asm!("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"),
            "umax v4.8h, v4.8h, v31.8h\n",
            pq2_quad_sdot_sve_asm!("p0", "p1", "p2", "p3"),
            "fcvtl v31.4s, v30.4h\n",
            "fmul v31.4s, v31.4s, v6.s[0]\n",
            pq2_scale_accum_asm!("v0", "v31", "v16", $fused),
            pq2_quad_sdot_sve_asm!("p4", "p5", "p6", "p7"),
            "fcvtl2 v30.4s, v30.8h\n",
            "fmul v30.4s, v30.4s, v6.s[0]\n",
            pq2_scale_accum_asm!("v1", "v30", "v16", $fused),
        )
    };
}

/// Caller must guarantee `has_sve()` and `dotprod`, `block_count > 0`, every
/// `row_ptrs[r]` covers `block_count * 34` readable bytes, and `act_ptr` covers
/// `block_count` `Pq2Activation` elements.
#[expect(
    clippy::too_many_lines,
    reason = "Non-streaming SVE+NEON 8-row PQ2 asm kernel breaks the single-register mask bottleneck using z2/z3/z31."
)]
#[target_feature(enable = "neon,dotprod")]
unsafe fn pq2_packed_8rows_sve<const FUSED: bool>(
    row_ptrs: [*const u8; 8],
    act_ptr: *const super::Pq2Activation,
    block_count: usize,
    sums: &mut [core::arch::aarch64::float32x4_t; 2],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let mut acc0 = sums[0];
    let mut acc1 = sums[1];
    let p0 = row_ptrs[0];
    let p1 = row_ptrs[1];
    let p2 = row_ptrs[2];
    let p3 = row_ptrs[3];
    let p4 = row_ptrs[4];
    let p5 = row_ptrs[5];
    let p6 = row_ptrs[6];
    let p7 = row_ptrs[7];
    let act = act_ptr;
    let max_magnitude: usize;
    macro_rules! run_8rows_sve {
        ($fused:ident) => {
            // SAFETY: Caller verified non-streaming SVE + dotprod, `block_count > 0`,
            // every row covers `block_count * 34` bytes, and `act_ptr` covers `block_count`
            // `Pq2Activation` elements. All clobbered registers including `v2`/`v3` and `p0`
            // are declared in operands.
            unsafe {
                core::arch::asm!(
                    ".arch_extension sve",
                    "mov {t0}, #16",
                    "whilelt p0.b, xzr, {t0}",
                    "movi v4.2d, #0",
                    "movi v5.16b, #3",
                    "movi v26.16b, #12",
                    "movi v27.16b, #48",
                    "tbnz {cnt}, #0, 2f",
                    "1:",
                    "prfm pldl1keep, [{p0}, #136]",
                    "prfm pldl1keep, [{p1}, #136]",
                    "prfm pldl1keep, [{p2}, #136]",
                    "prfm pldl1keep, [{p3}, #136]",
                    "prfm pldl1keep, [{p4}, #136]",
                    "prfm pldl1keep, [{p5}, #136]",
                    "prfm pldl1keep, [{p6}, #136]",
                    "prfm pldl1keep, [{p7}, #136]",
                    "prfm pldl1keep, [{act}, #272]",
                    "prfm pldl1keep, [{act}, #336]",
                    pq2_8rows_block_sve_asm!($fused),
                    "2:",
                    pq2_8rows_block_sve_asm!($fused),
                    "subs {cnt}, {cnt}, #2",
                    "b.hi 1b",
                    "umaxv h28, v4.8h",
                    "fmov {cnt:w}, s28",
                    p0 = inout(reg) p0 => _,
                    p1 = inout(reg) p1 => _,
                    p2 = inout(reg) p2 => _,
                    p3 = inout(reg) p3 => _,
                    p4 = inout(reg) p4 => _,
                    p5 = inout(reg) p5 => _,
                    p6 = inout(reg) p6 => _,
                    p7 = inout(reg) p7 => _,
                    act = inout(reg) act => _,
                    cnt = inout(reg) block_count => max_magnitude,
                    t0 = out(reg) _,
                    inout("v0") acc0,
                    inout("v1") acc1,
                    out("v2") _,
                    out("v3") _,
                    out("v4") _,
                    out("v5") _,
                    out("v6") _,
                    out("v7") _,
                    out("v8") _,
                    out("v9") _,
                    out("v10") _,
                    out("v11") _,
                    out("v12") _,
                    out("v13") _,
                    out("v14") _,
                    out("v15") _,
                    out("v16") _,
                    out("v17") _,
                    out("v18") _,
                    out("v19") _,
                    out("v20") _,
                    out("v21") _,
                    out("v22") _,
                    out("v23") _,
                    out("v24") _,
                    out("v25") _,
                    out("v26") _,
                    out("v27") _,
                    out("v28") _,
                    out("v29") _,
                    out("v30") _,
                    out("v31") _,
                    out("p0") _,
                    options(nostack, readonly),
                );
            }
        };
    }
    if FUSED {
        run_8rows_sve!(fused);
    } else {
        run_8rows_sve!(nonfused);
    }
    if max_magnitude >= PQ2_NONFINITE_MAGNITUDE {
        return false;
    }
    sums[0] = acc0;
    sums[1] = acc1;
    true
}

/// Caller must guarantee `has_sve()` and `dotprod`.
#[target_feature(enable = "neon,dotprod")]
unsafe fn pq2_scaled_8rows_sve<const FUSED: bool>(
    rows: [&[u8]; 8],
    activation: &[super::Pq2Activation],
) -> Option<[f32; 8]> {
    use core::arch::aarch64::vdupq_n_f32;
    let block_count = activation.len();
    let expected = block_count.checked_mul(34)?;
    if block_count == 0 || rows.iter().any(|r| r.len() != expected) {
        return None;
    }
    let mut sums = [vdupq_n_f32(0.0); 2];
    let ptrs: [*const u8; 8] = std::array::from_fn(|r| rows[r].as_ptr());
    // SAFETY: Caller verified `has_sve()` and `dotprod`; extents were checked above.
    let ok =
        unsafe { pq2_packed_8rows_sve::<FUSED>(ptrs, activation.as_ptr(), block_count, &mut sums) };
    if !ok {
        return None;
    }
    finish_sdot_rows(&sums)
}

/// Caller must guarantee `has_sve()` and `dotprod`.
#[target_feature(enable = "neon,dotprod")]
unsafe fn pq2_scaled_16rows_sve<const FUSED: bool>(
    rows: [&[u8]; 16],
    activation: &[super::Pq2Activation],
) -> Option<[f32; 16]> {
    use core::arch::aarch64::vdupq_n_f32;
    const K_TILE: usize = 16;
    let block_count = activation.len();
    let expected = block_count.checked_mul(34)?;
    if block_count == 0 || rows.iter().any(|r| r.len() != expected) {
        return None;
    }
    let row_ptrs: [*const u8; 16] = std::array::from_fn(|r| rows[r].as_ptr());
    let act_ptr = activation.as_ptr();
    let mut sums_lo = [vdupq_n_f32(0.0); 2];
    let mut sums_hi = [vdupq_n_f32(0.0); 2];
    for k_base in (0..block_count).step_by(K_TILE) {
        let tile_len = (block_count - k_base).min(K_TILE);
        // SAFETY: `k_base < block_count` and `activation` covers `block_count` blocks.
        let tile_act = unsafe { act_ptr.add(k_base) };
        let row_byte_off = k_base * 34;
        for half in 0..2 {
            let rbase = half * 8;
            if half == 0 {
                for &next_row in &row_ptrs[8..] {
                    // SAFETY: `row_byte_off < block_count * 34` and every row covers `block_count * 34` bytes.
                    let next_ptr = unsafe { next_row.add(row_byte_off) };
                    prefetch_l1(next_ptr);
                }
            }
            let ptrs8: [*const u8; 8] = std::array::from_fn(|r| {
                // SAFETY: `row_byte_off < block_count * 34` and every row covers `block_count * 34` bytes.
                unsafe { row_ptrs[rbase + r].add(row_byte_off) }
            });
            let half_sums = if half == 0 {
                &mut sums_lo
            } else {
                &mut sums_hi
            };
            // SAFETY: Caller verified `has_sve()` and `dotprod`; `ptrs8` and `tile_act`
            // remain valid for `tile_len` blocks.
            let ok = unsafe { pq2_packed_8rows_sve::<FUSED>(ptrs8, tile_act, tile_len, half_sums) };
            if !ok {
                return None;
            }
        }
    }
    finish_sdot_rows(&[sums_lo[0], sums_lo[1], sums_hi[0], sums_hi[1]])
}

/// The caller checked activation scales. Each selected kernel checks its row extents.
/// Caller must ensure `use_sve` is true only when `has_sve()` holds.
#[target_feature(enable = "neon,dotprod")]
unsafe fn pq2_scaled_rows_with_sve<const ROWS: usize, const FUSED: bool>(
    rows: [&[u8]; ROWS],
    activation: &[super::Pq2Activation],
    use_sve: bool,
) -> Option<[f32; ROWS]> {
    match ROWS {
        1 => {
            let r1: [&[u8]; 1] = rows.as_slice().try_into().ok()?;
            let res = pq2_scaled_1row_asm::<FUSED>(r1[0], activation)?;
            res.as_slice().try_into().ok()
        }
        4 => {
            let r4: [&[u8]; 4] = rows.as_slice().try_into().ok()?;
            let res = pq2_scaled_4rows_asm::<FUSED>(r4, activation)?;
            res.as_slice().try_into().ok()
        }
        8 => {
            let r8: [&[u8]; 8] = rows.as_slice().try_into().ok()?;
            let res = if use_sve {
                // SAFETY: Caller guarantees `use_sve` implies `has_sve()` alongside `dotprod`.
                unsafe { pq2_scaled_8rows_sve::<FUSED>(r8, activation)? }
            } else {
                pq2_scaled_8rows_asm::<FUSED>(r8, activation)?
            };
            res.as_slice().try_into().ok()
        }
        16 => {
            let r16: [&[u8]; 16] = rows.as_slice().try_into().ok()?;
            let res = if use_sve {
                // SAFETY: Caller guarantees `use_sve` implies `has_sve()` alongside `dotprod`.
                unsafe { pq2_scaled_16rows_sve::<FUSED>(r16, activation)? }
            } else {
                pq2_scaled_16rows_asm::<FUSED>(r16, activation)?
            };
            res.as_slice().try_into().ok()
        }
        _ => None,
    }
}

#[inline]
pub(super) fn pq2_detected_scaled_rows<const ROWS: usize, const FUSED: bool>(
    _detected: super::Pq2Dotprod,
    rows: [&[u8]; ROWS],
    activation: &[super::Pq2Activation],
) -> Option<[f32; ROWS]> {
    let use_sve = has_sve();
    // SAFETY: the unforgeable capability establishes CPU/OS `SDOT` eligibility;
    // `use_sve` comes directly from `has_sve()`; the selected kernel checks its
    // full row extents before entering assembly.
    unsafe { pq2_scaled_rows_with_sve::<ROWS, FUSED>(rows, activation, use_sve) }
}

#[inline]
pub(super) fn pq2_detected_dot(
    _detected: super::Pq2Dotprod,
    packed: &[u8; 32],
    planes: &[i8; 128],
    activation_sum: i32,
) -> i32 {
    // SAFETY: The unforgeable capability was constructed only after CPU/OS
    // `dotprod` detection. Array references provide every required input byte.
    unsafe { dot_pq2_consumption_dotprod(packed, planes, activation_sum) }
}

#[inline]
pub(super) fn pq2_detected_dot_four(
    _detected: super::Pq2Dotprod,
    packed: [&[u8; 32]; 4],
    planes: &[i8; 128],
    activation_sum: i32,
) -> [i32; 4] {
    // SAFETY: The unforgeable capability retains verified CPU/OS `dotprod`
    // eligibility, and all inputs are valid fixed-size array references.
    unsafe { dot_pq2_four_consumption_dotprod(packed, planes, activation_sum) }
}

#[inline]
pub(super) fn pq2_detected_dot_eight(
    _detected: super::Pq2Dotprod,
    packed: [&[u8; 32]; 8],
    planes: &[i8; 128],
    activation_sum: i32,
) -> [i32; 8] {
    // SAFETY: The unforgeable capability retains verified CPU/OS `dotprod`
    // eligibility, and all inputs are valid fixed-size array references.
    unsafe { dot_pq2_eight_consumption_dotprod(packed, planes, activation_sum) }
}

#[inline]
pub(super) fn dot_pq2_eight_consumption_precomputed(
    packed: [&[u8; 32]; 8],
    planes: &[i8; 128],
    activation_sum: i32,
) -> Option<[i32; 8]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_pq2_eight_consumption_dotprod(packed, planes, activation_sum) })
}

#[inline]
pub(super) fn dot_pq2_four_consumption(
    packed: [&[u8; 32]; 4],
    planes: &[i8; 128],
) -> Option<[i32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: Baseline NEON is mandatory on `aarch64`.
    let activation_sum = unsafe { sum_s8_128_neon(planes) };
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_pq2_four_consumption_dotprod(packed, planes, activation_sum) })
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn smmla_s32(mut acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: The caller ensures `i8mm` is supported; `smmla` is a pure register-to-register instruction.
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

#[target_feature(enable = "neon,i8mm")]
fn smmla_dot32_2x2_i8mm(
    r0: &[i8; 32],
    r1: &[i8; 32],
    c0: &[i8; 32],
    c1: &[i8; 32],
) -> [[i32; 2]; 2] {
    let r0_halves = r0.as_chunks::<16>().0;
    let r1_halves = r1.as_chunks::<16>().0;
    let c0_halves = c0.as_chunks::<16>().0;
    let c1_halves = c1.as_chunks::<16>().0;

    let mut acc = vdupq_n_s32(0);
    for half in 0..2 {
        let w0 = load_s8x16(&r0_halves[half]);
        let w1 = load_s8x16(&r1_halves[half]);
        let a0 = load_s8x16(&c0_halves[half]);
        let a1 = load_s8x16(&c1_halves[half]);

        let w_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
        let a_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
        acc = smmla_s32(acc, w_lo, a_lo);

        let w_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
        let a_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
        acc = smmla_s32(acc, w_hi, a_hi);
    }
    let mut flat = [0_i32; 4];
    store_s32x4(acc, &mut flat);
    [[flat[0], flat[1]], [flat[2], flat[3]]]
}

#[target_feature(enable = "neon,dotprod")]
fn dot_q8_0_block_dotprod(weights: &[u8; 32], activations: &[i8; 32]) -> i32 {
    let w_halves = weights.as_chunks::<16>().0;
    let a_halves = activations.as_chunks::<16>().0;
    let w0 = vreinterpretq_s8_u8(load_u8x16(&w_halves[0]));
    let w1 = vreinterpretq_s8_u8(load_u8x16(&w_halves[1]));
    let acc = sdot32_vec(w0, w1, load_s8x16(&a_halves[0]), load_s8x16(&a_halves[1]));
    vaddvq_s32(acc)
}

#[inline]
pub(super) fn dot_q8_0_block(weights: &[u8; 32], activations: &[i8; 32]) -> Option<i32> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_q8_0_block_dotprod(weights, activations) })
}

#[target_feature(enable = "neon,i8mm")]
fn smmla_q8_0_2x2_i8mm(
    r0: &[u8; 32],
    r1: &[u8; 32],
    c0: &[i8; 32],
    c1: &[i8; 32],
) -> [[i32; 2]; 2] {
    let r0_halves = r0.as_chunks::<16>().0;
    let r1_halves = r1.as_chunks::<16>().0;
    let c0_halves = c0.as_chunks::<16>().0;
    let c1_halves = c1.as_chunks::<16>().0;

    let mut acc = vdupq_n_s32(0);
    for half in 0..2 {
        let w0 = vreinterpretq_s8_u8(load_u8x16(&r0_halves[half]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&r1_halves[half]));
        let a0 = load_s8x16(&c0_halves[half]);
        let a1 = load_s8x16(&c1_halves[half]);

        let w_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
        let a_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
        acc = smmla_s32(acc, w_lo, a_lo);

        let w_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
        let a_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
        acc = smmla_s32(acc, w_hi, a_hi);
    }
    let mut flat = [0_i32; 4];
    store_s32x4(acc, &mut flat);
    [[flat[0], flat[1]], [flat[2], flat[3]]]
}

#[inline]
pub(super) fn smmla_q8_0_2x2(
    r0: &[u8; 32],
    r1: &[u8; 32],
    c0: &[i8; 32],
    c1: &[i8; 32],
) -> Option<[[i32; 2]; 2]> {
    if !has_i8mm() {
        return None;
    }
    // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
    Some(unsafe { smmla_q8_0_2x2_i8mm(r0, r1, c0, c1) })
}

#[target_feature(enable = "neon,i8mm")]
fn smmla_q8_0_4x2_i8mm(rows: [&[u8; 32]; 4], cols: [&[i8; 32]; 2]) -> [[i32; 2]; 4] {
    let r_halves = rows.map(|r| r.as_chunks::<16>().0);
    let c0_halves = cols[0].as_chunks::<16>().0;
    let c1_halves = cols[1].as_chunks::<16>().0;

    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    for half in 0..2 {
        let a0 = load_s8x16(&c0_halves[half]);
        let a1 = load_s8x16(&c1_halves[half]);
        let a_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
        let a_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));

        let w0 = vreinterpretq_s8_u8(load_u8x16(&r_halves[0][half]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&r_halves[1][half]));
        let w2 = vreinterpretq_s8_u8(load_u8x16(&r_halves[2][half]));
        let w3 = vreinterpretq_s8_u8(load_u8x16(&r_halves[3][half]));

        let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
        let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
        let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
        let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));

        acc0 = smmla_s32(smmla_s32(acc0, w01_lo, a_lo), w01_hi, a_hi);
        acc1 = smmla_s32(smmla_s32(acc1, w23_lo, a_lo), w23_hi, a_hi);
    }
    let mut q0 = [0_i32; 4];
    let mut q1 = [0_i32; 4];
    store_s32x4(acc0, &mut q0);
    store_s32x4(acc1, &mut q1);
    [
        [q0[0], q0[1]],
        [q0[2], q0[3]],
        [q1[0], q1[1]],
        [q1[2], q1[3]],
    ]
}

#[target_feature(enable = "neon,dotprod")]
fn smmla_q8_0_4x2_dotprod(rows: [&[u8; 32]; 4], cols: [&[i8; 32]; 2]) -> [[i32; 2]; 4] {
    let c0_halves = cols[0].as_chunks::<16>().0;
    let c1_halves = cols[1].as_chunks::<16>().0;
    let a00 = load_s8x16(&c0_halves[0]);
    let a01 = load_s8x16(&c0_halves[1]);
    let a10 = load_s8x16(&c1_halves[0]);
    let a11 = load_s8x16(&c1_halves[1]);
    let mut out = [[0_i32; 2]; 4];
    for (r, row) in rows.into_iter().enumerate() {
        let w_halves = row.as_chunks::<16>().0;
        let w0 = vreinterpretq_s8_u8(load_u8x16(&w_halves[0]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&w_halves[1]));
        out[r] = [
            vaddvq_s32(sdot32_vec(w0, w1, a00, a01)),
            vaddvq_s32(sdot32_vec(w0, w1, a10, a11)),
        ];
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
fn smmla_q8_0_4x4_i8mm(rows: [&[u8; 32]; 4], cols: [&[i8; 32]; 4]) -> [[i32; 4]; 4] {
    let r_halves = rows.map(|r| r.as_chunks::<16>().0);
    let c_halves = cols.map(|c| c.as_chunks::<16>().0);

    let mut acc00 = vdupq_n_s32(0);
    let mut acc01 = vdupq_n_s32(0);
    let mut acc10 = vdupq_n_s32(0);
    let mut acc11 = vdupq_n_s32(0);
    for half in 0..2 {
        let a0 = load_s8x16(&c_halves[0][half]);
        let a1 = load_s8x16(&c_halves[1][half]);
        let a2 = load_s8x16(&c_halves[2][half]);
        let a3 = load_s8x16(&c_halves[3][half]);
        let a01_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
        let a01_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
        let a23_lo = vcombine_s8(vget_low_s8(a2), vget_low_s8(a3));
        let a23_hi = vcombine_s8(vget_high_s8(a2), vget_high_s8(a3));

        let w0 = vreinterpretq_s8_u8(load_u8x16(&r_halves[0][half]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&r_halves[1][half]));
        let w2 = vreinterpretq_s8_u8(load_u8x16(&r_halves[2][half]));
        let w3 = vreinterpretq_s8_u8(load_u8x16(&r_halves[3][half]));
        let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
        let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
        let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
        let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));

        acc00 = smmla_s32(smmla_s32(acc00, w01_lo, a01_lo), w01_hi, a01_hi);
        acc01 = smmla_s32(smmla_s32(acc01, w01_lo, a23_lo), w01_hi, a23_hi);
        acc10 = smmla_s32(smmla_s32(acc10, w23_lo, a01_lo), w23_hi, a01_hi);
        acc11 = smmla_s32(smmla_s32(acc11, w23_lo, a23_lo), w23_hi, a23_hi);
    }
    let mut out = [[0_i32; 4]; 4];
    store_s32x4(
        vcombine_s32(vget_low_s32(acc00), vget_low_s32(acc01)),
        &mut out[0],
    );
    store_s32x4(
        vcombine_s32(vget_high_s32(acc00), vget_high_s32(acc01)),
        &mut out[1],
    );
    store_s32x4(
        vcombine_s32(vget_low_s32(acc10), vget_low_s32(acc11)),
        &mut out[2],
    );
    store_s32x4(
        vcombine_s32(vget_high_s32(acc10), vget_high_s32(acc11)),
        &mut out[3],
    );
    out
}

#[target_feature(enable = "neon,dotprod")]
fn smmla_q8_0_4x4_dotprod(rows: [&[u8; 32]; 4], cols: [&[i8; 32]; 4]) -> [[i32; 4]; 4] {
    let acts: [(int8x16_t, int8x16_t); 4] = cols.map(|col| {
        let halves = col.as_chunks::<16>().0;
        (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
    });
    let mut out = [[0_i32; 4]; 4];
    for (r, row) in rows.into_iter().enumerate() {
        let w_halves = row.as_chunks::<16>().0;
        let w0 = vreinterpretq_s8_u8(load_u8x16(&w_halves[0]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&w_halves[1]));
        let l0 = sdot32_vec(w0, w1, acts[0].0, acts[0].1);
        let l1 = sdot32_vec(w0, w1, acts[1].0, acts[1].1);
        let l2 = sdot32_vec(w0, w1, acts[2].0, acts[2].1);
        let l3 = sdot32_vec(w0, w1, acts[3].0, acts[3].1);
        store_s32x4(reduce4_s32x4_addp(l0, l1, l2, l3), &mut out[r]);
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
fn smmla_q8_0_8x2_i8mm(rows: [&[u8; 32]; 8], cols: [&[i8; 32]; 2]) -> [[i32; 2]; 8] {
    let r_halves = rows.map(|r| r.as_chunks::<16>().0);
    let c0_halves = cols[0].as_chunks::<16>().0;
    let c1_halves = cols[1].as_chunks::<16>().0;

    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut acc3 = vdupq_n_s32(0);
    for half in 0..2 {
        let a0 = load_s8x16(&c0_halves[half]);
        let a1 = load_s8x16(&c1_halves[half]);
        let a_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
        let a_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));

        let w0 = vreinterpretq_s8_u8(load_u8x16(&r_halves[0][half]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&r_halves[1][half]));
        let w2 = vreinterpretq_s8_u8(load_u8x16(&r_halves[2][half]));
        let w3 = vreinterpretq_s8_u8(load_u8x16(&r_halves[3][half]));
        let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
        let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
        let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
        let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));

        acc0 = smmla_s32(smmla_s32(acc0, w01_lo, a_lo), w01_hi, a_hi);
        acc1 = smmla_s32(smmla_s32(acc1, w23_lo, a_lo), w23_hi, a_hi);

        let w4 = vreinterpretq_s8_u8(load_u8x16(&r_halves[4][half]));
        let w5 = vreinterpretq_s8_u8(load_u8x16(&r_halves[5][half]));
        let w6 = vreinterpretq_s8_u8(load_u8x16(&r_halves[6][half]));
        let w7 = vreinterpretq_s8_u8(load_u8x16(&r_halves[7][half]));
        let w45_lo = vcombine_s8(vget_low_s8(w4), vget_low_s8(w5));
        let w45_hi = vcombine_s8(vget_high_s8(w4), vget_high_s8(w5));
        let w67_lo = vcombine_s8(vget_low_s8(w6), vget_low_s8(w7));
        let w67_hi = vcombine_s8(vget_high_s8(w6), vget_high_s8(w7));

        acc2 = smmla_s32(smmla_s32(acc2, w45_lo, a_lo), w45_hi, a_hi);
        acc3 = smmla_s32(smmla_s32(acc3, w67_lo, a_lo), w67_hi, a_hi);
    }
    let mut q0 = [0_i32; 4];
    let mut q1 = [0_i32; 4];
    let mut q2 = [0_i32; 4];
    let mut q3 = [0_i32; 4];
    store_s32x4(acc0, &mut q0);
    store_s32x4(acc1, &mut q1);
    store_s32x4(acc2, &mut q2);
    store_s32x4(acc3, &mut q3);
    [
        [q0[0], q0[1]],
        [q0[2], q0[3]],
        [q1[0], q1[1]],
        [q1[2], q1[3]],
        [q2[0], q2[1]],
        [q2[2], q2[3]],
        [q3[0], q3[1]],
        [q3[2], q3[3]],
    ]
}

#[target_feature(enable = "neon,dotprod")]
fn smmla_q8_0_8x2_dotprod(rows: [&[u8; 32]; 8], cols: [&[i8; 32]; 2]) -> [[i32; 2]; 8] {
    let c0_halves = cols[0].as_chunks::<16>().0;
    let c1_halves = cols[1].as_chunks::<16>().0;
    let a00 = load_s8x16(&c0_halves[0]);
    let a01 = load_s8x16(&c0_halves[1]);
    let a10 = load_s8x16(&c1_halves[0]);
    let a11 = load_s8x16(&c1_halves[1]);
    let mut out = [[0_i32; 2]; 8];
    for (r, row) in rows.into_iter().enumerate() {
        let w_halves = row.as_chunks::<16>().0;
        let w0 = vreinterpretq_s8_u8(load_u8x16(&w_halves[0]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&w_halves[1]));
        out[r] = [
            vaddvq_s32(sdot32_vec(w0, w1, a00, a01)),
            vaddvq_s32(sdot32_vec(w0, w1, a10, a11)),
        ];
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
fn smmla_q8_0_8x4_i8mm(rows: [&[u8; 32]; 8], cols: [&[i8; 32]; 4]) -> [[i32; 4]; 8] {
    let r_halves = rows.map(|r| r.as_chunks::<16>().0);
    let c_halves = cols.map(|c| c.as_chunks::<16>().0);

    let mut acc00 = vdupq_n_s32(0);
    let mut acc01 = vdupq_n_s32(0);
    let mut acc10 = vdupq_n_s32(0);
    let mut acc11 = vdupq_n_s32(0);
    let mut acc20 = vdupq_n_s32(0);
    let mut acc21 = vdupq_n_s32(0);
    let mut acc30 = vdupq_n_s32(0);
    let mut acc31 = vdupq_n_s32(0);
    for half in 0..2 {
        let a0 = load_s8x16(&c_halves[0][half]);
        let a1 = load_s8x16(&c_halves[1][half]);
        let a2 = load_s8x16(&c_halves[2][half]);
        let a3 = load_s8x16(&c_halves[3][half]);
        let a01_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
        let a01_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
        let a23_lo = vcombine_s8(vget_low_s8(a2), vget_low_s8(a3));
        let a23_hi = vcombine_s8(vget_high_s8(a2), vget_high_s8(a3));

        let w0 = vreinterpretq_s8_u8(load_u8x16(&r_halves[0][half]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&r_halves[1][half]));
        let w2 = vreinterpretq_s8_u8(load_u8x16(&r_halves[2][half]));
        let w3 = vreinterpretq_s8_u8(load_u8x16(&r_halves[3][half]));
        let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
        let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
        let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
        let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));

        acc00 = smmla_s32(smmla_s32(acc00, w01_lo, a01_lo), w01_hi, a01_hi);
        acc01 = smmla_s32(smmla_s32(acc01, w01_lo, a23_lo), w01_hi, a23_hi);
        acc10 = smmla_s32(smmla_s32(acc10, w23_lo, a01_lo), w23_hi, a01_hi);
        acc11 = smmla_s32(smmla_s32(acc11, w23_lo, a23_lo), w23_hi, a23_hi);

        let w4 = vreinterpretq_s8_u8(load_u8x16(&r_halves[4][half]));
        let w5 = vreinterpretq_s8_u8(load_u8x16(&r_halves[5][half]));
        let w6 = vreinterpretq_s8_u8(load_u8x16(&r_halves[6][half]));
        let w7 = vreinterpretq_s8_u8(load_u8x16(&r_halves[7][half]));
        let w45_lo = vcombine_s8(vget_low_s8(w4), vget_low_s8(w5));
        let w45_hi = vcombine_s8(vget_high_s8(w4), vget_high_s8(w5));
        let w67_lo = vcombine_s8(vget_low_s8(w6), vget_low_s8(w7));
        let w67_hi = vcombine_s8(vget_high_s8(w6), vget_high_s8(w7));

        acc20 = smmla_s32(smmla_s32(acc20, w45_lo, a01_lo), w45_hi, a01_hi);
        acc21 = smmla_s32(smmla_s32(acc21, w45_lo, a23_lo), w45_hi, a23_hi);
        acc30 = smmla_s32(smmla_s32(acc30, w67_lo, a01_lo), w67_hi, a01_hi);
        acc31 = smmla_s32(smmla_s32(acc31, w67_lo, a23_lo), w67_hi, a23_hi);
    }
    let mut out = [[0_i32; 4]; 8];
    for (pair_idx, (acc_lo, acc_hi)) in [
        (acc00, acc01),
        (acc10, acc11),
        (acc20, acc21),
        (acc30, acc31),
    ]
    .into_iter()
    .enumerate()
    {
        let r0 = pair_idx * 2;
        store_s32x4(
            vcombine_s32(vget_low_s32(acc_lo), vget_low_s32(acc_hi)),
            &mut out[r0],
        );
        store_s32x4(
            vcombine_s32(vget_high_s32(acc_lo), vget_high_s32(acc_hi)),
            &mut out[r0 + 1],
        );
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn smmla_q8_0_8x4_dotprod(rows: [&[u8; 32]; 8], cols: [&[i8; 32]; 4]) -> [[i32; 4]; 8] {
    let acts: [(int8x16_t, int8x16_t); 4] = cols.map(|col| {
        let halves = col.as_chunks::<16>().0;
        (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
    });
    let mut out = [[0_i32; 4]; 8];
    for (r, row) in rows.into_iter().enumerate() {
        let w_halves = row.as_chunks::<16>().0;
        let w0 = vreinterpretq_s8_u8(load_u8x16(&w_halves[0]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&w_halves[1]));
        let l0 = sdot32_vec(w0, w1, acts[0].0, acts[0].1);
        let l1 = sdot32_vec(w0, w1, acts[1].0, acts[1].1);
        let l2 = sdot32_vec(w0, w1, acts[2].0, acts[2].1);
        let l3 = sdot32_vec(w0, w1, acts[3].0, acts[3].1);
        store_s32x4(reduce4_s32x4_addp(l0, l1, l2, l3), &mut out[r]);
    }
    out
}

#[inline]
pub(super) fn smmla_q8_0_4x2(rows: [&[u8; 32]; 4], cols: [&[i8; 32]; 2]) -> Option<[[i32; 2]; 4]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_4x2_i8mm(rows, cols) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_4x2_dotprod(rows, cols) });
    }
    None
}

#[inline]
pub(super) fn smmla_q8_0_4x4(rows: [&[u8; 32]; 4], cols: [&[i8; 32]; 4]) -> Option<[[i32; 4]; 4]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_4x4_i8mm(rows, cols) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_4x4_dotprod(rows, cols) });
    }
    None
}

#[inline]
pub(super) fn smmla_q8_0_8x2(rows: [&[u8; 32]; 8], cols: [&[i8; 32]; 2]) -> Option<[[i32; 2]; 8]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_8x2_i8mm(rows, cols) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_8x2_dotprod(rows, cols) });
    }
    None
}

#[inline]
pub(super) fn smmla_q8_0_8x4(rows: [&[u8; 32]; 8], cols: [&[i8; 32]; 4]) -> Option<[[i32; 4]; 8]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_8x4_i8mm(rows, cols) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe { smmla_q8_0_8x4_dotprod(rows, cols) });
    }
    None
}

#[inline]
pub(super) fn smmla_dot32_2x2(
    r0: &[i8; 32],
    r1: &[i8; 32],
    c0: &[i8; 32],
    c1: &[i8; 32],
) -> Option<[[i32; 2]; 2]> {
    if !has_i8mm() {
        return None;
    }
    // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
    Some(unsafe { smmla_dot32_2x2_i8mm(r0, r1, c0, c1) })
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_pq2_unsigned_s8(packed: &[u8; 32]) -> [int8x16_t; 8] {
    let halves = packed.as_chunks::<16>().0;
    let mask = vdupq_n_u8(3);
    let w_lo = load_u8x16(&halves[0]);
    let w_hi = load_u8x16(&halves[1]);
    [
        vreinterpretq_s8_u8(vandq_u8(w_lo, mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(w_lo), mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(w_lo), mask)),
        vreinterpretq_s8_u8(vshrq_n_u8::<6>(w_lo)),
        vreinterpretq_s8_u8(vandq_u8(w_hi, mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(w_hi), mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(w_hi), mask)),
        vreinterpretq_s8_u8(vshrq_n_u8::<6>(w_hi)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn deinterleave_pq2_planes_s8(values: &[i8; 128]) -> [int8x16_t; 8] {
    let chunks = values.as_chunks::<16>().0;
    let c0 = load_s8x16(&chunks[0]);
    let c1 = load_s8x16(&chunks[1]);
    let c2 = load_s8x16(&chunks[2]);
    let c3 = load_s8x16(&chunks[3]);
    let e01 = vuzp1q_s8(c0, c1);
    let o01 = vuzp2q_s8(c0, c1);
    let e23 = vuzp1q_s8(c2, c3);
    let o23 = vuzp2q_s8(c2, c3);

    let c4 = load_s8x16(&chunks[4]);
    let c5 = load_s8x16(&chunks[5]);
    let c6 = load_s8x16(&chunks[6]);
    let c7 = load_s8x16(&chunks[7]);
    let e45 = vuzp1q_s8(c4, c5);
    let o45 = vuzp2q_s8(c4, c5);
    let e67 = vuzp1q_s8(c6, c7);
    let o67 = vuzp2q_s8(c6, c7);

    [
        vuzp1q_s8(e01, e23),
        vuzp1q_s8(o01, o23),
        vuzp2q_s8(e01, e23),
        vuzp2q_s8(o01, o23),
        vuzp1q_s8(e45, e67),
        vuzp1q_s8(o45, o67),
        vuzp2q_s8(e45, e67),
        vuzp2q_s8(o45, o67),
    ]
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_four_rows_one_token_dotprod(
    packed: [&[u8; 32]; 4],
    activation: &[i8; 128],
    activation_sum: i32,
) -> [i32; 4] {
    let planes = deinterleave_pq2_planes_s8(activation);
    let mut acc = [vdupq_n_s32(0); 4];
    for (row_idx, row_bytes) in packed.into_iter().enumerate() {
        let weights = unpack_pq2_unsigned_s8(row_bytes);
        for (w, p) in weights.into_iter().zip(planes) {
            acc[row_idx] = vdotq_s32(acc[row_idx], w, p);
        }
    }
    let reduced = vsubq_s32(
        reduce4_s32x4_addp(acc[0], acc[1], acc[2], acc[3]),
        vdupq_n_s32(activation_sum),
    );
    let mut out = [0_i32; 4];
    store_s32x4(reduced, &mut out);
    out
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_4x4_tile_i8mm(
    weights: &[[int8x16_t; 8]; 4],
    acts: &[[int8x16_t; 8]; 4],
    sums_vec: int32x4_t,
) -> [[i32; 4]; 4] {
    let mut acc00 = vdupq_n_s32(0);
    let mut acc01 = vdupq_n_s32(0);
    let mut acc10 = vdupq_n_s32(0);
    let mut acc11 = vdupq_n_s32(0);
    for k in 0..8 {
        let w0 = weights[0][k];
        let w1 = weights[1][k];
        let w2 = weights[2][k];
        let w3 = weights[3][k];
        let a0 = acts[0][k];
        let a1 = acts[1][k];
        let a2 = acts[2][k];
        let a3 = acts[3][k];

        let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
        let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
        let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
        let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));

        let a01_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
        let a01_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
        let a23_lo = vcombine_s8(vget_low_s8(a2), vget_low_s8(a3));
        let a23_hi = vcombine_s8(vget_high_s8(a2), vget_high_s8(a3));

        acc00 = smmla_s32(smmla_s32(acc00, w01_lo, a01_lo), w01_hi, a01_hi);
        acc01 = smmla_s32(smmla_s32(acc01, w01_lo, a23_lo), w01_hi, a23_hi);
        acc10 = smmla_s32(smmla_s32(acc10, w23_lo, a01_lo), w23_hi, a01_hi);
        acc11 = smmla_s32(smmla_s32(acc11, w23_lo, a23_lo), w23_hi, a23_hi);
    }
    let r0 = vsubq_s32(
        vcombine_s32(vget_low_s32(acc00), vget_low_s32(acc01)),
        sums_vec,
    );
    let r1 = vsubq_s32(
        vcombine_s32(vget_high_s32(acc00), vget_high_s32(acc01)),
        sums_vec,
    );
    let r2 = vsubq_s32(
        vcombine_s32(vget_low_s32(acc10), vget_low_s32(acc11)),
        sums_vec,
    );
    let r3 = vsubq_s32(
        vcombine_s32(vget_high_s32(acc10), vget_high_s32(acc11)),
        sums_vec,
    );
    let mut out = [[0_i32; 4]; 4];
    store_s32x4(r0, &mut out[0]);
    store_s32x4(r1, &mut out[1]);
    store_s32x4(r2, &mut out[2]);
    store_s32x4(r3, &mut out[3]);
    out
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_4x4_tile_dotprod(
    weights: &[[int8x16_t; 8]; 4],
    acts: &[[int8x16_t; 8]; 4],
    sums_vec: int32x4_t,
) -> [[i32; 4]; 4] {
    let mut acc = [[vdupq_n_s32(0); 4]; 4];
    for k in 0..8 {
        let a0 = acts[0][k];
        let a1 = acts[1][k];
        let a2 = acts[2][k];
        let a3 = acts[3][k];
        for r in 0..4 {
            let w = weights[r][k];
            acc[r][0] = vdotq_s32(acc[r][0], w, a0);
            acc[r][1] = vdotq_s32(acc[r][1], w, a1);
            acc[r][2] = vdotq_s32(acc[r][2], w, a2);
            acc[r][3] = vdotq_s32(acc[r][3], w, a3);
        }
    }
    let mut out = [[0_i32; 4]; 4];
    for r in 0..4 {
        let reduced = vsubq_s32(
            reduce4_s32x4_addp(acc[r][0], acc[r][1], acc[r][2], acc[r][3]),
            sums_vec,
        );
        store_s32x4(reduced, &mut out[r]);
    }
    out
}

#[inline]
#[target_feature(enable = "neon")]
fn pair_s8_lo_hi(first: int8x16_t, second: int8x16_t) -> (int8x16_t, int8x16_t) {
    (
        vcombine_s8(vget_low_s8(first), vget_low_s8(second)),
        vcombine_s8(vget_high_s8(first), vget_high_s8(second)),
    )
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_4x2_act_pairs_i8mm(
    packed: [&[u8; 32]; 4],
    act_pairs: &[(int8x16_t, int8x16_t); 8],
    sums_vec: int32x4_t,
) -> [[i32; 2]; 4] {
    let weights0 = unpack_pq2_unsigned_s8(packed[0]);
    let weights1 = unpack_pq2_unsigned_s8(packed[1]);
    let weights2 = unpack_pq2_unsigned_s8(packed[2]);
    let weights3 = unpack_pq2_unsigned_s8(packed[3]);
    let mut acc01 = vdupq_n_s32(0);
    let mut acc23 = vdupq_n_s32(0);
    for (plane, &(act_lo, act_hi)) in act_pairs.iter().enumerate() {
        let (w01_lo, w01_hi) = pair_s8_lo_hi(weights0[plane], weights1[plane]);
        let (w23_lo, w23_hi) = pair_s8_lo_hi(weights2[plane], weights3[plane]);
        acc01 = smmla_s32(smmla_s32(acc01, w01_lo, act_lo), w01_hi, act_hi);
        acc23 = smmla_s32(smmla_s32(acc23, w23_lo, act_lo), w23_hi, act_hi);
    }
    let mut tile01 = [0_i32; 4];
    let mut tile23 = [0_i32; 4];
    store_s32x4(vsubq_s32(acc01, sums_vec), &mut tile01);
    store_s32x4(vsubq_s32(acc23, sums_vec), &mut tile23);
    [
        [tile01[0], tile01[1]],
        [tile01[2], tile01[3]],
        [tile23[0], tile23[1]],
        [tile23[2], tile23[3]],
    ]
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_4x2_planes_i8mm(
    packed: [&[u8; 32]; 4],
    planes: [&[int8x16_t; 8]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 4] {
    let act_pairs: [(int8x16_t, int8x16_t); 8] =
        std::array::from_fn(|plane| pair_s8_lo_hi(planes[0][plane], planes[1][plane]));
    let sums_vec = load_s32x4(&[
        activation_sums[0],
        activation_sums[1],
        activation_sums[0],
        activation_sums[1],
    ]);
    dot_pq2_4x2_act_pairs_i8mm(packed, &act_pairs, sums_vec)
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_8x2_planes_i8mm(
    packed: [&[u8; 32]; 8],
    planes: [&[int8x16_t; 8]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 8] {
    let act_pairs: [(int8x16_t, int8x16_t); 8] =
        std::array::from_fn(|plane| pair_s8_lo_hi(planes[0][plane], planes[1][plane]));
    let sums_vec = load_s32x4(&[
        activation_sums[0],
        activation_sums[1],
        activation_sums[0],
        activation_sums[1],
    ]);
    let lo = dot_pq2_4x2_act_pairs_i8mm(
        [packed[0], packed[1], packed[2], packed[3]],
        &act_pairs,
        sums_vec,
    );
    let hi = dot_pq2_4x2_act_pairs_i8mm(
        [packed[4], packed[5], packed[6], packed[7]],
        &act_pairs,
        sums_vec,
    );
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_4x2_planes_dotprod(
    packed: [&[u8; 32]; 4],
    planes: [&[int8x16_t; 8]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 4] {
    let weights = [
        unpack_pq2_unsigned_s8(packed[0]),
        unpack_pq2_unsigned_s8(packed[1]),
        unpack_pq2_unsigned_s8(packed[2]),
        unpack_pq2_unsigned_s8(packed[3]),
    ];
    let mut acc = [[vdupq_n_s32(0); 2]; 4];
    for plane in 0..8 {
        let act0 = planes[0][plane];
        let act1 = planes[1][plane];
        for (row_weights, row_acc) in weights.iter().zip(&mut acc) {
            row_acc[0] = vdotq_s32(row_acc[0], row_weights[plane], act0);
            row_acc[1] = vdotq_s32(row_acc[1], row_weights[plane], act1);
        }
    }
    let sums_vec = load_s32x4(&[
        activation_sums[0],
        activation_sums[1],
        activation_sums[0],
        activation_sums[1],
    ]);
    let mut tile01 = [0_i32; 4];
    let mut tile23 = [0_i32; 4];
    store_s32x4(
        vsubq_s32(
            reduce4_s32x4_addp(acc[0][0], acc[0][1], acc[1][0], acc[1][1]),
            sums_vec,
        ),
        &mut tile01,
    );
    store_s32x4(
        vsubq_s32(
            reduce4_s32x4_addp(acc[2][0], acc[2][1], acc[3][0], acc[3][1]),
            sums_vec,
        ),
        &mut tile23,
    );
    [
        [tile01[0], tile01[1]],
        [tile01[2], tile01[3]],
        [tile23[0], tile23[1]],
        [tile23[2], tile23[3]],
    ]
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_8x2_planes_dotprod(
    packed: [&[u8; 32]; 8],
    planes: [&[int8x16_t; 8]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 8] {
    let lo = dot_pq2_4x2_planes_dotprod(
        [packed[0], packed[1], packed[2], packed[3]],
        planes,
        activation_sums,
    );
    let hi = dot_pq2_4x2_planes_dotprod(
        [packed[4], packed[5], packed[6], packed[7]],
        planes,
        activation_sums,
    );
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_four_rows_two_tokens_precomputed_i8mm(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 4] {
    let p0 = load_pq2_planes_s8(planes[0]);
    let p1 = load_pq2_planes_s8(planes[1]);
    dot_pq2_4x2_planes_i8mm(packed, [&p0, &p1], activation_sums)
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_four_rows_two_tokens_precomputed_dotprod(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 4] {
    let p0 = load_pq2_planes_s8(planes[0]);
    let p1 = load_pq2_planes_s8(planes[1]);
    dot_pq2_4x2_planes_dotprod(packed, [&p0, &p1], activation_sums)
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_eight_rows_two_tokens_precomputed_i8mm(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 8] {
    let p0 = load_pq2_planes_s8(planes[0]);
    let p1 = load_pq2_planes_s8(planes[1]);
    dot_pq2_8x2_planes_i8mm(packed, [&p0, &p1], activation_sums)
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_eight_rows_two_tokens_precomputed_dotprod(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 8] {
    let p0 = load_pq2_planes_s8(planes[0]);
    let p1 = load_pq2_planes_s8(planes[1]);
    dot_pq2_8x2_planes_dotprod(packed, [&p0, &p1], activation_sums)
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_four_rows_two_tokens_i8mm(
    packed: [&[u8; 32]; 4],
    acts: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 4] {
    let p0 = deinterleave_pq2_planes_s8(acts[0]);
    let p1 = deinterleave_pq2_planes_s8(acts[1]);
    dot_pq2_4x2_planes_i8mm(packed, [&p0, &p1], activation_sums)
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_four_rows_two_tokens_dotprod(
    packed: [&[u8; 32]; 4],
    acts: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 4] {
    let p0 = deinterleave_pq2_planes_s8(acts[0]);
    let p1 = deinterleave_pq2_planes_s8(acts[1]);
    dot_pq2_4x2_planes_dotprod(packed, [&p0, &p1], activation_sums)
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_eight_rows_two_tokens_i8mm(
    packed: [&[u8; 32]; 8],
    acts: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 8] {
    let p0 = deinterleave_pq2_planes_s8(acts[0]);
    let p1 = deinterleave_pq2_planes_s8(acts[1]);
    dot_pq2_8x2_planes_i8mm(packed, [&p0, &p1], activation_sums)
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_eight_rows_two_tokens_dotprod(
    packed: [&[u8; 32]; 8],
    acts: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 8] {
    let p0 = deinterleave_pq2_planes_s8(acts[0]);
    let p1 = deinterleave_pq2_planes_s8(acts[1]);
    dot_pq2_8x2_planes_dotprod(packed, [&p0, &p1], activation_sums)
}

#[inline]
pub(super) fn pq2_detected_dot_four_rows_two_tokens(
    detected: super::Pq2Dotprod,
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 4] {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was established by `has_dotprod() && has_i8mm()`.
        return unsafe {
            dot_pq2_four_rows_two_tokens_precomputed_i8mm(packed, planes, activation_sums)
        };
    }
    // SAFETY: `Pq2Dotprod` is only constructed after `has_dotprod()` succeeds.
    unsafe { dot_pq2_four_rows_two_tokens_precomputed_dotprod(packed, planes, activation_sums) }
}

#[inline]
pub(super) fn pq2_detected_dot_eight_rows_two_tokens(
    detected: super::Pq2Dotprod,
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> [[i32; 2]; 8] {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was established by `has_dotprod() && has_i8mm()`.
        return unsafe {
            dot_pq2_eight_rows_two_tokens_precomputed_i8mm(packed, planes, activation_sums)
        };
    }
    // SAFETY: `Pq2Dotprod` is only constructed after `has_dotprod()` succeeds.
    unsafe { dot_pq2_eight_rows_two_tokens_precomputed_dotprod(packed, planes, activation_sums) }
}

#[inline]
pub(super) fn dot_pq2_four_rows_two_tokens(
    packed: [&[u8; 32]; 4],
    acts: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> Option<[[i32; 2]; 4]> {
    if has_i8mm() && has_dotprod() {
        // SAFETY: `has_i8mm() && has_dotprod()` verified CPU support.
        return Some(unsafe { dot_pq2_four_rows_two_tokens_i8mm(packed, acts, activation_sums) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified CPU support.
        return Some(unsafe {
            dot_pq2_four_rows_two_tokens_dotprod(packed, acts, activation_sums)
        });
    }
    None
}

#[inline]
pub(super) fn dot_pq2_eight_rows_two_tokens(
    packed: [&[u8; 32]; 8],
    acts: [&[i8; 128]; 2],
    activation_sums: [i32; 2],
) -> Option<[[i32; 2]; 8]> {
    if has_i8mm() && has_dotprod() {
        // SAFETY: `has_i8mm() && has_dotprod()` verified CPU support.
        return Some(unsafe { dot_pq2_eight_rows_two_tokens_i8mm(packed, acts, activation_sums) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified CPU support.
        return Some(unsafe {
            dot_pq2_eight_rows_two_tokens_dotprod(packed, acts, activation_sums)
        });
    }
    None
}

#[inline]
#[target_feature(enable = "neon")]
fn load_pq2_planes_s8(planes: &[i8; 128]) -> [int8x16_t; 8] {
    let chunks = planes.as_chunks::<16>().0;
    [
        load_s8x16(&chunks[0]),
        load_s8x16(&chunks[1]),
        load_s8x16(&chunks[2]),
        load_s8x16(&chunks[3]),
        load_s8x16(&chunks[4]),
        load_s8x16(&chunks[5]),
        load_s8x16(&chunks[6]),
        load_s8x16(&chunks[7]),
    ]
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_four_rows_four_tokens_precomputed_i8mm(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 4] {
    let weights = [
        unpack_pq2_unsigned_s8(packed[0]),
        unpack_pq2_unsigned_s8(packed[1]),
        unpack_pq2_unsigned_s8(packed[2]),
        unpack_pq2_unsigned_s8(packed[3]),
    ];
    let acts = [
        load_pq2_planes_s8(planes[0]),
        load_pq2_planes_s8(planes[1]),
        load_pq2_planes_s8(planes[2]),
        load_pq2_planes_s8(planes[3]),
    ];
    dot_pq2_4x4_tile_i8mm(&weights, &acts, load_s32x4(&activation_sums))
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_four_rows_four_tokens_precomputed_dotprod(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 4] {
    let weights = [
        unpack_pq2_unsigned_s8(packed[0]),
        unpack_pq2_unsigned_s8(packed[1]),
        unpack_pq2_unsigned_s8(packed[2]),
        unpack_pq2_unsigned_s8(packed[3]),
    ];
    let acts = [
        load_pq2_planes_s8(planes[0]),
        load_pq2_planes_s8(planes[1]),
        load_pq2_planes_s8(planes[2]),
        load_pq2_planes_s8(planes[3]),
    ];
    dot_pq2_4x4_tile_dotprod(&weights, &acts, load_s32x4(&activation_sums))
}

#[inline]
#[target_feature(enable = "neon")]
fn plane_s8x16(planes: &[i8; 128], chunk_idx: usize) -> int8x16_t {
    load_s8x16(&planes.as_chunks::<16>().0[chunk_idx])
}

#[inline]
#[target_feature(enable = "neon")]
fn pq2_half_u8x16(packed: &[u8; 32], half: usize) -> uint8x16_t {
    load_u8x16(&packed.as_chunks::<16>().0[half])
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_pq2_plane_s8(raw: uint8x16_t, plane: usize, mask: uint8x16_t) -> int8x16_t {
    match plane {
        0 => vreinterpretq_s8_u8(vandq_u8(raw, mask)),
        1 => vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(raw), mask)),
        2 => vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(raw), mask)),
        _ => vreinterpretq_s8_u8(vshrq_n_u8::<6>(raw)),
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn finish_i8mm_4x4(
    acc00: int32x4_t,
    acc01: int32x4_t,
    acc10: int32x4_t,
    acc11: int32x4_t,
    sums_vec: int32x4_t,
) -> [[i32; 4]; 4] {
    let mut out = [[0_i32; 4]; 4];
    store_s32x4(
        vsubq_s32(
            vcombine_s32(vget_low_s32(acc00), vget_low_s32(acc01)),
            sums_vec,
        ),
        &mut out[0],
    );
    store_s32x4(
        vsubq_s32(
            vcombine_s32(vget_high_s32(acc00), vget_high_s32(acc01)),
            sums_vec,
        ),
        &mut out[1],
    );
    store_s32x4(
        vsubq_s32(
            vcombine_s32(vget_low_s32(acc10), vget_low_s32(acc11)),
            sums_vec,
        ),
        &mut out[2],
    );
    store_s32x4(
        vsubq_s32(
            vcombine_s32(vget_high_s32(acc10), vget_high_s32(acc11)),
            sums_vec,
        ),
        &mut out[3],
    );
    out
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn accumulate_pq2_half_4x4_i8mm(
    raw_rows: [uint8x16_t; 4],
    planes: [&[i8; 128]; 4],
    half: usize,
    mask: uint8x16_t,
    acc: &mut [int32x4_t; 4],
) {
    let plane_base = half * 4;
    let paired = pair_pq2_half(raw_rows);
    for plane in 0..4 {
        let (w01_lo, w01_hi, w23_lo, w23_hi) = unpack_pq2_paired_plane(paired, plane, mask);
        let chunk = plane_base + plane;
        let a0 = plane_s8x16(planes[0], chunk);
        let a1 = plane_s8x16(planes[1], chunk);
        let a2 = plane_s8x16(planes[2], chunk);
        let a3 = plane_s8x16(planes[3], chunk);
        let (a01_lo, a01_hi) = pair_s8_lo_hi(a0, a1);
        let (a23_lo, a23_hi) = pair_s8_lo_hi(a2, a3);

        acc[0] = smmla_s32(smmla_s32(acc[0], w01_lo, a01_lo), w01_hi, a01_hi);
        acc[1] = smmla_s32(smmla_s32(acc[1], w01_lo, a23_lo), w01_hi, a23_hi);
        acc[2] = smmla_s32(smmla_s32(acc[2], w23_lo, a01_lo), w23_hi, a01_hi);
        acc[3] = smmla_s32(smmla_s32(acc[3], w23_lo, a23_lo), w23_hi, a23_hi);
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_4x4_stream_i8mm(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 4],
    sums_vec: int32x4_t,
) -> [[i32; 4]; 4] {
    let mask = vdupq_n_u8(3);
    let mut acc = [vdupq_n_s32(0); 4];
    for half in 0..2 {
        let raw_rows = [
            pq2_half_u8x16(packed[0], half),
            pq2_half_u8x16(packed[1], half),
            pq2_half_u8x16(packed[2], half),
            pq2_half_u8x16(packed[3], half),
        ];
        accumulate_pq2_half_4x4_i8mm(raw_rows, planes, half, mask, &mut acc);
    }
    finish_i8mm_4x4(acc[0], acc[1], acc[2], acc[3], sums_vec)
}

#[inline]
#[target_feature(enable = "neon")]
// Pair the packed eight-byte segments once per half. Each two-bit extraction
// acts independently on every byte, so all four planes share this permutation
// and already have the row order consumed by SMMLA.
fn pair_pq2_half(raw_rows: [uint8x16_t; 4]) -> [uint8x16_t; 4] {
    use core::arch::aarch64::{vget_high_u8, vget_low_u8};
    let [a, b, c, d] = raw_rows;
    [
        vcombine_u8(vget_low_u8(a), vget_low_u8(b)),
        vcombine_u8(vget_high_u8(a), vget_high_u8(b)),
        vcombine_u8(vget_low_u8(c), vget_low_u8(d)),
        vcombine_u8(vget_high_u8(c), vget_high_u8(d)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_pq2_paired_plane(
    paired: [uint8x16_t; 4],
    plane: usize,
    mask: uint8x16_t,
) -> (int8x16_t, int8x16_t, int8x16_t, int8x16_t) {
    (
        unpack_pq2_plane_s8(paired[0], plane, mask),
        unpack_pq2_plane_s8(paired[1], plane, mask),
        unpack_pq2_plane_s8(paired[2], plane, mask),
        unpack_pq2_plane_s8(paired[3], plane, mask),
    )
}
#[inline]
#[target_feature(enable = "neon")]
fn unpack_pq2_paired_half(
    raw_rows: [uint8x16_t; 4],
    mask: uint8x16_t,
) -> [(int8x16_t, int8x16_t, int8x16_t, int8x16_t); 4] {
    let paired = pair_pq2_half(raw_rows);
    [
        unpack_pq2_paired_plane(paired, 0, mask),
        unpack_pq2_paired_plane(paired, 1, mask),
        unpack_pq2_paired_plane(paired, 2, mask),
        unpack_pq2_paired_plane(paired, 3, mask),
    ]
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn accumulate_pq2_paired_half_4x8_i8mm(
    w_planes: &[(int8x16_t, int8x16_t, int8x16_t, int8x16_t); 4],
    planes: [&[i8; 128]; 8],
    half: usize,
    acc_lo: &mut [int32x4_t; 4],
    acc_hi: &mut [int32x4_t; 4],
) {
    let plane_base = half * 4;
    for (plane, &(w01_lo, w01_hi, w23_lo, w23_hi)) in w_planes.iter().enumerate() {
        let chunk = plane_base + plane;
        let (a01_lo, a01_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[0], chunk), plane_s8x16(planes[1], chunk));
        let (a23_lo, a23_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[2], chunk), plane_s8x16(planes[3], chunk));
        acc_lo[0] = smmla_s32(smmla_s32(acc_lo[0], w01_lo, a01_lo), w01_hi, a01_hi);
        acc_lo[1] = smmla_s32(smmla_s32(acc_lo[1], w01_lo, a23_lo), w01_hi, a23_hi);
        acc_lo[2] = smmla_s32(smmla_s32(acc_lo[2], w23_lo, a01_lo), w23_hi, a01_hi);
        acc_lo[3] = smmla_s32(smmla_s32(acc_lo[3], w23_lo, a23_lo), w23_hi, a23_hi);

        let (b01_lo, b01_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[4], chunk), plane_s8x16(planes[5], chunk));
        let (b23_lo, b23_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[6], chunk), plane_s8x16(planes[7], chunk));
        acc_hi[0] = smmla_s32(smmla_s32(acc_hi[0], w01_lo, b01_lo), w01_hi, b01_hi);
        acc_hi[1] = smmla_s32(smmla_s32(acc_hi[1], w01_lo, b23_lo), w01_hi, b23_hi);
        acc_hi[2] = smmla_s32(smmla_s32(acc_hi[2], w23_lo, b01_lo), w23_hi, b01_hi);
        acc_hi[3] = smmla_s32(smmla_s32(acc_hi[3], w23_lo, b23_lo), w23_hi, b23_hi);
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn accumulate_pq2_half_4x8_i8mm(
    raw_rows: [uint8x16_t; 4],
    planes: [&[i8; 128]; 8],
    half: usize,
    mask: uint8x16_t,
    acc_lo: &mut [int32x4_t; 4],
    acc_hi: &mut [int32x4_t; 4],
) {
    let w_planes = unpack_pq2_paired_half(raw_rows, mask);
    accumulate_pq2_paired_half_4x8_i8mm(&w_planes, planes, half, acc_lo, acc_hi);
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_4x8_stream_i8mm(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 8],
    sums_lo: int32x4_t,
    sums_hi: int32x4_t,
) -> ([[i32; 4]; 4], [[i32; 4]; 4]) {
    let mask = vdupq_n_u8(3);
    let mut acc_lo = [vdupq_n_s32(0); 4];
    let mut acc_hi = [vdupq_n_s32(0); 4];
    for half in 0..2 {
        let raw_rows = [
            pq2_half_u8x16(packed[0], half),
            pq2_half_u8x16(packed[1], half),
            pq2_half_u8x16(packed[2], half),
            pq2_half_u8x16(packed[3], half),
        ];
        accumulate_pq2_half_4x8_i8mm(raw_rows, planes, half, mask, &mut acc_lo, &mut acc_hi);
    }
    (
        finish_i8mm_4x4(acc_lo[0], acc_lo[1], acc_lo[2], acc_lo[3], sums_lo),
        finish_i8mm_4x4(acc_hi[0], acc_hi[1], acc_hi[2], acc_hi[3], sums_hi),
    )
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_4x4_stream_dotprod(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 4],
    sums_vec: int32x4_t,
) -> [[i32; 4]; 4] {
    let mask = vdupq_n_u8(3);
    let mut acc = [[vdupq_n_s32(0); 4]; 4];
    for half in 0..2 {
        let raw_rows = [
            pq2_half_u8x16(packed[0], half),
            pq2_half_u8x16(packed[1], half),
            pq2_half_u8x16(packed[2], half),
            pq2_half_u8x16(packed[3], half),
        ];
        let plane_base = half * 4;
        for plane in 0..4 {
            let chunk = plane_base + plane;
            let a0 = plane_s8x16(planes[0], chunk);
            let a1 = plane_s8x16(planes[1], chunk);
            let a2 = plane_s8x16(planes[2], chunk);
            let a3 = plane_s8x16(planes[3], chunk);
            for r in 0..4 {
                let w = unpack_pq2_plane_s8(raw_rows[r], plane, mask);
                acc[r][0] = vdotq_s32(acc[r][0], w, a0);
                acc[r][1] = vdotq_s32(acc[r][1], w, a1);
                acc[r][2] = vdotq_s32(acc[r][2], w, a2);
                acc[r][3] = vdotq_s32(acc[r][3], w, a3);
            }
        }
    }
    let mut out = [[0_i32; 4]; 4];
    for r in 0..4 {
        let reduced = vsubq_s32(
            reduce4_s32x4_addp(acc[r][0], acc[r][1], acc[r][2], acc[r][3]),
            sums_vec,
        );
        store_s32x4(reduced, &mut out[r]);
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_eight_rows_four_tokens_precomputed_i8mm(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 8] {
    let sums_vec = load_s32x4(&activation_sums);
    let q0 = dot_pq2_4x4_stream_i8mm(
        [packed[0], packed[1], packed[2], packed[3]],
        planes,
        sums_vec,
    );
    let q1 = dot_pq2_4x4_stream_i8mm(
        [packed[4], packed[5], packed[6], packed[7]],
        planes,
        sums_vec,
    );
    [q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]]
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_eight_rows_four_tokens_precomputed_dotprod(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 8] {
    let sums_vec = load_s32x4(&activation_sums);
    let q0 = dot_pq2_4x4_stream_dotprod(
        [packed[0], packed[1], packed[2], packed[3]],
        planes,
        sums_vec,
    );
    let q1 = dot_pq2_4x4_stream_dotprod(
        [packed[4], packed[5], packed[6], packed[7]],
        planes,
        sums_vec,
    );
    [q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]]
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_eight_rows_eight_tokens_precomputed_i8mm(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 8],
    activation_sums: [i32; 8],
) -> [[i32; 8]; 8] {
    let sums_lo = load_s32x4(&[
        activation_sums[0],
        activation_sums[1],
        activation_sums[2],
        activation_sums[3],
    ]);
    let sums_hi = load_s32x4(&[
        activation_sums[4],
        activation_sums[5],
        activation_sums[6],
        activation_sums[7],
    ]);
    let (q00, q01) = dot_pq2_4x8_stream_i8mm(
        [packed[0], packed[1], packed[2], packed[3]],
        planes,
        sums_lo,
        sums_hi,
    );
    let (q10, q11) = dot_pq2_4x8_stream_i8mm(
        [packed[4], packed[5], packed[6], packed[7]],
        planes,
        sums_lo,
        sums_hi,
    );
    let mut out = [[0_i32; 8]; 8];
    for r in 0..4 {
        out[r][..4].copy_from_slice(&q00[r]);
        out[r][4..].copy_from_slice(&q01[r]);
        out[r + 4][..4].copy_from_slice(&q10[r]);
        out[r + 4][4..].copy_from_slice(&q11[r]);
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_eight_rows_eight_tokens_precomputed_dotprod(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 8],
    activation_sums: [i32; 8],
) -> [[i32; 8]; 8] {
    let acts_lo = [planes[0], planes[1], planes[2], planes[3]];
    let acts_hi = [planes[4], planes[5], planes[6], planes[7]];
    let sums_lo = load_s32x4(&[
        activation_sums[0],
        activation_sums[1],
        activation_sums[2],
        activation_sums[3],
    ]);
    let sums_hi = load_s32x4(&[
        activation_sums[4],
        activation_sums[5],
        activation_sums[6],
        activation_sums[7],
    ]);
    let w_lo = [packed[0], packed[1], packed[2], packed[3]];
    let w_hi = [packed[4], packed[5], packed[6], packed[7]];
    let q00 = dot_pq2_4x4_stream_dotprod(w_lo, acts_lo, sums_lo);
    let q01 = dot_pq2_4x4_stream_dotprod(w_lo, acts_hi, sums_hi);
    let q10 = dot_pq2_4x4_stream_dotprod(w_hi, acts_lo, sums_lo);
    let q11 = dot_pq2_4x4_stream_dotprod(w_hi, acts_hi, sums_hi);
    let mut out = [[0_i32; 8]; 8];
    for r in 0..4 {
        out[r][..4].copy_from_slice(&q00[r]);
        out[r][4..].copy_from_slice(&q01[r]);
        out[r + 4][..4].copy_from_slice(&q10[r]);
        out[r + 4][4..].copy_from_slice(&q11[r]);
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_four_rows_four_tokens_i8mm(
    packed: [&[u8; 32]; 4],
    activations: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 4] {
    let weights = [
        unpack_pq2_unsigned_s8(packed[0]),
        unpack_pq2_unsigned_s8(packed[1]),
        unpack_pq2_unsigned_s8(packed[2]),
        unpack_pq2_unsigned_s8(packed[3]),
    ];
    let acts = [
        deinterleave_pq2_planes_s8(activations[0]),
        deinterleave_pq2_planes_s8(activations[1]),
        deinterleave_pq2_planes_s8(activations[2]),
        deinterleave_pq2_planes_s8(activations[3]),
    ];
    dot_pq2_4x4_tile_i8mm(&weights, &acts, load_s32x4(&activation_sums))
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_four_rows_four_tokens_dotprod(
    packed: [&[u8; 32]; 4],
    activations: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 4] {
    let weights = [
        unpack_pq2_unsigned_s8(packed[0]),
        unpack_pq2_unsigned_s8(packed[1]),
        unpack_pq2_unsigned_s8(packed[2]),
        unpack_pq2_unsigned_s8(packed[3]),
    ];
    let acts = [
        deinterleave_pq2_planes_s8(activations[0]),
        deinterleave_pq2_planes_s8(activations[1]),
        deinterleave_pq2_planes_s8(activations[2]),
        deinterleave_pq2_planes_s8(activations[3]),
    ];
    dot_pq2_4x4_tile_dotprod(&weights, &acts, load_s32x4(&activation_sums))
}

#[target_feature(enable = "neon,i8mm")]
fn dot_pq2_eight_rows_eight_tokens_i8mm(
    packed: [&[u8; 32]; 8],
    activations: [&[i8; 128]; 8],
    activation_sums: [i32; 8],
) -> [[i32; 8]; 8] {
    let weights_lo = [
        unpack_pq2_unsigned_s8(packed[0]),
        unpack_pq2_unsigned_s8(packed[1]),
        unpack_pq2_unsigned_s8(packed[2]),
        unpack_pq2_unsigned_s8(packed[3]),
    ];
    let weights_hi = [
        unpack_pq2_unsigned_s8(packed[4]),
        unpack_pq2_unsigned_s8(packed[5]),
        unpack_pq2_unsigned_s8(packed[6]),
        unpack_pq2_unsigned_s8(packed[7]),
    ];
    let acts_lo = [
        deinterleave_pq2_planes_s8(activations[0]),
        deinterleave_pq2_planes_s8(activations[1]),
        deinterleave_pq2_planes_s8(activations[2]),
        deinterleave_pq2_planes_s8(activations[3]),
    ];
    let acts_hi = [
        deinterleave_pq2_planes_s8(activations[4]),
        deinterleave_pq2_planes_s8(activations[5]),
        deinterleave_pq2_planes_s8(activations[6]),
        deinterleave_pq2_planes_s8(activations[7]),
    ];
    let sums_lo = load_s32x4(&[
        activation_sums[0],
        activation_sums[1],
        activation_sums[2],
        activation_sums[3],
    ]);
    let sums_hi = load_s32x4(&[
        activation_sums[4],
        activation_sums[5],
        activation_sums[6],
        activation_sums[7],
    ]);
    let q00 = dot_pq2_4x4_tile_i8mm(&weights_lo, &acts_lo, sums_lo);
    let q01 = dot_pq2_4x4_tile_i8mm(&weights_lo, &acts_hi, sums_hi);
    let q10 = dot_pq2_4x4_tile_i8mm(&weights_hi, &acts_lo, sums_lo);
    let q11 = dot_pq2_4x4_tile_i8mm(&weights_hi, &acts_hi, sums_hi);
    let mut out = [[0_i32; 8]; 8];
    for r in 0..4 {
        out[r][..4].copy_from_slice(&q00[r]);
        out[r][4..].copy_from_slice(&q01[r]);
        out[r + 4][..4].copy_from_slice(&q10[r]);
        out[r + 4][4..].copy_from_slice(&q11[r]);
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_pq2_eight_rows_eight_tokens_dotprod(
    packed: [&[u8; 32]; 8],
    activations: [&[i8; 128]; 8],
    activation_sums: [i32; 8],
) -> [[i32; 8]; 8] {
    let weights_lo = [
        unpack_pq2_unsigned_s8(packed[0]),
        unpack_pq2_unsigned_s8(packed[1]),
        unpack_pq2_unsigned_s8(packed[2]),
        unpack_pq2_unsigned_s8(packed[3]),
    ];
    let weights_hi = [
        unpack_pq2_unsigned_s8(packed[4]),
        unpack_pq2_unsigned_s8(packed[5]),
        unpack_pq2_unsigned_s8(packed[6]),
        unpack_pq2_unsigned_s8(packed[7]),
    ];
    let acts_lo = [
        deinterleave_pq2_planes_s8(activations[0]),
        deinterleave_pq2_planes_s8(activations[1]),
        deinterleave_pq2_planes_s8(activations[2]),
        deinterleave_pq2_planes_s8(activations[3]),
    ];
    let acts_hi = [
        deinterleave_pq2_planes_s8(activations[4]),
        deinterleave_pq2_planes_s8(activations[5]),
        deinterleave_pq2_planes_s8(activations[6]),
        deinterleave_pq2_planes_s8(activations[7]),
    ];
    let sums_lo = load_s32x4(&[
        activation_sums[0],
        activation_sums[1],
        activation_sums[2],
        activation_sums[3],
    ]);
    let sums_hi = load_s32x4(&[
        activation_sums[4],
        activation_sums[5],
        activation_sums[6],
        activation_sums[7],
    ]);
    let q00 = dot_pq2_4x4_tile_dotprod(&weights_lo, &acts_lo, sums_lo);
    let q01 = dot_pq2_4x4_tile_dotprod(&weights_lo, &acts_hi, sums_hi);
    let q10 = dot_pq2_4x4_tile_dotprod(&weights_hi, &acts_lo, sums_lo);
    let q11 = dot_pq2_4x4_tile_dotprod(&weights_hi, &acts_hi, sums_hi);
    let mut out = [[0_i32; 8]; 8];
    for r in 0..4 {
        out[r][..4].copy_from_slice(&q00[r]);
        out[r][4..].copy_from_slice(&q01[r]);
        out[r + 4][..4].copy_from_slice(&q10[r]);
        out[r + 4][4..].copy_from_slice(&q11[r]);
    }
    out
}

#[inline]
pub(super) fn dot_pq2_four_rows_one_token(
    packed: [&[u8; 32]; 4],
    activation: &[i8; 128],
    activation_sum: i32,
) -> Option<[i32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_pq2_four_rows_one_token_dotprod(packed, activation, activation_sum) })
}

#[inline]
pub(super) fn dot_pq2_four_rows_four_tokens(
    packed: [&[u8; 32]; 4],
    activations: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> Option<[[i32; 4]; 4]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_four_rows_four_tokens_i8mm(packed, activations, activation_sums)
        });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_four_rows_four_tokens_dotprod(packed, activations, activation_sums)
        });
    }
    None
}

#[inline]
pub(super) fn pq2_detected_dot_four_tokens(
    detected: super::Pq2Dotprod,
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 4] {
    if detected.i8mm {
        // SAFETY: This private capability flag was set only after CPU/OS I8MM
        // detection. Fixed array references provide every required input byte.
        unsafe { dot_pq2_four_rows_four_tokens_precomputed_i8mm(packed, planes, activation_sums) }
    } else {
        // SAFETY: Constructing the unforgeable capability verified CPU/OS
        // dotprod eligibility. All inputs have the kernel's fixed array sizes.
        unsafe {
            dot_pq2_four_rows_four_tokens_precomputed_dotprod(packed, planes, activation_sums)
        }
    }
}

#[inline]
pub(super) fn pq2_detected_dot_eight_rows_four_tokens(
    detected: super::Pq2Dotprod,
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> [[i32; 4]; 8] {
    if detected.i8mm {
        // SAFETY: This private capability flag was set only after CPU/OS I8MM
        // detection. Fixed array references provide every required input byte.
        unsafe { dot_pq2_eight_rows_four_tokens_precomputed_i8mm(packed, planes, activation_sums) }
    } else {
        // SAFETY: Constructing the unforgeable capability verified CPU/OS
        // dotprod eligibility. All inputs have the kernel's fixed array sizes.
        unsafe {
            dot_pq2_eight_rows_four_tokens_precomputed_dotprod(packed, planes, activation_sums)
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn update_scaled_row4<const FUSED: bool>(
    dots: int32x4_t,
    row_scale: f32,
    act_scales: core::arch::aarch64::float32x4_t,
    dst: &mut [f32; 4],
) {
    use core::arch::aarch64::{
        vaddq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vst1q_f32,
    };
    let floats = vcvtq_f32_s32(dots);
    let d = vmulq_f32(vdupq_n_f32(row_scale), act_scales);
    // SAFETY: `dst` references an initialized four-element `f32` array.
    let cur = unsafe { vld1q_f32(dst.as_ptr()) };
    let next = if FUSED {
        vfmaq_f32(cur, d, floats)
    } else {
        vaddq_f32(cur, vmulq_f32(d, floats))
    };
    // SAFETY: `dst` references a unique writable four-element `f32` array.
    unsafe { vst1q_f32(dst.as_mut_ptr(), next) };
}

#[inline]
#[target_feature(enable = "neon")]
fn load_pq2_block_halves(block: &[u8; 34]) -> (uint8x16_t, uint8x16_t) {
    let [_, _, ref payload @ ..] = *block;
    let halves = payload.as_chunks::<16>().0;
    (load_u8x16(&halves[0]), load_u8x16(&halves[1]))
}

#[inline]
#[target_feature(enable = "neon")]
fn widen_row_scales_f16(blocks: &[&[u8; 34]; 8]) -> Option<[[f32; 4]; 2]> {
    use core::arch::aarch64::{
        vandq_u16, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_u16, vget_low_f16, vld1q_u16,
        vmaxvq_u16, vreinterpretq_f16_u16, vst1q_f32,
    };
    let scale_bits: [u16; 8] =
        std::array::from_fn(|r| u16::from_le_bytes([blocks[r][0], blocks[r][1]]));
    // SAFETY: `scale_bits` is an initialized eight-element `u16` array.
    let scale_vec = unsafe { vld1q_u16(scale_bits.as_ptr()) };
    if vmaxvq_u16(vandq_u16(scale_vec, vdupq_n_u16(0x7fff))) >= 0x7c00 {
        return None;
    }
    let half_scales = vreinterpretq_f16_u16(scale_vec);
    let lo = vcvt_f32_f16(vget_low_f16(half_scales));
    let hi = vcvt_high_f32_f16(half_scales);
    let mut row_scales = [[0.0_f32; 4]; 2];
    // SAFETY: `row_scales[0]` is a valid 4-element `f32` array.
    unsafe { vst1q_f32(row_scales[0].as_mut_ptr(), lo) };
    // SAFETY: `row_scales[1]` is a valid 4-element `f32` array.
    unsafe { vst1q_f32(row_scales[1].as_mut_ptr(), hi) };
    Some(row_scales)
}

#[inline]
#[target_feature(enable = "neon")]
fn load_f16_scales_x4_pq2(blocks: [&[u8; 34]; 4]) -> core::arch::aarch64::uint16x4_t {
    use core::arch::aarch64::{vdup_n_u16, vset_lane_u16};
    let v = vdup_n_u16(u16::from_le_bytes([blocks[0][0], blocks[0][1]]));
    let v = vset_lane_u16::<1>(u16::from_le_bytes([blocks[1][0], blocks[1][1]]), v);
    let v = vset_lane_u16::<2>(u16::from_le_bytes([blocks[2][0], blocks[2][1]]), v);
    vset_lane_u16::<3>(u16::from_le_bytes([blocks[3][0], blocks[3][1]]), v)
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn scaled_4x4_dots_and_scales_i8mm(
    acc: [int32x4_t; 4],
    sums_vec: int32x4_t,
    row_scales: core::arch::aarch64::float32x4_t,
    act_scales: core::arch::aarch64::float32x4_t,
) -> (
    [core::arch::aarch64::float32x4_t; 4],
    [core::arch::aarch64::float32x4_t; 4],
) {
    use core::arch::aarch64::{vcvtq_f32_s32, vmulq_laneq_f32};
    let dots = [
        vcvtq_f32_s32(vsubq_s32(
            vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1])),
            sums_vec,
        )),
        vcvtq_f32_s32(vsubq_s32(
            vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1])),
            sums_vec,
        )),
        vcvtq_f32_s32(vsubq_s32(
            vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3])),
            sums_vec,
        )),
        vcvtq_f32_s32(vsubq_s32(
            vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3])),
            sums_vec,
        )),
    ];
    let scales = [
        vmulq_laneq_f32::<0>(act_scales, row_scales),
        vmulq_laneq_f32::<1>(act_scales, row_scales),
        vmulq_laneq_f32::<2>(act_scales, row_scales),
        vmulq_laneq_f32::<3>(act_scales, row_scales),
    ];
    (dots, scales)
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn finish_reg_scaled_4x4_i8mm<const FUSED: bool>(
    acc: [int32x4_t; 4],
    sums_vec: int32x4_t,
    row_scales: core::arch::aarch64::float32x4_t,
    act_scales: core::arch::aarch64::float32x4_t,
    f_acc: &mut [[core::arch::aarch64::float32x4_t; 2]; 4],
    hi_quad: usize,
) {
    let (dots, d) = scaled_4x4_dots_and_scales_i8mm(acc, sums_vec, row_scales, act_scales);
    for r in 0..4 {
        f_acc[r][hi_quad] = f32x4_scale_step::<FUSED>(f_acc[r][hi_quad], d[r], dots[r]);
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn accumulate_pq2_half_4x8_streaming_i8mm(
    raw_rows: [uint8x16_t; 4],
    planes: [&[i8; 128]; 8],
    half: usize,
    mask: uint8x16_t,
    acc_lo: &mut [int32x4_t; 4],
    acc_hi: &mut [int32x4_t; 4],
) {
    let plane_base = half * 4;
    let paired = pair_pq2_half(raw_rows);
    for plane in 0..4 {
        let (w01_lo, w01_hi, w23_lo, w23_hi) = unpack_pq2_paired_plane(paired, plane, mask);
        let chunk = plane_base + plane;
        let (a01_lo, a01_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[0], chunk), plane_s8x16(planes[1], chunk));
        acc_lo[0] = smmla_s32(smmla_s32(acc_lo[0], w01_lo, a01_lo), w01_hi, a01_hi);
        acc_lo[2] = smmla_s32(smmla_s32(acc_lo[2], w23_lo, a01_lo), w23_hi, a01_hi);

        let (a23_lo, a23_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[2], chunk), plane_s8x16(planes[3], chunk));
        acc_lo[1] = smmla_s32(smmla_s32(acc_lo[1], w01_lo, a23_lo), w01_hi, a23_hi);
        acc_lo[3] = smmla_s32(smmla_s32(acc_lo[3], w23_lo, a23_lo), w23_hi, a23_hi);

        let (b01_lo, b01_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[4], chunk), plane_s8x16(planes[5], chunk));
        acc_hi[0] = smmla_s32(smmla_s32(acc_hi[0], w01_lo, b01_lo), w01_hi, b01_hi);
        acc_hi[2] = smmla_s32(smmla_s32(acc_hi[2], w23_lo, b01_lo), w23_hi, b01_hi);

        let (b23_lo, b23_hi) =
            pair_s8_lo_hi(plane_s8x16(planes[6], chunk), plane_s8x16(planes[7], chunk));
        acc_hi[1] = smmla_s32(smmla_s32(acc_hi[1], w01_lo, b23_lo), w01_hi, b23_hi);
        acc_hi[3] = smmla_s32(smmla_s32(acc_hi[3], w23_lo, b23_lo), w23_hi, b23_hi);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn pack_pq2_i8mm_pair_block(
    b0: &super::Pq2Activation,
    b1: &super::Pq2Activation,
) -> super::Pq2I8mmPairBlock {
    let mut planes = [([0_i8; 16], [0_i8; 16]); 8];
    for (plane_idx, dst) in planes.iter_mut().enumerate() {
        let (lo, hi) = pair_s8_lo_hi(
            plane_s8x16(&b0.values, plane_idx),
            plane_s8x16(&b1.values, plane_idx),
        );
        store_s8x16(lo, &mut dst.0);
        store_s8x16(hi, &mut dst.1);
    }
    super::Pq2I8mmPairBlock {
        planes,
        sums: [b0.sum, b1.sum],
        scales: [b0.scale, b1.scale],
    }
}

#[inline]
pub(super) fn pq2_append_i8mm_pair_blocks(
    t0: &[super::Pq2Activation],
    t1: &[super::Pq2Activation],
    out: &mut Vec<super::Pq2I8mmPairBlock>,
) {
    // SAFETY: Baseline NEON is mandatory on `aarch64` targets and caller verified matching lengths.
    unsafe { append_pq2_i8mm_pair_blocks(t0, t1, out) };
}

#[inline]
pub(super) fn pq2_pack_i8mm_pair_blocks_into(
    t0: &[super::Pq2Activation],
    t1: &[super::Pq2Activation],
    out: &mut [super::Pq2I8mmPairBlock],
) {
    // SAFETY: Baseline NEON is mandatory on `aarch64` targets and caller verified matching lengths.
    unsafe { pack_pq2_i8mm_pair_blocks_into_neon(t0, t1, out) };
}

#[target_feature(enable = "neon")]
pub(super) fn append_pq2_i8mm_pair_blocks(
    t0: &[super::Pq2Activation],
    t1: &[super::Pq2Activation],
    out: &mut Vec<super::Pq2I8mmPairBlock>,
) {
    out.reserve(t0.len());
    for (b0, b1) in t0.iter().zip(t1.iter()) {
        out.push(pack_pq2_i8mm_pair_block(b0, b1));
    }
}

#[target_feature(enable = "neon")]
fn pack_pq2_i8mm_pair_blocks_into_neon(
    t0: &[super::Pq2Activation],
    t1: &[super::Pq2Activation],
    out: &mut [super::Pq2I8mmPairBlock],
) {
    for (dst, (b0, b1)) in out.iter_mut().zip(t0.iter().zip(t1.iter())) {
        *dst = pack_pq2_i8mm_pair_block(b0, b1);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "K-tiled register-resident 4x8 I8MM kernel preserves exact block_idx order without 32-register spills."
)]
#[target_feature(enable = "neon,i8mm")]
fn dot_scaled_8x8_chunks_i8mm<const FUSED: bool>(
    rows: [&[u8]; 8],
    chunks: &[[&[super::Pq2Activation]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vdupq_n_f32, vld1q_f32, vmax_u16, vmaxv_u16,
        vreinterpret_f16_u16,
    };
    const K_TILE: usize = 16;
    outputs.fill([[0.0_f32; 8]; 8]);
    let block_count = chunks[0][0].len();
    let mask = vdupq_n_u8(3);
    let mask_7fff = vdup_n_u16(0x7fff);
    let mut umax_scales = vdup_n_u16(0);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);

    for k_start in (0..block_count).step_by(K_TILE) {
        let k_end = (k_start + K_TILE).min(block_count);
        for row_half in 0..2 {
            let rbase = row_half * 4;
            for (chunk, out_chunk) in chunks.iter().zip(outputs.iter_mut()) {
                let out_halves = out_chunk.as_chunks_mut::<4>().0;
                let mut f_acc: [[core::arch::aarch64::float32x4_t; 2]; 4] = if k_start == 0 {
                    [[vdupq_n_f32(0.0); 2]; 4]
                } else {
                    std::array::from_fn(|r| {
                        let quads = out_halves[row_half][r].as_chunks::<4>().0;
                        [load_f32x4_neon(&quads[0]), load_f32x4_neon(&quads[1])]
                    })
                };
                for block_idx in k_start..k_end {
                    let blocks: [&[u8; 34]; 4] = [
                        &row_chunks[rbase][block_idx],
                        &row_chunks[rbase + 1][block_idx],
                        &row_chunks[rbase + 2][block_idx],
                        &row_chunks[rbase + 3][block_idx],
                    ];
                    if block_idx + 2 < k_end {
                        for block in &row_chunks[rbase..rbase + 4] {
                            prefetch_l1(block[block_idx + 2].as_ptr());
                        }
                        prefetch_pq2_tokens_block(chunk, block_idx + 1, k_end);
                    }
                    let scale_u16 = load_f16_scales_x4_pq2(blocks);
                    umax_scales = vmax_u16(umax_scales, vand_u16(scale_u16, mask_7fff));
                    let row_scales = vcvt_f32_f16(vreinterpret_f16_u16(scale_u16));

                    let a = [
                        &chunk[0][block_idx],
                        &chunk[1][block_idx],
                        &chunk[2][block_idx],
                        &chunk[3][block_idx],
                        &chunk[4][block_idx],
                        &chunk[5][block_idx],
                        &chunk[6][block_idx],
                        &chunk[7][block_idx],
                    ];
                    let planes: [&[i8; 128]; 8] = [
                        &a[0].values,
                        &a[1].values,
                        &a[2].values,
                        &a[3].values,
                        &a[4].values,
                        &a[5].values,
                        &a[6].values,
                        &a[7].values,
                    ];
                    let mut acc_lo = [vdupq_n_s32(0); 4];
                    let mut acc_hi = [vdupq_n_s32(0); 4];
                    for half in 0..2 {
                        let raw_rows = [
                            load_u8x16(&blocks[0][2..].as_chunks::<16>().0[half]),
                            load_u8x16(&blocks[1][2..].as_chunks::<16>().0[half]),
                            load_u8x16(&blocks[2][2..].as_chunks::<16>().0[half]),
                            load_u8x16(&blocks[3][2..].as_chunks::<16>().0[half]),
                        ];
                        accumulate_pq2_half_4x8_streaming_i8mm(
                            raw_rows,
                            planes,
                            half,
                            mask,
                            &mut acc_lo,
                            &mut acc_hi,
                        );
                    }

                    let sums_lo = load_s32x4(&[a[0].sum, a[1].sum, a[2].sum, a[3].sum]);
                    let sums_hi = load_s32x4(&[a[4].sum, a[5].sum, a[6].sum, a[7].sum]);
                    let scales_lo_arr = [a[0].scale, a[1].scale, a[2].scale, a[3].scale];
                    let scales_hi_arr = [a[4].scale, a[5].scale, a[6].scale, a[7].scale];
                    // SAFETY: fixed 4-element initialized arrays.
                    let act_scales_lo = unsafe { vld1q_f32(scales_lo_arr.as_ptr()) };
                    // SAFETY: fixed 4-element initialized array.
                    let act_scales_hi = unsafe { vld1q_f32(scales_hi_arr.as_ptr()) };

                    finish_reg_scaled_4x4_i8mm::<FUSED>(
                        acc_lo,
                        sums_lo,
                        row_scales,
                        act_scales_lo,
                        &mut f_acc,
                        0,
                    );
                    finish_reg_scaled_4x4_i8mm::<FUSED>(
                        acc_hi,
                        sums_hi,
                        row_scales,
                        act_scales_hi,
                        &mut f_acc,
                        1,
                    );
                }
                for (r, acc_pair) in f_acc.iter().enumerate() {
                    let quads = out_halves[row_half][r].as_chunks_mut::<4>().0;
                    store_f32x4_neon(acc_pair[0], &mut quads[0]);
                    store_f32x4_neon(acc_pair[1], &mut quads[1]);
                }
            }
        }
    }
    if vmaxv_u16(umax_scales) >= 0x7c00 {
        return None;
    }
    outputs
        .iter()
        .flatten()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(())
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_pq2_4rows_block_i8mm(
    half_chunks: [&[[u8; 34]]; 4],
    block_idx: usize,
    mask: uint8x16_t,
    mask_7fff: core::arch::aarch64::uint16x4_t,
    umax_scales: &mut core::arch::aarch64::uint16x4_t,
    out_weights: &mut [([int8x16_t; 2], [int8x16_t; 2]); 8],
    out_scale: &mut core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::{vand_u16, vcvt_f32_f16, vmax_u16, vreinterpret_f16_u16};
    let blocks: [&[u8; 34]; 4] = [
        &half_chunks[0][block_idx],
        &half_chunks[1][block_idx],
        &half_chunks[2][block_idx],
        &half_chunks[3][block_idx],
    ];
    let scale_u16 = load_f16_scales_x4_pq2(blocks);
    *umax_scales = vmax_u16(*umax_scales, vand_u16(scale_u16, mask_7fff));
    *out_scale = vcvt_f32_f16(vreinterpret_f16_u16(scale_u16));
    for half in 0..2 {
        let raw_rows = [
            load_u8x16(&blocks[0][2..].as_chunks::<16>().0[half]),
            load_u8x16(&blocks[1][2..].as_chunks::<16>().0[half]),
            load_u8x16(&blocks[2][2..].as_chunks::<16>().0[half]),
            load_u8x16(&blocks[3][2..].as_chunks::<16>().0[half]),
        ];
        let paired = pair_pq2_half(raw_rows);
        for plane in 0..4 {
            let (w01_lo, w01_hi, w23_lo, w23_hi) = unpack_pq2_paired_plane(paired, plane, mask);
            let slot = &mut out_weights[half * 4 + plane];
            slot.0 = [w01_lo, w23_lo];
            slot.1 = [w01_hi, w23_hi];
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_pq2_4rows_tile_i8mm<const K_TILE: usize>(
    half_chunks: [&[[u8; 34]]; 4],
    k_range: core::ops::Range<usize>,
    mask: uint8x16_t,
    mask_7fff: core::arch::aarch64::uint16x4_t,
    umax_scales: &mut core::arch::aarch64::uint16x4_t,
    tile_weights: &mut [[([int8x16_t; 2], [int8x16_t; 2]); 8]; K_TILE],
    tile_scales: &mut [core::arch::aarch64::float32x4_t; K_TILE],
) {
    let k_start = k_range.start;
    let k_end = k_range.end;
    let tile_len = k_end - k_start;
    for k_off in 0..tile_len {
        let block_idx = k_start + k_off;
        if block_idx + 2 < k_end {
            for row in &half_chunks {
                prefetch_l1(row[block_idx + 2].as_ptr());
            }
        }
        unpack_pq2_4rows_block_i8mm(
            half_chunks,
            block_idx,
            mask,
            mask_7fff,
            umax_scales,
            &mut tile_weights[k_off],
            &mut tile_scales[k_off],
        );
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_pq2_f_acc_4x8(
    out_half: &[[f32; 8]; 4],
    zero_init: bool,
) -> [[core::arch::aarch64::float32x4_t; 2]; 4] {
    use core::arch::aarch64::vdupq_n_f32;
    if zero_init {
        [[vdupq_n_f32(0.0); 2]; 4]
    } else {
        std::array::from_fn(|r| {
            let quads = out_half[r].as_chunks::<4>().0;
            [load_f32x4_neon(&quads[0]), load_f32x4_neon(&quads[1])]
        })
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_pq2_f_acc_4x8(
    f_acc: &[[core::arch::aarch64::float32x4_t; 2]; 4],
    out_half: &mut [[f32; 8]; 4],
) {
    for (acc_pair, out_row) in f_acc.iter().zip(out_half.iter_mut()) {
        let quads = out_row.as_chunks_mut::<4>().0;
        store_f32x4_neon(acc_pair[0], &mut quads[0]);
        store_f32x4_neon(acc_pair[1], &mut quads[1]);
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn pq2_4x_panel_8tok_i8mm_step<const FUSED: bool>(
    weights: &[([int8x16_t; 2], [int8x16_t; 2]); 8],
    panels: &[&[super::Pq2I8mmPairBlock]; 4],
    block_idx: usize,
    row_scales: core::arch::aarch64::float32x4_t,
    f_acc: &mut [[core::arch::aarch64::float32x4_t; 2]; 4],
) {
    let active = panels.map(|pair| &pair[block_idx]);
    let mut dots = [[vdupq_n_s32(0); 4]; 2];
    for (index, &([w01_lo, w23_lo], [w01_hi, w23_hi])) in weights.iter().enumerate() {
        for (quad, pair) in dots.iter_mut().zip(active.as_chunks::<2>().0) {
            for (lane, panel) in pair.iter().enumerate() {
                let (low, high) = &panel.planes[index];
                let lo = load_s8x16(low);
                let hi = load_s8x16(high);
                quad[lane] = smmla_s32(smmla_s32(quad[lane], w01_lo, lo), w01_hi, hi);
                quad[lane + 2] = smmla_s32(smmla_s32(quad[lane + 2], w23_lo, lo), w23_hi, hi);
            }
        }
    }
    for (quad, [a, b]) in active.as_chunks::<2>().0.iter().enumerate() {
        let sums = load_s32x4(&[a.sums[0], a.sums[1], b.sums[0], b.sums[1]]);
        let scales = load_f32x4_neon(&[a.scales[0], a.scales[1], b.scales[0], b.scales[1]]);
        finish_reg_scaled_4x4_i8mm::<FUSED>(dots[quad], sums, row_scales, scales, f_acc, quad);
    }
}

// A register contains [r0*t0, r0*t1, r1*t0, r1*t1] throughout K. Start
// each row pair with the negative token sums. SMMLA and NEON integer negation
// wrap modulo 2^32, so this also preserves arbitrary caller-supplied sums.
#[inline]
#[target_feature(enable = "neon")]
fn pq2_panel_bias([left, right]: [i32; 2]) -> [int32x4_t; 2] {
    [vnegq_s32(load_s32x4(&[left, right, left, right])); 2]
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn pq2_accumulate_plane<const SPLIT: bool>(
    dots: &mut [int32x4_t; 2],
    partial: &mut [int32x4_t; 2],
    (w01_lo, w01_hi, w23_lo, w23_hi): (int8x16_t, int8x16_t, int8x16_t, int8x16_t),
    (lo, hi): (int8x16_t, int8x16_t),
) {
    dots[0] = smmla_s32(dots[0], w01_lo, lo);
    dots[1] = smmla_s32(dots[1], w23_lo, lo);
    // Two tokens otherwise leave just two independent instruction chains.
    let dst = if SPLIT { partial } else { dots };
    dst[0] = smmla_s32(dst[0], w01_hi, hi);
    dst[1] = smmla_s32(dst[1], w23_hi, hi);
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn pq2_stream_panel_dots<const PAIRS: usize, const HAS_ODD: bool>(
    blocks: [&[u8; 34]; 4],
    active: [&super::Pq2I8mmPairBlock; PAIRS],
    tail: &[super::Pq2Activation],
    k: usize,
) -> ([[int32x4_t; 2]; PAIRS], [int32x4_t; 2]) {
    let mut dots = active.map(|panel| pq2_panel_bias(panel.sums));
    let mut odd_dots = if HAS_ODD {
        pq2_panel_bias([tail[k].sum, 0])
    } else {
        [vdupq_n_s32(0); 2]
    };
    let mut partial = [vdupq_n_s32(0); 2];
    let mask = vdupq_n_u8(3);
    for half in 0..2 {
        let paired =
            pair_pq2_half(blocks.map(|block| load_u8x16(&block[2..].as_chunks::<16>().0[half])));
        for plane in 0..4 {
            let weights = unpack_pq2_paired_plane(paired, plane, mask);
            let index = half * 4 + plane;
            for (acc, panel) in dots.iter_mut().zip(active) {
                let (low, high) = &panel.planes[index];
                let values = (load_s8x16(low), load_s8x16(high));
                if PAIRS == 1 {
                    pq2_accumulate_plane::<true>(acc, &mut partial, weights, values);
                } else {
                    pq2_accumulate_plane::<false>(acc, &mut partial, weights, values);
                }
            }
            if HAS_ODD {
                let values = odd_s8_lo_hi(plane_s8x16(&tail[k].values, index));
                pq2_accumulate_plane::<false>(&mut odd_dots, &mut partial, weights, values);
            }
        }
    }
    if PAIRS == 1 {
        for (dot, extra) in dots[0].iter_mut().zip(partial) {
            *dot = vaddq_s32(*dot, extra);
        }
    }
    (dots, odd_dots)
}

#[inline]
#[target_feature(enable = "neon")]
fn pq2_scale_panel<const FUSED: bool>(
    sums: &mut [core::arch::aarch64::float32x4_t; 2],
    dots: [int32x4_t; 2],
    rows: [core::arch::aarch64::float32x4_t; 2],
    scales: [f32; 2],
) {
    use core::arch::aarch64::{vcvtq_f32_s32, vmulq_f32};
    let tokens = load_f32x2_dup_neon(&scales);
    for ((sum, dot), row) in sums.iter_mut().zip(dots).zip(rows) {
        *sum = f32x4_scale_step::<FUSED>(*sum, vmulq_f32(tokens, row), vcvtq_f32_s32(dot));
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn store_pq2_panel<const ODD: bool>(
    sums: [core::arch::aarch64::float32x4_t; 2],
    output: &mut [[f32; 8]; 8],
    half: usize,
    pair: usize,
) {
    for (index, sum) in sums.into_iter().enumerate() {
        let mut lanes = [0.0; 4];
        store_f32x4_neon(sum, &mut lanes);
        let first = 4 * half + 2 * index;
        if ODD {
            // Keep the inactive lane at the caller's initialized positive zero.
            output[first][2 * pair] = lanes[0];
            output[first + 1][2 * pair] = lanes[2];
        } else {
            output[first][2 * pair..2 * pair + 2].copy_from_slice(&lanes[..2]);
            output[first + 1][2 * pair..2 * pair + 2].copy_from_slice(&lanes[2..]);
        }
    }
}

// Decode each packed weight plane exactly once and consume it immediately.
// Short verification tails use the same stream as the 8/16-token prefill
// tiles. No expanded weight block or K tile is materialized for these shapes.
#[target_feature(enable = "neon,i8mm")]
fn dot_scaled_8x8_stream_panels_i8mm<const FUSED: bool, const PAIRS: usize, const HAS_ODD: bool>(
    rows: [&[u8]; 8],
    panels: &[&[super::Pq2I8mmPairBlock]; PAIRS],
    tail: &[super::Pq2Activation],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vdupq_n_f32, vmax_u16, vmaxv_u16, vreinterpret_f16_u16,
        vzip1q_f32, vzip2q_f32,
    };
    let count = panels[0].len();
    let rows = rows.map(|row| row.as_chunks::<34>().0);
    let mut max_scale = vdup_n_u16(0);
    for (half, group) in rows.as_chunks::<4>().0.iter().enumerate() {
        let mut sums = [[vdupq_n_f32(0.0); 2]; PAIRS];
        let mut odd_sums = [vdupq_n_f32(0.0); 2];
        for k in 0..count {
            prefetch_row_blocks(group, k, count);
            if k + 2 < count {
                for panel in panels {
                    let ptr = panel[k + 2].planes.as_ptr().cast::<u8>();
                    prefetch_l1(ptr);
                    prefetch_l1(ptr.wrapping_add(128));
                    prefetch_l1(ptr.wrapping_add(256));
                }
                if HAS_ODD {
                    let tail_ptr = tail[k + 2].values.as_ptr().cast::<u8>();
                    prefetch_l1(tail_ptr);
                    prefetch_l1(tail_ptr.wrapping_add(64));
                }
            }
            let blocks = group.map(|row| &row[k]);
            let bits = load_f16_scales_x4_pq2(blocks);
            max_scale = vmax_u16(max_scale, vand_u16(bits, vdup_n_u16(0x7fff)));
            let active = panels.map(|pair| &pair[k]);
            let (dots, odd_dots) = pq2_stream_panel_dots::<PAIRS, HAS_ODD>(blocks, active, tail, k);
            let scales = vcvt_f32_f16(vreinterpret_f16_u16(bits));
            let paired = [vzip1q_f32(scales, scales), vzip2q_f32(scales, scales)];
            for ((acc, dot), panel) in sums.iter_mut().zip(dots).zip(active) {
                pq2_scale_panel::<FUSED>(acc, dot, paired, panel.scales);
            }
            if HAS_ODD {
                pq2_scale_panel::<FUSED>(&mut odd_sums, odd_dots, paired, [tail[k].scale, 0.0]);
            }
        }
        if !projection_quads_finite(sums.as_flattened())
            || (HAS_ODD && !projection_quads_finite(&odd_sums))
        {
            return None;
        }
        for (pair, acc) in sums.into_iter().enumerate() {
            store_pq2_panel::<false>(acc, &mut outputs[pair / 4], half, pair % 4);
        }
        if HAS_ODD {
            store_pq2_panel::<true>(odd_sums, &mut outputs[PAIRS / 4], half, PAIRS % 4);
        }
    }
    (vmaxv_u16(max_scale) < 0x7c00).then_some(())
}

#[target_feature(enable = "neon,i8mm")]
fn dot_scaled_8x8_chunks_panels_i8mm<const FUSED: bool>(
    rows: [&[u8]; 8],
    panels: &[[&[super::Pq2I8mmPairBlock]; 4]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    match panels.len() {
        1 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 4, false>(
            rows,
            panels.as_flattened().first_chunk()?,
            &[],
            outputs,
        ),
        // Two 8-token chunks (N = 16) overflow the 32 architectural V-regs if streamed
        // simultaneously (16 sums + 16 dots + scales/weights > 32). Route through the
        // K-tiled kernel so each 4-pair pass keeps only 8 f_acc + 8 dots live.
        _ => dot_scaled_8x8_tiled_panels_i8mm::<FUSED>(rows, panels, outputs),
    }
}

#[target_feature(enable = "neon,i8mm")]
fn dot_scaled_8x8_tiled_panels_i8mm<const FUSED: bool>(
    rows: [&[u8]; 8],
    panels: &[[&[super::Pq2I8mmPairBlock]; 4]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vdup_n_u16, vdupq_n_f32, vdupq_n_s8, vmaxv_u16};
    const K_TILE: usize = 8;
    let block_count = panels[0][0].len();
    if block_count == 0 {
        outputs.fill([[0.0_f32; 8]; 8]);
        return Some(());
    }
    let mask = vdupq_n_u8(3);
    let mask_7fff = vdup_n_u16(0x7fff);
    let mut umax_scales = vdup_n_u16(0);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);

    for k_start in (0..block_count).step_by(K_TILE) {
        let k_end = (k_start + K_TILE).min(block_count);
        let tile_len = k_end - k_start;

        for row_half in 0..2 {
            let rbase = row_half * 4;
            let half_chunks: [&[[u8; 34]]; 4] = [
                row_chunks[rbase],
                row_chunks[rbase + 1],
                row_chunks[rbase + 2],
                row_chunks[rbase + 3],
            ];
            let mut tile_scales = [vdupq_n_f32(0.0); K_TILE];
            let mut tile_weights = [[([vdupq_n_s8(0); 2], [vdupq_n_s8(0); 2]); 8]; K_TILE];
            unpack_pq2_4rows_tile_i8mm::<K_TILE>(
                half_chunks,
                k_start..k_end,
                mask,
                mask_7fff,
                &mut umax_scales,
                &mut tile_weights,
                &mut tile_scales,
            );

            for (chunk_panels, out_chunk) in panels.iter().zip(outputs.iter_mut()) {
                let out_halves = out_chunk.as_chunks_mut::<4>().0;
                let mut f_acc = load_pq2_f_acc_4x8(&out_halves[row_half], k_start == 0);
                for k_off in 0..tile_len {
                    let block_idx = k_start + k_off;
                    if block_idx + 2 < k_end {
                        for pair_slice in chunk_panels {
                            let ptr = pair_slice[block_idx + 2].planes.as_ptr().cast::<u8>();
                            prefetch_l1(ptr);
                            prefetch_l1(ptr.wrapping_add(128));
                            prefetch_l1(ptr.wrapping_add(256));
                        }
                    }
                    pq2_4x_panel_8tok_i8mm_step::<FUSED>(
                        &tile_weights[k_off],
                        chunk_panels,
                        block_idx,
                        tile_scales[k_off],
                        &mut f_acc,
                    );
                }
                if k_end == block_count && !projection_quads_finite(f_acc.as_flattened()) {
                    return None;
                }
                store_pq2_f_acc_4x8(&f_acc, &mut out_halves[row_half]);
            }
        }
    }
    (vmaxv_u16(umax_scales) < 0x7c00).then_some(())
}

#[inline]
pub(super) fn pq2_detected_dot_scaled_8x9_with_panels<const FUSED: bool>(
    detected: super::Pq2Dotprod,
    rows: [&[u8]; 8],
    panels: &[&[super::Pq2I8mmPairBlock]; 4],
    odd_token: &[super::Pq2Activation],
    outputs: &mut [[[f32; 8]; 8]; 2],
) -> Option<()> {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was enabled after CPU/OS I8MM detection, and
        // the safe parent checked row/panel/tail extents and finite activation scales.
        unsafe {
            dot_scaled_8x8_stream_panels_i8mm::<FUSED, 4, true>(rows, panels, odd_token, outputs)
        }
    } else {
        None
    }
}

#[inline]
pub(super) fn pq2_detected_dot_scaled_8x8_chunks_with_panels<const FUSED: bool>(
    detected: super::Pq2Dotprod,
    rows: [&[u8]; 8],
    chunks: &[[&[super::Pq2Activation]; 8]],
    panels: &[[&[super::Pq2I8mmPairBlock]; 4]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was enabled after CPU/OS I8MM detection, and
        // the safe parent checked chunk/panel extents and finite activation scales.
        unsafe { dot_scaled_8x8_chunks_panels_i8mm::<FUSED>(rows, panels, outputs) }
    } else {
        // SAFETY: Constructing the unforgeable `Pq2Dotprod` verified CPU/OS
        // `dotprod` support, and the safe parent checked all slice invariants.
        unsafe { dot_scaled_8x8_chunks_dotprod::<FUSED>(rows, chunks, outputs) }
    }
}

#[target_feature(enable = "neon,dotprod")]
fn dot_scaled_8x8_chunks_dotprod<const FUSED: bool>(
    rows: [&[u8]; 8],
    chunks: &[[&[super::Pq2Activation]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::vld1q_f32;
    outputs.fill([[0.0_f32; 8]; 8]);
    let block_count = chunks[0][0].len();
    let mask = vdupq_n_u8(3);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);

    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = widen_row_scales_f16(&blocks)?;

        for (row_half, half_scales_arr) in row_scales.iter().enumerate() {
            let rbase = row_half * 4;
            let (r0_h0, r0_h1) = load_pq2_block_halves(blocks[rbase]);
            let (r1_h0, r1_h1) = load_pq2_block_halves(blocks[rbase + 1]);
            let (r2_h0, r2_h1) = load_pq2_block_halves(blocks[rbase + 2]);
            let (r3_h0, r3_h1) = load_pq2_block_halves(blocks[rbase + 3]);
            let raw_halves = [[r0_h0, r1_h0, r2_h0, r3_h0], [r0_h1, r1_h1, r2_h1, r3_h1]];
            for (chunk, out_chunk) in chunks.iter().zip(outputs.iter_mut()) {
                if row_half == 0 {
                    prefetch_pq2_tokens_block(chunk, block_idx, block_count);
                }
                let a = [
                    &chunk[0][block_idx],
                    &chunk[1][block_idx],
                    &chunk[2][block_idx],
                    &chunk[3][block_idx],
                    &chunk[4][block_idx],
                    &chunk[5][block_idx],
                    &chunk[6][block_idx],
                    &chunk[7][block_idx],
                ];
                let quads = [
                    (
                        [&a[0].values, &a[1].values, &a[2].values, &a[3].values],
                        load_s32x4(&[a[0].sum, a[1].sum, a[2].sum, a[3].sum]),
                        [a[0].scale, a[1].scale, a[2].scale, a[3].scale],
                    ),
                    (
                        [&a[4].values, &a[5].values, &a[6].values, &a[7].values],
                        load_s32x4(&[a[4].sum, a[5].sum, a[6].sum, a[7].sum]),
                        [a[4].scale, a[5].scale, a[6].scale, a[7].scale],
                    ),
                ];
                let out_halves = out_chunk.as_chunks_mut::<4>().0;
                for (tok_quad, (planes, sums_vec, scales_arr)) in quads.into_iter().enumerate() {
                    let mut acc = [[vdupq_n_s32(0); 4]; 4];
                    for (half, &raw_rows) in raw_halves.iter().enumerate() {
                        let plane_base = half * 4;
                        for plane in 0..4 {
                            let chunk_idx = plane_base + plane;
                            let a0 = plane_s8x16(planes[0], chunk_idx);
                            let a1 = plane_s8x16(planes[1], chunk_idx);
                            let a2 = plane_s8x16(planes[2], chunk_idx);
                            let a3 = plane_s8x16(planes[3], chunk_idx);
                            for r in 0..4 {
                                let w = unpack_pq2_plane_s8(raw_rows[r], plane, mask);
                                acc[r][0] = vdotq_s32(acc[r][0], w, a0);
                                acc[r][1] = vdotq_s32(acc[r][1], w, a1);
                                acc[r][2] = vdotq_s32(acc[r][2], w, a2);
                                acc[r][3] = vdotq_s32(acc[r][3], w, a3);
                            }
                        }
                    }
                    // SAFETY: `scales_arr` is an initialized 4-element `f32` array.
                    let act_scales = unsafe { vld1q_f32(scales_arr.as_ptr()) };
                    for r in 0..4 {
                        let reduced = vsubq_s32(
                            reduce4_s32x4_addp(acc[r][0], acc[r][1], acc[r][2], acc[r][3]),
                            sums_vec,
                        );
                        let row_quads = out_halves[row_half][r].as_chunks_mut::<4>().0;
                        update_scaled_row4::<FUSED>(
                            reduced,
                            half_scales_arr[r],
                            act_scales,
                            &mut row_quads[tok_quad],
                        );
                    }
                }
            }
        }
    }
    outputs
        .iter()
        .flatten()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(())
}

#[inline]
pub(super) fn pq2_detected_dot_scaled_8x8_chunks<const FUSED: bool>(
    detected: super::Pq2Dotprod,
    rows: [&[u8]; 8],
    chunks: &[[&[super::Pq2Activation]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was enabled after CPU/OS I8MM detection, and
        // the safe parent checked chunk extents and finite activation scales.
        unsafe { dot_scaled_8x8_chunks_i8mm::<FUSED>(rows, chunks, outputs) }
    } else {
        // SAFETY: Constructing the unforgeable `Pq2Dotprod` verified CPU/OS
        // `dotprod` support, and the safe parent checked all slice invariants.
        unsafe { dot_scaled_8x8_chunks_dotprod::<FUSED>(rows, chunks, outputs) }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn f32x4_scale_step<const FUSED: bool>(
    cur: core::arch::aarch64::float32x4_t,
    d: core::arch::aarch64::float32x4_t,
    dots: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{vaddq_f32, vfmaq_f32, vmulq_f32};
    if FUSED {
        vfmaq_f32(cur, d, dots)
    } else {
        vaddq_f32(cur, vmulq_f32(d, dots))
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm,dotprod")]
fn pq2_4x_pairs_block_i8mm<const PAIRS: usize, const HAS_ODD: bool>(
    blocks: [&[u8; 34]; 4],
    tokens: &[&[super::Pq2Activation]],
    block_idx: usize,
    mask: uint8x16_t,
) -> ([[int32x4_t; 2]; PAIRS], [int32x4_t; 4]) {
    let mut acc_pair = [[vdupq_n_s32(0); 2]; PAIRS];
    let mut acc_odd = [vdupq_n_s32(0); 4];
    for half in 0..2 {
        let raw_rows = [
            load_u8x16(&blocks[0][2..].as_chunks::<16>().0[half]),
            load_u8x16(&blocks[1][2..].as_chunks::<16>().0[half]),
            load_u8x16(&blocks[2][2..].as_chunks::<16>().0[half]),
            load_u8x16(&blocks[3][2..].as_chunks::<16>().0[half]),
        ];
        let plane_base = half * 4;
        for plane in 0..4 {
            let chunk = plane_base + plane;
            let w0 = unpack_pq2_plane_s8(raw_rows[0], plane, mask);
            let w1 = unpack_pq2_plane_s8(raw_rows[1], plane, mask);
            let w2 = unpack_pq2_plane_s8(raw_rows[2], plane, mask);
            let w3 = unpack_pq2_plane_s8(raw_rows[3], plane, mask);
            if HAS_ODD {
                let a_odd = plane_s8x16(&tokens[PAIRS * 2][block_idx].values, chunk);
                acc_odd[0] = vdotq_s32(acc_odd[0], w0, a_odd);
                acc_odd[1] = vdotq_s32(acc_odd[1], w1, a_odd);
                acc_odd[2] = vdotq_s32(acc_odd[2], w2, a_odd);
                acc_odd[3] = vdotq_s32(acc_odd[3], w3, a_odd);
            }
            if PAIRS > 0 {
                let (w01_lo, w01_hi) = pair_s8_lo_hi(w0, w1);
                let (w23_lo, w23_hi) = pair_s8_lo_hi(w2, w3);
                for (p, pair_acc) in acc_pair.iter_mut().enumerate() {
                    let a0 = plane_s8x16(&tokens[2 * p][block_idx].values, chunk);
                    let a1 = plane_s8x16(&tokens[2 * p + 1][block_idx].values, chunk);
                    let (a_lo, a_hi) = pair_s8_lo_hi(a0, a1);
                    pair_acc[0] = smmla_s32(smmla_s32(pair_acc[0], w01_lo, a_lo), w01_hi, a_hi);
                    pair_acc[1] = smmla_s32(smmla_s32(pair_acc[1], w23_lo, a_lo), w23_hi, a_hi);
                }
            }
        }
    }
    (acc_pair, acc_odd)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn pq2_4x_pair_scale_update<const FUSED: bool>(
    acc_pair: [int32x4_t; 2],
    t0: &super::Pq2Activation,
    t1: &super::Pq2Activation,
    rs01: core::arch::aarch64::float32x4_t,
    rs23: core::arch::aarch64::float32x4_t,
    dst01: &mut core::arch::aarch64::float32x4_t,
    dst23: &mut core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::{vcvtq_f32_s32, vmulq_f32};
    let sums_01 = load_s32x4(&[t0.sum, t1.sum, t0.sum, t1.sum]);
    let act_scales_01 = load_f32x4_neon(&[t0.scale, t1.scale, t0.scale, t1.scale]);
    let d01 = vmulq_f32(rs01, act_scales_01);
    let d23 = vmulq_f32(rs23, act_scales_01);
    let dots01 = vcvtq_f32_s32(vsubq_s32(acc_pair[0], sums_01));
    let dots23 = vcvtq_f32_s32(vsubq_s32(acc_pair[1], sums_01));
    *dst01 = f32x4_scale_step::<FUSED>(*dst01, d01, dots01);
    *dst23 = f32x4_scale_step::<FUSED>(*dst23, d23, dots23);
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn pq2_4x_odd_scale_update<const FUSED: bool>(
    acc_odd: [int32x4_t; 4],
    t_odd: &super::Pq2Activation,
    rs_vec: core::arch::aarch64::float32x4_t,
    dst_odd: &mut core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};
    let d_odd = vmulq_f32(rs_vec, vdupq_n_f32(t_odd.scale));
    let reduced = vsubq_s32(
        reduce4_s32x4_addp(acc_odd[0], acc_odd[1], acc_odd[2], acc_odd[3]),
        vdupq_n_s32(t_odd.sum),
    );
    let dots_odd = vcvtq_f32_s32(reduced);
    *dst_odd = f32x4_scale_step::<FUSED>(*dst_odd, d_odd, dots_odd);
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn dot_scaled_8x_pairs_reg_i8mm<const FUSED: bool, const PAIRS: usize, const HAS_ODD: bool>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vdupq_n_f32, vzip1q_f32, vzip2q_f32};
    let block_count = tokens[0].len();
    let mask = vdupq_n_u8(3);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut pair_acc = [[[vdupq_n_f32(0.0); 2]; PAIRS]; 2];
    let mut odd_acc = [vdupq_n_f32(0.0); 2];

    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        prefetch_pq2_tokens_block(tokens, block_idx, block_count);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = widen_row_scales_f16(&blocks)?;
        for (row_half, half_scales_arr) in row_scales.iter().enumerate() {
            let rbase = row_half * 4;
            let half_blocks = [
                blocks[rbase],
                blocks[rbase + 1],
                blocks[rbase + 2],
                blocks[rbase + 3],
            ];
            let (acc_pair, acc_odd) =
                pq2_4x_pairs_block_i8mm::<PAIRS, HAS_ODD>(half_blocks, tokens, block_idx, mask);
            let rs_vec = load_f32x4_neon(half_scales_arr);
            let rs01 = vzip1q_f32(rs_vec, rs_vec);
            let rs23 = vzip2q_f32(rs_vec, rs_vec);
            for p in 0..PAIRS {
                let [mut dst01, mut dst23] = pair_acc[row_half][p];
                pq2_4x_pair_scale_update::<FUSED>(
                    acc_pair[p],
                    &tokens[2 * p][block_idx],
                    &tokens[2 * p + 1][block_idx],
                    rs01,
                    rs23,
                    &mut dst01,
                    &mut dst23,
                );
                pair_acc[row_half][p] = [dst01, dst23];
            }
            if HAS_ODD {
                pq2_4x_odd_scale_update::<FUSED>(
                    acc_odd,
                    &tokens[PAIRS * 2][block_idx],
                    rs_vec,
                    &mut odd_acc[row_half],
                );
            }
        }
    }

    *out = [[0.0_f32; 8]; 8];
    for row_half in 0..2 {
        let rbase = row_half * 4;
        for p in 0..PAIRS {
            let mut v01 = [0.0_f32; 4];
            let mut v23 = [0.0_f32; 4];
            store_f32x4_neon(pair_acc[row_half][p][0], &mut v01);
            store_f32x4_neon(pair_acc[row_half][p][1], &mut v23);
            out[rbase][2 * p] = v01[0];
            out[rbase][2 * p + 1] = v01[1];
            out[rbase + 1][2 * p] = v01[2];
            out[rbase + 1][2 * p + 1] = v01[3];
            out[rbase + 2][2 * p] = v23[0];
            out[rbase + 2][2 * p + 1] = v23[1];
            out[rbase + 3][2 * p] = v23[2];
            out[rbase + 3][2 * p + 1] = v23[3];
        }
        if HAS_ODD {
            let mut vo = [0.0_f32; 4];
            store_f32x4_neon(odd_acc[row_half], &mut vo);
            for r in 0..4 {
                out[rbase + r][PAIRS * 2] = vo[r];
            }
        }
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn dot_scaled_8x_pairs_stack_i8mm<const FUSED: bool, const PAIRS: usize, const HAS_ODD: bool>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vzip1q_f32, vzip2q_f32};
    let block_count = tokens[0].len();
    let mask = vdupq_n_u8(3);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut pair_buf = [[[[0.0_f32; 4]; 2]; PAIRS]; 2];
    let mut odd_buf = [[0.0_f32; 4]; 2];

    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        prefetch_pq2_tokens_block(tokens, block_idx, block_count);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = widen_row_scales_f16(&blocks)?;
        for (row_half, half_scales_arr) in row_scales.iter().enumerate() {
            let rbase = row_half * 4;
            let half_blocks = [
                blocks[rbase],
                blocks[rbase + 1],
                blocks[rbase + 2],
                blocks[rbase + 3],
            ];
            let (acc_pair, acc_odd) =
                pq2_4x_pairs_block_i8mm::<PAIRS, HAS_ODD>(half_blocks, tokens, block_idx, mask);
            let rs_vec = load_f32x4_neon(half_scales_arr);
            let rs01 = vzip1q_f32(rs_vec, rs_vec);
            let rs23 = vzip2q_f32(rs_vec, rs_vec);
            for p in 0..PAIRS {
                let mut dst01 = load_f32x4_neon(&pair_buf[row_half][p][0]);
                let mut dst23 = load_f32x4_neon(&pair_buf[row_half][p][1]);
                pq2_4x_pair_scale_update::<FUSED>(
                    acc_pair[p],
                    &tokens[2 * p][block_idx],
                    &tokens[2 * p + 1][block_idx],
                    rs01,
                    rs23,
                    &mut dst01,
                    &mut dst23,
                );
                store_f32x4_neon(dst01, &mut pair_buf[row_half][p][0]);
                store_f32x4_neon(dst23, &mut pair_buf[row_half][p][1]);
            }
            if HAS_ODD {
                let mut dst_odd = load_f32x4_neon(&odd_buf[row_half]);
                pq2_4x_odd_scale_update::<FUSED>(
                    acc_odd,
                    &tokens[PAIRS * 2][block_idx],
                    rs_vec,
                    &mut dst_odd,
                );
                store_f32x4_neon(dst_odd, &mut odd_buf[row_half]);
            }
        }
    }

    *out = [[0.0_f32; 8]; 8];
    for row_half in 0..2 {
        let rbase = row_half * 4;
        for p in 0..PAIRS {
            let v01 = pair_buf[row_half][p][0];
            let v23 = pair_buf[row_half][p][1];
            out[rbase][2 * p] = v01[0];
            out[rbase][2 * p + 1] = v01[1];
            out[rbase + 1][2 * p] = v01[2];
            out[rbase + 1][2 * p + 1] = v01[3];
            out[rbase + 2][2 * p] = v23[0];
            out[rbase + 2][2 * p + 1] = v23[1];
            out[rbase + 3][2 * p] = v23[2];
            out[rbase + 3][2 * p + 1] = v23[3];
        }
        if HAS_ODD {
            for r in 0..4 {
                out[rbase + r][PAIRS * 2] = odd_buf[row_half][r];
            }
        }
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn dot_scaled_8x_tokens_i8mm<const FUSED: bool>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => dot_scaled_8x_1_dotprod::<FUSED>(rows, tokens[0], out),
        2 => dot_scaled_8x_pairs_reg_i8mm::<FUSED, 1, false>(rows, tokens, out),
        3 => dot_scaled_8x_pairs_reg_i8mm::<FUSED, 1, true>(rows, tokens, out),
        4 => dot_scaled_8x_pairs_reg_i8mm::<FUSED, 2, false>(rows, tokens, out),
        5 => dot_scaled_8x_pairs_stack_i8mm::<FUSED, 2, true>(rows, tokens, out),
        6 => dot_scaled_8x_pairs_stack_i8mm::<FUSED, 3, false>(rows, tokens, out),
        7 => dot_scaled_8x_pairs_stack_i8mm::<FUSED, 3, true>(rows, tokens, out),
        8 => dot_scaled_8x_pairs_stack_i8mm::<FUSED, 4, false>(rows, tokens, out),
        _ => None,
    }
}

// A singleton prompt tail has the same dot and scale contract as decode.
// Publish the completed row values only after the decode kernel succeeds.
#[inline]
fn singleton_columns(column: [f32; 8]) -> [[f32; 8]; 8] {
    column.map(|value| [value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
}

#[target_feature(enable = "neon,dotprod")]
fn dot_scaled_8x_1_dotprod<const FUSED: bool>(
    rows: [&[u8]; 8],
    activation: &[super::Pq2Activation],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    *out = singleton_columns(pq2_scaled_8rows_asm::<FUSED>(rows, activation)?);
    Some(())
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn pq2_4x_n_block_dotprod<const N: usize>(
    raw_halves: [&[u8; 34]; 4],
    tokens: &[&[super::Pq2Activation]],
    block_idx: usize,
    mask: uint8x16_t,
) -> [int32x4_t; 4] {
    let zero = vdupq_n_s32(0);
    let mut acc = [[zero; N]; 4];
    for half in 0..2 {
        let raw_rows = [
            load_u8x16(&raw_halves[0][2..].as_chunks::<16>().0[half]),
            load_u8x16(&raw_halves[1][2..].as_chunks::<16>().0[half]),
            load_u8x16(&raw_halves[2][2..].as_chunks::<16>().0[half]),
            load_u8x16(&raw_halves[3][2..].as_chunks::<16>().0[half]),
        ];
        let plane_base = half * 4;
        for plane in 0..4 {
            let chunk = plane_base + plane;
            let acts: [int8x16_t; N] =
                std::array::from_fn(|t| plane_s8x16(&tokens[t][block_idx].values, chunk));
            for (r, &raw_row) in raw_rows.iter().enumerate() {
                let w = unpack_pq2_plane_s8(raw_row, plane, mask);
                for (t, &a) in acts.iter().enumerate() {
                    acc[r][t] = vdotq_s32(acc[r][t], w, a);
                }
            }
        }
    }
    let sums_arr: [i32; 4] =
        std::array::from_fn(|t| if t < N { tokens[t][block_idx].sum } else { 0 });
    let sums_vec = load_s32x4(&sums_arr);
    std::array::from_fn(|r| {
        let v0 = acc[r][0];
        let v1 = acc[r].get(1).copied().unwrap_or(zero);
        let v2 = acc[r].get(2).copied().unwrap_or(zero);
        let v3 = acc[r].get(3).copied().unwrap_or(zero);
        vsubq_s32(reduce4_s32x4_addp(v0, v1, v2, v3), sums_vec)
    })
}

#[target_feature(enable = "neon,dotprod")]
fn dot_scaled_8x_quad_dotprod<const FUSED: bool, const N_TOK: usize>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};
    let block_count = tokens[0].len();
    let mask = vdupq_n_u8(3);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        prefetch_pq2_tokens_block(tokens, block_idx, block_count);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = widen_row_scales_f16(&blocks)?;
        let act_scales_arr: [f32; 4] = std::array::from_fn(|t| {
            if t < N_TOK {
                tokens[t][block_idx].scale
            } else {
                0.0
            }
        });
        let act_scales = load_f32x4_neon(&act_scales_arr);
        for (row_half, half_scales_arr) in row_scales.iter().enumerate() {
            let rbase = row_half * 4;
            let half_blocks = [
                blocks[rbase],
                blocks[rbase + 1],
                blocks[rbase + 2],
                blocks[rbase + 3],
            ];
            let dots =
                pq2_4x_n_block_dotprod::<N_TOK>(half_blocks, &tokens[..N_TOK], block_idx, mask);
            for (r, (&dot_vec, &row_scale)) in dots.iter().zip(half_scales_arr.iter()).enumerate() {
                let d = vmulq_f32(vdupq_n_f32(row_scale), act_scales);
                let floats = vcvtq_f32_s32(dot_vec);
                f_acc[row_half][r] = f32x4_scale_step::<FUSED>(f_acc[row_half][r], d, floats);
            }
        }
    }
    *out = [[0.0_f32; 8]; 8];
    for (row_half, half_acc) in f_acc.iter().enumerate() {
        let rbase = row_half * 4;
        for (r, &vec) in half_acc.iter().enumerate() {
            let mut tmp = [0.0_f32; 4];
            store_f32x4_neon(vec, &mut tmp);
            out[rbase + r][..N_TOK].copy_from_slice(&tmp[..N_TOK]);
        }
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[target_feature(enable = "neon,dotprod")]
fn dot_scaled_8x_oct_dotprod<const FUSED: bool, const TAIL_TOK: usize>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    *out = [[0.0_f32; 8]; 8];
    let block_count = tokens[0].len();
    let mask = vdupq_n_u8(3);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        prefetch_pq2_tokens_block(tokens, block_idx, block_count);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = widen_row_scales_f16(&blocks)?;
        let act_lo_arr: [f32; 4] = std::array::from_fn(|t| tokens[t][block_idx].scale);
        let act_hi_arr: [f32; 4] = std::array::from_fn(|t| {
            if t < TAIL_TOK {
                tokens[4 + t][block_idx].scale
            } else {
                0.0
            }
        });
        let act_lo = load_f32x4_neon(&act_lo_arr);
        let act_hi = load_f32x4_neon(&act_hi_arr);
        for (row_half, half_scales_arr) in row_scales.iter().enumerate() {
            let rbase = row_half * 4;
            let half_blocks = [
                blocks[rbase],
                blocks[rbase + 1],
                blocks[rbase + 2],
                blocks[rbase + 3],
            ];
            let dots_lo = pq2_4x_n_block_dotprod::<4>(half_blocks, &tokens[..4], block_idx, mask);
            for (r, (&dot_vec, &row_scale)) in
                dots_lo.iter().zip(half_scales_arr.iter()).enumerate()
            {
                let quads = out[rbase + r].as_chunks_mut::<4>().0;
                update_scaled_row4::<FUSED>(dot_vec, row_scale, act_lo, &mut quads[0]);
            }
            let dots_hi = pq2_4x_n_block_dotprod::<TAIL_TOK>(
                half_blocks,
                &tokens[4..4 + TAIL_TOK],
                block_idx,
                mask,
            );
            for (r, (&dot_vec, &row_scale)) in
                dots_hi.iter().zip(half_scales_arr.iter()).enumerate()
            {
                let quads = out[rbase + r].as_chunks_mut::<4>().0;
                update_scaled_row4::<FUSED>(dot_vec, row_scale, act_hi, &mut quads[1]);
            }
        }
    }
    let total_tok = 4 + TAIL_TOK;
    for row in out.iter_mut() {
        row[total_tok..].fill(0.0);
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[target_feature(enable = "neon,dotprod")]
fn dot_scaled_8x_tokens_dotprod<const FUSED: bool>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => dot_scaled_8x_1_dotprod::<FUSED>(rows, tokens[0], out),
        2 => dot_scaled_8x_quad_dotprod::<FUSED, 2>(rows, tokens, out),
        3 => dot_scaled_8x_quad_dotprod::<FUSED, 3>(rows, tokens, out),
        4 => dot_scaled_8x_quad_dotprod::<FUSED, 4>(rows, tokens, out),
        5 => dot_scaled_8x_oct_dotprod::<FUSED, 1>(rows, tokens, out),
        6 => dot_scaled_8x_oct_dotprod::<FUSED, 2>(rows, tokens, out),
        7 => dot_scaled_8x_oct_dotprod::<FUSED, 3>(rows, tokens, out),
        8 => dot_scaled_8x_oct_dotprod::<FUSED, 4>(rows, tokens, out),
        _ => None,
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn odd_s8_lo_hi(vec: int8x16_t) -> (int8x16_t, int8x16_t) {
    use core::arch::aarch64::vdup_n_s8;
    let zero = vdup_n_s8(0);
    (
        vcombine_s8(vget_low_s8(vec), zero),
        vcombine_s8(vget_high_s8(vec), zero),
    )
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn dot_scaled_8x_tokens_panels_dispatch_i8mm<const FUSED: bool>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    panels: &[&[super::Pq2I8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    // Publish only after the final weight scale and result lanes pass.
    let mut buffer = [[[0.0; 8]; 8]; 1];
    match tokens.len() {
        1 => return dot_scaled_8x_1_dotprod::<FUSED>(rows, tokens[0], out),
        2 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 1, false>(
            rows,
            panels.first_chunk()?,
            &[],
            &mut buffer,
        ),
        3 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 1, true>(
            rows,
            panels.first_chunk()?,
            tokens[2],
            &mut buffer,
        ),
        4 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 2, false>(
            rows,
            panels.first_chunk()?,
            &[],
            &mut buffer,
        ),
        5 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 2, true>(
            rows,
            panels.first_chunk()?,
            tokens[4],
            &mut buffer,
        ),
        6 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 3, false>(
            rows,
            panels.first_chunk()?,
            &[],
            &mut buffer,
        ),
        7 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 3, true>(
            rows,
            panels.first_chunk()?,
            tokens[6],
            &mut buffer,
        ),
        8 => dot_scaled_8x8_stream_panels_i8mm::<FUSED, 4, false>(
            rows,
            panels.first_chunk()?,
            &[],
            &mut buffer,
        ),
        _ => return None,
    }?;
    *out = buffer[0];
    Some(())
}

#[inline]
pub(super) fn pq2_detected_dot_scaled_8x_tokens_with_panels<const FUSED: bool>(
    detected: super::Pq2Dotprod,
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    panels: &[&[super::Pq2I8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was enabled after CPU/OS `i8mm` and `dotprod`
        // detection, and the safe parent checked token/panel/row extents and finite scales.
        unsafe { dot_scaled_8x_tokens_panels_dispatch_i8mm::<FUSED>(rows, tokens, panels, out) }
    } else {
        // SAFETY: Constructing the unforgeable `Pq2Dotprod` verified CPU/OS
        // `dotprod` support, and the safe parent checked all slice invariants.
        unsafe { dot_scaled_8x_tokens_dotprod::<FUSED>(rows, tokens, out) }
    }
}

#[inline]
pub(super) fn pq2_detected_dot_scaled_8x_tokens<const FUSED: bool>(
    detected: super::Pq2Dotprod,
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was enabled after CPU/OS `i8mm` and `dotprod`
        // detection, and the safe parent checked token/row extents and finite scales.
        unsafe { dot_scaled_8x_tokens_i8mm::<FUSED>(rows, tokens, out) }
    } else {
        // SAFETY: Constructing the unforgeable `Pq2Dotprod` verified CPU/OS
        // `dotprod` support, and the safe parent checked all slice invariants.
        unsafe { dot_scaled_8x_tokens_dotprod::<FUSED>(rows, tokens, out) }
    }
}

#[inline]
pub(super) fn pq2_detected_dot_eight_tokens(
    detected: super::Pq2Dotprod,
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 8],
    activation_sums: [i32; 8],
) -> [[i32; 8]; 8] {
    if detected.i8mm {
        // SAFETY: This private capability flag was set only after CPU/OS I8MM
        // detection. Fixed array references provide every required input byte.
        unsafe { dot_pq2_eight_rows_eight_tokens_precomputed_i8mm(packed, planes, activation_sums) }
    } else {
        // SAFETY: Constructing the unforgeable capability verified CPU/OS
        // dotprod eligibility. All inputs have the kernel's fixed array sizes.
        unsafe {
            dot_pq2_eight_rows_eight_tokens_precomputed_dotprod(packed, planes, activation_sums)
        }
    }
}

#[inline]
pub(super) fn dot_pq2_four_rows_four_tokens_precomputed(
    packed: [&[u8; 32]; 4],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> Option<[[i32; 4]; 4]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_four_rows_four_tokens_precomputed_i8mm(packed, planes, activation_sums)
        });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_four_rows_four_tokens_precomputed_dotprod(packed, planes, activation_sums)
        });
    }
    None
}

#[inline]
pub(super) fn dot_pq2_eight_rows_four_tokens_precomputed(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 4],
    activation_sums: [i32; 4],
) -> Option<[[i32; 4]; 8]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_eight_rows_four_tokens_precomputed_i8mm(packed, planes, activation_sums)
        });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_eight_rows_four_tokens_precomputed_dotprod(packed, planes, activation_sums)
        });
    }
    None
}

#[inline]
pub(super) fn dot_pq2_eight_rows_eight_tokens_precomputed(
    packed: [&[u8; 32]; 8],
    planes: [&[i8; 128]; 8],
    activation_sums: [i32; 8],
) -> Option<[[i32; 8]; 8]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_eight_rows_eight_tokens_precomputed_i8mm(packed, planes, activation_sums)
        });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_eight_rows_eight_tokens_precomputed_dotprod(packed, planes, activation_sums)
        });
    }
    None
}

#[inline]
pub(super) fn dot_pq2_eight_rows_eight_tokens(
    packed: [&[u8; 32]; 8],
    activations: [&[i8; 128]; 8],
    activation_sums: [i32; 8],
) -> Option<[[i32; 8]; 8]> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_eight_rows_eight_tokens_i8mm(packed, activations, activation_sums)
        });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe {
            dot_pq2_eight_rows_eight_tokens_dotprod(packed, activations, activation_sums)
        });
    }
    None
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_4x4_lanes_dotprod(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [[&[i8; 32]; 4]; 4],
) -> super::Ptq1FourRowFourTokenLanes {
    let mut out = [[[[0_i32; 4]; 4]; 4]; 4];
    for group in 0..4 {
        let w0 = [
            load_s8x16(&trits[0][group * 2]),
            load_s8x16(&trits[1][group * 2]),
            load_s8x16(&trits[2][group * 2]),
            load_s8x16(&trits[3][group * 2]),
        ];
        let w1 = [
            load_s8x16(&trits[0][group * 2 + 1]),
            load_s8x16(&trits[1][group * 2 + 1]),
            load_s8x16(&trits[2][group * 2 + 1]),
            load_s8x16(&trits[3][group * 2 + 1]),
        ];
        let acts: [(int8x16_t, int8x16_t); 4] = std::array::from_fn(|t| {
            let halves = activations[t][group].as_chunks::<16>().0;
            (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
        });
        for r in 0..4 {
            for t in 0..4 {
                let lanes = sdot32_vec(w0[r], w1[r], acts[t].0, acts[t].1);
                store_s32x4(lanes, &mut out[r][t][group]);
            }
        }
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
fn dot_ptq1_4x4_groups_i8mm(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [[&[i8; 32]; 4]; 4],
) -> super::Ptq1FourRowFourTokenGroups {
    let mut out = [[[0_i32; 4]; 4]; 4];
    for group in 0..4 {
        let mut acc00 = vdupq_n_s32(0);
        let mut acc01 = vdupq_n_s32(0);
        let mut acc10 = vdupq_n_s32(0);
        let mut acc11 = vdupq_n_s32(0);
        let a0_halves = activations[0][group].as_chunks::<16>().0;
        let a1_halves = activations[1][group].as_chunks::<16>().0;
        let a2_halves = activations[2][group].as_chunks::<16>().0;
        let a3_halves = activations[3][group].as_chunks::<16>().0;
        for half in 0..2 {
            let w0 = load_s8x16(&trits[0][group * 2 + half]);
            let w1 = load_s8x16(&trits[1][group * 2 + half]);
            let w2 = load_s8x16(&trits[2][group * 2 + half]);
            let w3 = load_s8x16(&trits[3][group * 2 + half]);
            let a0 = load_s8x16(&a0_halves[half]);
            let a1 = load_s8x16(&a1_halves[half]);
            let a2 = load_s8x16(&a2_halves[half]);
            let a3 = load_s8x16(&a3_halves[half]);

            let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
            let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
            let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
            let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));

            let a01_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
            let a01_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
            let a23_lo = vcombine_s8(vget_low_s8(a2), vget_low_s8(a3));
            let a23_hi = vcombine_s8(vget_high_s8(a2), vget_high_s8(a3));

            acc00 = smmla_s32(smmla_s32(acc00, w01_lo, a01_lo), w01_hi, a01_hi);
            acc01 = smmla_s32(smmla_s32(acc01, w01_lo, a23_lo), w01_hi, a23_hi);
            acc10 = smmla_s32(smmla_s32(acc10, w23_lo, a01_lo), w23_hi, a01_hi);
            acc11 = smmla_s32(smmla_s32(acc11, w23_lo, a23_lo), w23_hi, a23_hi);
        }
        let mut q00 = [0_i32; 4];
        let mut q01 = [0_i32; 4];
        let mut q10 = [0_i32; 4];
        let mut q11 = [0_i32; 4];
        store_s32x4(acc00, &mut q00);
        store_s32x4(acc01, &mut q01);
        store_s32x4(acc10, &mut q10);
        store_s32x4(acc11, &mut q11);
        out[0][0][group] = q00[0];
        out[0][1][group] = q00[1];
        out[0][2][group] = q01[0];
        out[0][3][group] = q01[1];
        out[1][0][group] = q00[2];
        out[1][1][group] = q00[3];
        out[1][2][group] = q01[2];
        out[1][3][group] = q01[3];
        out[2][0][group] = q10[0];
        out[2][1][group] = q10[1];
        out[2][2][group] = q11[0];
        out[2][3][group] = q11[1];
        out[3][0][group] = q10[2];
        out[3][1][group] = q10[3];
        out[3][2][group] = q11[2];
        out[3][3][group] = q11[3];
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_4x4_groups_dotprod(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [[&[i8; 32]; 4]; 4],
) -> super::Ptq1FourRowFourTokenGroups {
    let mut out = [[[0_i32; 4]; 4]; 4];
    for group in 0..4 {
        let w0 = [
            load_s8x16(&trits[0][group * 2]),
            load_s8x16(&trits[1][group * 2]),
            load_s8x16(&trits[2][group * 2]),
            load_s8x16(&trits[3][group * 2]),
        ];
        let w1 = [
            load_s8x16(&trits[0][group * 2 + 1]),
            load_s8x16(&trits[1][group * 2 + 1]),
            load_s8x16(&trits[2][group * 2 + 1]),
            load_s8x16(&trits[3][group * 2 + 1]),
        ];
        let acts: [(int8x16_t, int8x16_t); 4] = std::array::from_fn(|t| {
            let halves = activations[t][group].as_chunks::<16>().0;
            (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
        });
        for r in 0..4 {
            let l0 = sdot32_vec(w0[r], w1[r], acts[0].0, acts[0].1);
            let l1 = sdot32_vec(w0[r], w1[r], acts[1].0, acts[1].1);
            let l2 = sdot32_vec(w0[r], w1[r], acts[2].0, acts[2].1);
            let l3 = sdot32_vec(w0[r], w1[r], acts[3].0, acts[3].1);
            let mut sums = [0_i32; 4];
            store_s32x4(reduce4_s32x4_addp(l0, l1, l2, l3), &mut sums);
            for t in 0..4 {
                out[r][t][group] = sums[t];
            }
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_4x1_lanes_dotprod(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [&[i8; 32]; 4],
) -> [[[i32; 4]; 4]; 4] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act_pairs = [
        (load_s8x16(&a0[0]), load_s8x16(&a0[1])),
        (load_s8x16(&a1[0]), load_s8x16(&a1[1])),
        (load_s8x16(&a2[0]), load_s8x16(&a2[1])),
        (load_s8x16(&a3[0]), load_s8x16(&a3[1])),
    ];
    let mut out = [[[0_i32; 4]; 4]; 4];
    for r in 0..4 {
        for (group, (act0, act1)) in act_pairs.into_iter().enumerate() {
            let acc = sdot32_vec(
                load_s8x16(&trits[r][group * 2]),
                load_s8x16(&trits[r][group * 2 + 1]),
                act0,
                act1,
            );
            store_s32x4(acc, &mut out[r][group]);
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_4x1_groups_dotprod(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [&[i8; 32]; 4],
) -> [[i32; 4]; 4] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act00 = load_s8x16(&a0[0]);
    let act01 = load_s8x16(&a0[1]);
    let act10 = load_s8x16(&a1[0]);
    let act11 = load_s8x16(&a1[1]);
    let act20 = load_s8x16(&a2[0]);
    let act21 = load_s8x16(&a2[1]);
    let act30 = load_s8x16(&a3[0]);
    let act31 = load_s8x16(&a3[1]);
    let mut out = [[0_i32; 4]; 4];
    for r in 0..4 {
        let g0 = sdot32_vec(
            load_s8x16(&trits[r][0]),
            load_s8x16(&trits[r][1]),
            act00,
            act01,
        );
        let g1 = sdot32_vec(
            load_s8x16(&trits[r][2]),
            load_s8x16(&trits[r][3]),
            act10,
            act11,
        );
        let g2 = sdot32_vec(
            load_s8x16(&trits[r][4]),
            load_s8x16(&trits[r][5]),
            act20,
            act21,
        );
        let g3 = sdot32_vec(
            load_s8x16(&trits[r][6]),
            load_s8x16(&trits[r][7]),
            act30,
            act31,
        );
        store_s32x4(reduce4_s32x4_addp(g0, g1, g2, g3), &mut out[r]);
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_8x1_lanes_dotprod(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [&[i8; 32]; 4],
) -> [[[i32; 4]; 4]; 8] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act_pairs = [
        (load_s8x16(&a0[0]), load_s8x16(&a0[1])),
        (load_s8x16(&a1[0]), load_s8x16(&a1[1])),
        (load_s8x16(&a2[0]), load_s8x16(&a2[1])),
        (load_s8x16(&a3[0]), load_s8x16(&a3[1])),
    ];
    let mut out = [[[0_i32; 4]; 4]; 8];
    for r in 0..8 {
        for (group, (act0, act1)) in act_pairs.into_iter().enumerate() {
            let acc = sdot32_vec(
                load_s8x16(&trits[r][group * 2]),
                load_s8x16(&trits[r][group * 2 + 1]),
                act0,
                act1,
            );
            store_s32x4(acc, &mut out[r][group]);
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_8x1_groups_dotprod(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [&[i8; 32]; 4],
) -> [[i32; 4]; 8] {
    let a0 = activations[0].as_chunks::<16>().0;
    let a1 = activations[1].as_chunks::<16>().0;
    let a2 = activations[2].as_chunks::<16>().0;
    let a3 = activations[3].as_chunks::<16>().0;
    let act00 = load_s8x16(&a0[0]);
    let act01 = load_s8x16(&a0[1]);
    let act10 = load_s8x16(&a1[0]);
    let act11 = load_s8x16(&a1[1]);
    let act20 = load_s8x16(&a2[0]);
    let act21 = load_s8x16(&a2[1]);
    let act30 = load_s8x16(&a3[0]);
    let act31 = load_s8x16(&a3[1]);
    let mut out = [[0_i32; 4]; 8];
    for r in 0..8 {
        let g0 = sdot32_vec(
            load_s8x16(&trits[r][0]),
            load_s8x16(&trits[r][1]),
            act00,
            act01,
        );
        let g1 = sdot32_vec(
            load_s8x16(&trits[r][2]),
            load_s8x16(&trits[r][3]),
            act10,
            act11,
        );
        let g2 = sdot32_vec(
            load_s8x16(&trits[r][4]),
            load_s8x16(&trits[r][5]),
            act20,
            act21,
        );
        let g3 = sdot32_vec(
            load_s8x16(&trits[r][6]),
            load_s8x16(&trits[r][7]),
            act30,
            act31,
        );
        store_s32x4(reduce4_s32x4_addp(g0, g1, g2, g3), &mut out[r]);
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_8x4_lanes_dotprod(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 4],
) -> super::Ptq1EightRowFourTokenLanes {
    let mut out = [[[[0_i32; 4]; 4]; 4]; 8];
    for group in 0..4 {
        let acts: [(int8x16_t, int8x16_t); 4] = std::array::from_fn(|t| {
            let halves = activations[t][group].as_chunks::<16>().0;
            (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
        });
        for r in 0..8 {
            let w0 = load_s8x16(&trits[r][group * 2]);
            let w1 = load_s8x16(&trits[r][group * 2 + 1]);
            for t in 0..4 {
                let lanes = sdot32_vec(w0, w1, acts[t].0, acts[t].1);
                store_s32x4(lanes, &mut out[r][t][group]);
            }
        }
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
fn dot_ptq1_8x4_groups_i8mm(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 4],
) -> super::Ptq1EightRowFourTokenGroups {
    let mut out = [[[0_i32; 4]; 4]; 8];
    for group in 0..4 {
        let mut acc00 = vdupq_n_s32(0);
        let mut acc01 = vdupq_n_s32(0);
        let mut acc10 = vdupq_n_s32(0);
        let mut acc11 = vdupq_n_s32(0);
        let mut acc20 = vdupq_n_s32(0);
        let mut acc21 = vdupq_n_s32(0);
        let mut acc30 = vdupq_n_s32(0);
        let mut acc31 = vdupq_n_s32(0);
        let a0_halves = activations[0][group].as_chunks::<16>().0;
        let a1_halves = activations[1][group].as_chunks::<16>().0;
        let a2_halves = activations[2][group].as_chunks::<16>().0;
        let a3_halves = activations[3][group].as_chunks::<16>().0;
        for half in 0..2 {
            let a0 = load_s8x16(&a0_halves[half]);
            let a1 = load_s8x16(&a1_halves[half]);
            let a2 = load_s8x16(&a2_halves[half]);
            let a3 = load_s8x16(&a3_halves[half]);
            let a01_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
            let a01_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
            let a23_lo = vcombine_s8(vget_low_s8(a2), vget_low_s8(a3));
            let a23_hi = vcombine_s8(vget_high_s8(a2), vget_high_s8(a3));

            let w0 = load_s8x16(&trits[0][group * 2 + half]);
            let w1 = load_s8x16(&trits[1][group * 2 + half]);
            let w2 = load_s8x16(&trits[2][group * 2 + half]);
            let w3 = load_s8x16(&trits[3][group * 2 + half]);
            let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
            let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
            let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
            let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));

            acc00 = smmla_s32(smmla_s32(acc00, w01_lo, a01_lo), w01_hi, a01_hi);
            acc01 = smmla_s32(smmla_s32(acc01, w01_lo, a23_lo), w01_hi, a23_hi);
            acc10 = smmla_s32(smmla_s32(acc10, w23_lo, a01_lo), w23_hi, a01_hi);
            acc11 = smmla_s32(smmla_s32(acc11, w23_lo, a23_lo), w23_hi, a23_hi);

            let w4 = load_s8x16(&trits[4][group * 2 + half]);
            let w5 = load_s8x16(&trits[5][group * 2 + half]);
            let w6 = load_s8x16(&trits[6][group * 2 + half]);
            let w7 = load_s8x16(&trits[7][group * 2 + half]);
            let w45_lo = vcombine_s8(vget_low_s8(w4), vget_low_s8(w5));
            let w45_hi = vcombine_s8(vget_high_s8(w4), vget_high_s8(w5));
            let w67_lo = vcombine_s8(vget_low_s8(w6), vget_low_s8(w7));
            let w67_hi = vcombine_s8(vget_high_s8(w6), vget_high_s8(w7));

            acc20 = smmla_s32(smmla_s32(acc20, w45_lo, a01_lo), w45_hi, a01_hi);
            acc21 = smmla_s32(smmla_s32(acc21, w45_lo, a23_lo), w45_hi, a23_hi);
            acc30 = smmla_s32(smmla_s32(acc30, w67_lo, a01_lo), w67_hi, a01_hi);
            acc31 = smmla_s32(smmla_s32(acc31, w67_lo, a23_lo), w67_hi, a23_hi);
        }
        for (pair_idx, (acc_lo, acc_hi)) in [
            (acc00, acc01),
            (acc10, acc11),
            (acc20, acc21),
            (acc30, acc31),
        ]
        .into_iter()
        .enumerate()
        {
            let mut q_lo = [0_i32; 4];
            let mut q_hi = [0_i32; 4];
            store_s32x4(acc_lo, &mut q_lo);
            store_s32x4(acc_hi, &mut q_hi);
            let r0 = pair_idx * 2;
            let r1 = r0 + 1;
            out[r0][0][group] = q_lo[0];
            out[r0][1][group] = q_lo[1];
            out[r0][2][group] = q_hi[0];
            out[r0][3][group] = q_hi[1];
            out[r1][0][group] = q_lo[2];
            out[r1][1][group] = q_lo[3];
            out[r1][2][group] = q_hi[2];
            out[r1][3][group] = q_hi[3];
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_8x4_groups_dotprod(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 4],
) -> super::Ptq1EightRowFourTokenGroups {
    let mut out = [[[0_i32; 4]; 4]; 8];
    for group in 0..4 {
        let acts: [(int8x16_t, int8x16_t); 4] = std::array::from_fn(|t| {
            let halves = activations[t][group].as_chunks::<16>().0;
            (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
        });
        for r in 0..8 {
            let w0 = load_s8x16(&trits[r][group * 2]);
            let w1 = load_s8x16(&trits[r][group * 2 + 1]);
            let l0 = sdot32_vec(w0, w1, acts[0].0, acts[0].1);
            let l1 = sdot32_vec(w0, w1, acts[1].0, acts[1].1);
            let l2 = sdot32_vec(w0, w1, acts[2].0, acts[2].1);
            let l3 = sdot32_vec(w0, w1, acts[3].0, acts[3].1);
            let mut sums = [0_i32; 4];
            store_s32x4(reduce4_s32x4_addp(l0, l1, l2, l3), &mut sums);
            for t in 0..4 {
                out[r][t][group] = sums[t];
            }
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_8x8_lanes_dotprod(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 8],
) -> super::Ptq1EightRowEightTokenLanes {
    let mut out = [[[[0_i32; 4]; 4]; 8]; 8];
    for group in 0..4 {
        let acts: [(int8x16_t, int8x16_t); 8] = std::array::from_fn(|t| {
            let halves = activations[t][group].as_chunks::<16>().0;
            (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
        });
        for r in 0..8 {
            let w0 = load_s8x16(&trits[r][group * 2]);
            let w1 = load_s8x16(&trits[r][group * 2 + 1]);
            for t in 0..8 {
                let lanes = sdot32_vec(w0, w1, acts[t].0, acts[t].1);
                store_s32x4(lanes, &mut out[r][t][group]);
            }
        }
    }
    out
}

#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_lines,
    reason = "Keep 8 weight rows in registers across both 4-token halves of the 8x8 I8MM tile."
)]
fn dot_ptq1_8x8_groups_i8mm(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 8],
) -> super::Ptq1EightRowEightTokenGroups {
    let mut out = [[[0_i32; 4]; 8]; 8];
    for group in 0..4 {
        let mut acc00 = vdupq_n_s32(0);
        let mut acc01 = vdupq_n_s32(0);
        let mut acc02 = vdupq_n_s32(0);
        let mut acc03 = vdupq_n_s32(0);
        let mut acc10 = vdupq_n_s32(0);
        let mut acc11 = vdupq_n_s32(0);
        let mut acc12 = vdupq_n_s32(0);
        let mut acc13 = vdupq_n_s32(0);
        let mut acc20 = vdupq_n_s32(0);
        let mut acc21 = vdupq_n_s32(0);
        let mut acc22 = vdupq_n_s32(0);
        let mut acc23 = vdupq_n_s32(0);
        let mut acc30 = vdupq_n_s32(0);
        let mut acc31 = vdupq_n_s32(0);
        let mut acc32 = vdupq_n_s32(0);
        let mut acc33 = vdupq_n_s32(0);
        let a_halves: [&[[i8; 16]]; 8] =
            std::array::from_fn(|t| activations[t][group].as_chunks::<16>().0);
        for half in 0..2 {
            let w0 = load_s8x16(&trits[0][group * 2 + half]);
            let w1 = load_s8x16(&trits[1][group * 2 + half]);
            let w2 = load_s8x16(&trits[2][group * 2 + half]);
            let w3 = load_s8x16(&trits[3][group * 2 + half]);
            let w4 = load_s8x16(&trits[4][group * 2 + half]);
            let w5 = load_s8x16(&trits[5][group * 2 + half]);
            let w6 = load_s8x16(&trits[6][group * 2 + half]);
            let w7 = load_s8x16(&trits[7][group * 2 + half]);
            let w01_lo = vcombine_s8(vget_low_s8(w0), vget_low_s8(w1));
            let w01_hi = vcombine_s8(vget_high_s8(w0), vget_high_s8(w1));
            let w23_lo = vcombine_s8(vget_low_s8(w2), vget_low_s8(w3));
            let w23_hi = vcombine_s8(vget_high_s8(w2), vget_high_s8(w3));
            let w45_lo = vcombine_s8(vget_low_s8(w4), vget_low_s8(w5));
            let w45_hi = vcombine_s8(vget_high_s8(w4), vget_high_s8(w5));
            let w67_lo = vcombine_s8(vget_low_s8(w6), vget_low_s8(w7));
            let w67_hi = vcombine_s8(vget_high_s8(w6), vget_high_s8(w7));

            let a0 = load_s8x16(&a_halves[0][half]);
            let a1 = load_s8x16(&a_halves[1][half]);
            let a2 = load_s8x16(&a_halves[2][half]);
            let a3 = load_s8x16(&a_halves[3][half]);
            let a01_lo = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
            let a01_hi = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
            let a23_lo = vcombine_s8(vget_low_s8(a2), vget_low_s8(a3));
            let a23_hi = vcombine_s8(vget_high_s8(a2), vget_high_s8(a3));

            acc00 = smmla_s32(smmla_s32(acc00, w01_lo, a01_lo), w01_hi, a01_hi);
            acc01 = smmla_s32(smmla_s32(acc01, w01_lo, a23_lo), w01_hi, a23_hi);
            acc10 = smmla_s32(smmla_s32(acc10, w23_lo, a01_lo), w23_hi, a01_hi);
            acc11 = smmla_s32(smmla_s32(acc11, w23_lo, a23_lo), w23_hi, a23_hi);
            acc20 = smmla_s32(smmla_s32(acc20, w45_lo, a01_lo), w45_hi, a01_hi);
            acc21 = smmla_s32(smmla_s32(acc21, w45_lo, a23_lo), w45_hi, a23_hi);
            acc30 = smmla_s32(smmla_s32(acc30, w67_lo, a01_lo), w67_hi, a01_hi);
            acc31 = smmla_s32(smmla_s32(acc31, w67_lo, a23_lo), w67_hi, a23_hi);

            let a4 = load_s8x16(&a_halves[4][half]);
            let a5 = load_s8x16(&a_halves[5][half]);
            let a6 = load_s8x16(&a_halves[6][half]);
            let a7 = load_s8x16(&a_halves[7][half]);
            let a45_lo = vcombine_s8(vget_low_s8(a4), vget_low_s8(a5));
            let a45_hi = vcombine_s8(vget_high_s8(a4), vget_high_s8(a5));
            let a67_lo = vcombine_s8(vget_low_s8(a6), vget_low_s8(a7));
            let a67_hi = vcombine_s8(vget_high_s8(a6), vget_high_s8(a7));

            acc02 = smmla_s32(smmla_s32(acc02, w01_lo, a45_lo), w01_hi, a45_hi);
            acc03 = smmla_s32(smmla_s32(acc03, w01_lo, a67_lo), w01_hi, a67_hi);
            acc12 = smmla_s32(smmla_s32(acc12, w23_lo, a45_lo), w23_hi, a45_hi);
            acc13 = smmla_s32(smmla_s32(acc13, w23_lo, a67_lo), w23_hi, a67_hi);
            acc22 = smmla_s32(smmla_s32(acc22, w45_lo, a45_lo), w45_hi, a45_hi);
            acc23 = smmla_s32(smmla_s32(acc23, w45_lo, a67_lo), w45_hi, a67_hi);
            acc32 = smmla_s32(smmla_s32(acc32, w67_lo, a45_lo), w67_hi, a45_hi);
            acc33 = smmla_s32(smmla_s32(acc33, w67_lo, a67_lo), w67_hi, a67_hi);
        }
        for (pair_idx, [acc_0, acc_1, acc_2, acc_3]) in [
            [acc00, acc01, acc02, acc03],
            [acc10, acc11, acc12, acc13],
            [acc20, acc21, acc22, acc23],
            [acc30, acc31, acc32, acc33],
        ]
        .into_iter()
        .enumerate()
        {
            let mut q0 = [0_i32; 4];
            let mut q1 = [0_i32; 4];
            let mut q2 = [0_i32; 4];
            let mut q3 = [0_i32; 4];
            store_s32x4(acc_0, &mut q0);
            store_s32x4(acc_1, &mut q1);
            store_s32x4(acc_2, &mut q2);
            store_s32x4(acc_3, &mut q3);
            let r0 = pair_idx * 2;
            let r1 = r0 + 1;
            out[r0][0][group] = q0[0];
            out[r0][1][group] = q0[1];
            out[r0][2][group] = q1[0];
            out[r0][3][group] = q1[1];
            out[r0][4][group] = q2[0];
            out[r0][5][group] = q2[1];
            out[r0][6][group] = q3[0];
            out[r0][7][group] = q3[1];
            out[r1][0][group] = q0[2];
            out[r1][1][group] = q0[3];
            out[r1][2][group] = q1[2];
            out[r1][3][group] = q1[3];
            out[r1][4][group] = q2[2];
            out[r1][5][group] = q2[3];
            out[r1][6][group] = q3[2];
            out[r1][7][group] = q3[3];
        }
    }
    out
}

#[target_feature(enable = "neon,dotprod")]
fn dot_ptq1_8x8_groups_dotprod(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 8],
) -> super::Ptq1EightRowEightTokenGroups {
    let mut out = [[[0_i32; 4]; 8]; 8];
    for group in 0..4 {
        let acts: [(int8x16_t, int8x16_t); 8] = std::array::from_fn(|t| {
            let halves = activations[t][group].as_chunks::<16>().0;
            (load_s8x16(&halves[0]), load_s8x16(&halves[1]))
        });
        for r in 0..8 {
            let w0 = load_s8x16(&trits[r][group * 2]);
            let w1 = load_s8x16(&trits[r][group * 2 + 1]);
            let l0 = sdot32_vec(w0, w1, acts[0].0, acts[0].1);
            let l1 = sdot32_vec(w0, w1, acts[1].0, acts[1].1);
            let l2 = sdot32_vec(w0, w1, acts[2].0, acts[2].1);
            let l3 = sdot32_vec(w0, w1, acts[3].0, acts[3].1);
            let l4 = sdot32_vec(w0, w1, acts[4].0, acts[4].1);
            let l5 = sdot32_vec(w0, w1, acts[5].0, acts[5].1);
            let l6 = sdot32_vec(w0, w1, acts[6].0, acts[6].1);
            let l7 = sdot32_vec(w0, w1, acts[7].0, acts[7].1);
            let mut sums_lo = [0_i32; 4];
            let mut sums_hi = [0_i32; 4];
            store_s32x4(reduce4_s32x4_addp(l0, l1, l2, l3), &mut sums_lo);
            store_s32x4(reduce4_s32x4_addp(l4, l5, l6, l7), &mut sums_hi);
            for t in 0..4 {
                out[r][t][group] = sums_lo[t];
                out[r][t + 4][group] = sums_hi[t];
            }
        }
    }
    out
}

#[inline]
pub(super) fn dot_ptq1_8x8_lanes(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 8],
) -> Option<super::Ptq1EightRowEightTokenLanes> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_8x8_lanes_dotprod(trits, activations) })
}

#[inline]
pub(super) fn dot_ptq1_8x8_groups(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 8],
) -> Option<super::Ptq1EightRowEightTokenGroups> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe { dot_ptq1_8x8_groups_i8mm(trits, activations) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe { dot_ptq1_8x8_groups_dotprod(trits, activations) });
    }
    None
}

#[inline]
pub(super) fn dot_ptq1_4x1_lanes(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [&[i8; 32]; 4],
) -> Option<[[[i32; 4]; 4]; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_4x1_lanes_dotprod(trits, activations) })
}

#[inline]
pub(super) fn dot_ptq1_4x1_groups(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [&[i8; 32]; 4],
) -> Option<[[i32; 4]; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_4x1_groups_dotprod(trits, activations) })
}

#[inline]
pub(super) fn dot_ptq1_8x1_lanes(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [&[i8; 32]; 4],
) -> Option<[[[i32; 4]; 4]; 8]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_8x1_lanes_dotprod(trits, activations) })
}

#[inline]
pub(super) fn dot_ptq1_8x1_groups(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [&[i8; 32]; 4],
) -> Option<[[i32; 4]; 8]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_8x1_groups_dotprod(trits, activations) })
}

#[inline]
pub(super) fn dot_ptq1_8x4_lanes(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 4],
) -> Option<super::Ptq1EightRowFourTokenLanes> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_8x4_lanes_dotprod(trits, activations) })
}

#[inline]
pub(super) fn dot_ptq1_8x4_groups(
    trits: &[[[i8; 16]; 8]; 8],
    activations: [[&[i8; 32]; 4]; 4],
) -> Option<super::Ptq1EightRowFourTokenGroups> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe { dot_ptq1_8x4_groups_i8mm(trits, activations) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe { dot_ptq1_8x4_groups_dotprod(trits, activations) });
    }
    None
}

#[inline]
pub(super) fn dot_ptq1_4x4_lanes(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [[&[i8; 32]; 4]; 4],
) -> Option<super::Ptq1FourRowFourTokenLanes> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { dot_ptq1_4x4_lanes_dotprod(trits, activations) })
}

#[inline]
pub(super) fn dot_ptq1_4x4_groups(
    trits: &[[[i8; 16]; 8]; 4],
    activations: [[&[i8; 32]; 4]; 4],
) -> Option<super::Ptq1FourRowFourTokenGroups> {
    if has_i8mm() {
        // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm` and baseline `neon`.
        return Some(unsafe { dot_ptq1_4x4_groups_i8mm(trits, activations) });
    }
    if has_dotprod() {
        // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
        return Some(unsafe { dot_ptq1_4x4_groups_dotprod(trits, activations) });
    }
    None
}

#[inline]
const fn ptq1_scale_u16(block: &[u8; 28]) -> u16 {
    u16::from_le_bytes([block[26], block[27]])
}

#[inline]
#[target_feature(enable = "neon")]
fn ptq1_validate_row_scales<const ROWS: usize>(blocks: &[&[u8; 28]; ROWS]) -> Option<[f32; ROWS]> {
    if ROWS == 1 {
        let s = super::widen_f16_four(&[ptq1_scale_u16(blocks[0]), 0, 0, 0])[0];
        if !s.is_finite() {
            return None;
        }
        return Some([s; ROWS]);
    }
    if ROWS == 4 {
        let bits = [
            ptq1_scale_u16(blocks[0]),
            ptq1_scale_u16(blocks[1]),
            ptq1_scale_u16(blocks[2]),
            ptq1_scale_u16(blocks[3]),
        ];
        let s = super::widen_f16_four(&bits);
        if !s.iter().all(|v| v.is_finite()) {
            return None;
        }
        return Some(std::array::from_fn(|r| s[r]));
    }
    if ROWS == 8 {
        let bits: [u16; 8] = std::array::from_fn(|r| ptq1_scale_u16(blocks[r]));
        let [lo, hi] = super::widen_f16_eight(&bits);
        if !lo.iter().chain(hi.iter()).all(|v| v.is_finite()) {
            return None;
        }
        return Some(std::array::from_fn(
            |r| if r < 4 { lo[r] } else { hi[r - 4] },
        ));
    }
    let bits_lo: [u16; 8] = std::array::from_fn(|r| ptq1_scale_u16(blocks[r]));
    let bits_hi: [u16; 8] = std::array::from_fn(|r| ptq1_scale_u16(blocks[8 + r]));
    let [s0, s1] = super::widen_f16_eight(&bits_lo);
    let [s2, s3] = super::widen_f16_eight(&bits_hi);
    if !s0
        .iter()
        .chain(s1.iter())
        .chain(s2.iter())
        .chain(s3.iter())
        .all(|v| v.is_finite())
    {
        return None;
    }
    let quads = [s0, s1, s2, s3];
    Some(std::array::from_fn(|r| quads[r / 4][r % 4]))
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_ptq1_group_consts(
    packed: &[u8; 28],
    group: usize,
    c86: uint8x16_t,
    c171: uint8x16_t,
) -> (int8x16_t, int8x16_t) {
    use core::arch::aarch64::vdup_n_u16;
    const POW3_MID_01: [u8; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3];
    const POW3_MID_23: [u8; 16] = [9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27];
    const POW3_TAIL: [u8; 16] = [81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 3, 3, 9, 9, 27, 27];

    match group {
        0 => {
            let q0 = load_u8x16(&packed[..16].as_chunks::<16>().0[0]);
            let q1 = vmulq_u8(q0, vdupq_n_u8(3));
            (
                trit_from_residues(q0, q1),
                extract_trit_s8x16_consts(q1, c86, c171),
            )
        }
        1 => {
            let q0 = load_u8x16(&packed[..16].as_chunks::<16>().0[0]);
            let q2 = vmulq_u8(q0, vdupq_n_u8(9));
            let q3 = vmulq_u8(q0, vdupq_n_u8(27));
            (
                trit_from_residues(q2, q3),
                extract_trit_s8x16_consts(q3, c86, c171),
            )
        }
        2 => {
            let q0 = load_u8x16(&packed[..16].as_chunks::<16>().0[0]);
            let q_mid_half = load_u8x8(&packed[16..24].as_chunks::<8>().0[0]);
            let q_mid = vcombine_u8(q_mid_half, q_mid_half);
            (
                extract_trit_s8x16_consts(vmulq_u8(q0, vdupq_n_u8(81)), c86, c171),
                extract_trit_s8x16_consts(vmulq_u8(q_mid, load_u8x16(&POW3_MID_01)), c86, c171),
            )
        }
        _ => {
            let q_mid_half = load_u8x8(&packed[16..24].as_chunks::<8>().0[0]);
            let q_mid = vcombine_u8(q_mid_half, q_mid_half);
            let tail_half =
                vreinterpret_u8_u16(vdup_n_u16(u16::from_le_bytes([packed[24], packed[25]])));
            let q_tail = vcombine_u8(q_mid_half, tail_half);
            (
                extract_trit_s8x16_consts(vmulq_u8(q_mid, load_u8x16(&POW3_MID_23)), c86, c171),
                extract_trit_s8x16_consts(vmulq_u8(q_tail, load_u8x16(&POW3_TAIL)), c86, c171),
            )
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_ptq1_group(packed: &[u8; 28], group: usize) -> (int8x16_t, int8x16_t) {
    unpack_ptq1_group_consts(packed, group, vdupq_n_u8(86), vdupq_n_u8(171))
}

const PTQ1_POW3_MID_01: [u8; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3];
const PTQ1_POW3_MID_23: [u8; 16] = [9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27];
const PTQ1_POW3_TAIL: [u8; 16] = [81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 3, 3, 9, 9, 27, 27];

// See trit_from_residues. v26 starts at residue 0 or 2 and advances by
// two digits. v30 holds the intermediate residue. The caller still owns
// the integer-to-float conversion and the order of floating operations.
macro_rules! ptq1_residue_pair_asm {
    ($dst:literal, $lo:literal, $hi:literal) => {
        concat!(
            "mul v30.16b, v26.16b, v21.16b\n",
            "movi ",
            $dst,
            ".2d, #0\n",
            "cmhs v28.16b, v30.16b, v26.16b\n",
            "usra v28.16b, v26.16b, #7\n",
            "mul v26.16b, v30.16b, v21.16b\n",
            "sdot ",
            $dst,
            ".4s, v28.16b, ",
            $lo,
            ".16b\n",
            "cmhs v29.16b, v26.16b, v30.16b\n",
            "usra v29.16b, v30.16b, #7\n",
            "sdot ",
            $dst,
            ".4s, v29.16b, ",
            $hi,
            ".16b\n",
        )
    };
}

macro_rules! ptq1_row_pinned_asm {
    ($p:literal, $lane:literal, $rs_reg:literal, $rs_lane:literal, $step4:literal) => {
        concat!(
            "ldr q26, [{",
            $p,
            "}], #16\n",
            "fmul v25.4s, v16.4s, ",
            $rs_reg,
            ".s[",
            $rs_lane,
            "]\n",
            ptq1_residue_pair_asm!("v27", "v8", "v9"),
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[0]\n",
            ptq1_residue_pair_asm!("v27", "v10", "v11"),
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[1]\n",
            "ld1r {{v30.2d}}, [{",
            $p,
            "}], #8\n",
            "ld1r {{v31.4h}}, [{",
            $p,
            "}], {",
            $step4,
            "}\n",
            "cmhi v28.16b, v19.16b, v26.16b\n",
            "cmhi v29.16b, v26.16b, v20.16b\n",
            "mul v26.16b, v30.16b, v22.16b\n",
            "movi v27.2d, #0\n",
            "sub v28.16b, v28.16b, v29.16b\n",
            "cmhi v29.16b, v19.16b, v26.16b\n",
            "sdot v27.4s, v28.16b, v12.16b\n",
            "cmhi v28.16b, v26.16b, v20.16b\n",
            "mul v26.16b, v30.16b, v23.16b\n",
            "mov v30.d[1], v31.d[0]\n",
            "sub v29.16b, v29.16b, v28.16b\n",
            "sdot v27.4s, v29.16b, v13.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[2]\n",
            "cmhi v28.16b, v19.16b, v26.16b\n",
            "cmhi v29.16b, v26.16b, v20.16b\n",
            "mul v30.16b, v30.16b, v24.16b\n",
            "movi v27.2d, #0\n",
            "sub v28.16b, v28.16b, v29.16b\n",
            "cmhi v29.16b, v19.16b, v30.16b\n",
            "cmhi v31.16b, v30.16b, v20.16b\n",
            "sdot v27.4s, v28.16b, v14.16b\n",
            "sub v29.16b, v29.16b, v31.16b\n",
            "sdot v27.4s, v29.16b, v15.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[3]\n",
        )
    };
}

macro_rules! ptq1_row_source_asm {
    ($p:literal, $dst_vec:literal, $dst_lane:literal, $step4:literal) => {
        concat!(
            "ldr q26, [{",
            $p,
            "}], #16\n",
            ptq1_residue_pair_asm!("v2", "v8", "v9"),
            ptq1_residue_pair_asm!("v3", "v10", "v11"),
            "ld1r {{v30.2d}}, [{",
            $p,
            "}], #8\n",
            "ld1r {{v31.4h}}, [{",
            $p,
            "}], {",
            $step4,
            "}\n",
            "cmhi v28.16b, v19.16b, v26.16b\n",
            "cmhi v29.16b, v26.16b, v20.16b\n",
            "mul v26.16b, v30.16b, v22.16b\n",
            "movi v4.2d, #0\n",
            "sub v28.16b, v28.16b, v29.16b\n",
            "cmhi v29.16b, v19.16b, v26.16b\n",
            "sdot v4.4s, v28.16b, v12.16b\n",
            "cmhi v28.16b, v26.16b, v20.16b\n",
            "mul v26.16b, v30.16b, v23.16b\n",
            "mov v30.d[1], v31.d[0]\n",
            "sub v29.16b, v29.16b, v28.16b\n",
            "sdot v4.4s, v29.16b, v13.16b\n",
            "cmhi v28.16b, v19.16b, v26.16b\n",
            "cmhi v29.16b, v26.16b, v20.16b\n",
            "mul v30.16b, v30.16b, v24.16b\n",
            "movi v5.2d, #0\n",
            "sub v28.16b, v28.16b, v29.16b\n",
            "cmhi v29.16b, v19.16b, v30.16b\n",
            "cmhi v31.16b, v30.16b, v20.16b\n",
            "sdot v5.4s, v28.16b, v14.16b\n",
            "sub v29.16b, v29.16b, v31.16b\n",
            "sdot v5.4s, v29.16b, v15.16b\n",
            "addp v27.4s, v2.4s, v3.4s\n",
            "addp v29.4s, v4.4s, v5.4s\n",
            "addp v2.4s, v27.4s, v29.4s\n",
            "scvtf v2.4s, v2.4s\n",
            "fmul v2.4s, v2.4s, v16.4s\n",
            "movi d28, #0\n",
            "fadd s28, s28, s2\n",
            "dup s29, v2.s[1]\n",
            "fadd s28, s28, s29\n",
            "dup s29, v2.s[2]\n",
            "fadd s28, s28, s29\n",
            "dup s29, v2.s[3]\n",
            "fadd s28, s28, s29\n",
            "mov ",
            $dst_vec,
            ".s[",
            $dst_lane,
            "], v28.s[0]\n",
        )
    };
}

#[inline]
pub(super) fn ptq1_neg_lane_sums(values: &[i8; 128]) -> [[i32; 4]; 4] {
    // SAFETY: Baseline NEON is always available on `aarch64`.
    unsafe { ptq1_neg_lane_sums_neon(values) }
}

#[inline]
#[target_feature(enable = "neon")]
fn ptq1_neg_lane_sums_neon(values: &[i8; 128]) -> [[i32; 4]; 4] {
    let halves = values.as_chunks::<16>().0;
    let mut out = [[0_i32; 4]; 4];
    for (g, dst) in out.iter_mut().enumerate() {
        let s_lo = vpaddlq_s16(vpaddlq_s8(load_s8x16(&halves[2 * g])));
        let s_hi = vpaddlq_s16(vpaddlq_s8(load_s8x16(&halves[2 * g + 1])));
        store_s32x4(vnegq_s32(vaddq_s32(s_lo, s_hi)), dst);
    }
    out
}

macro_rules! ptq1_row_pinned_v2_asm {
    ($p:literal, $lane:literal, $lane_idx:literal) => {
        concat!(
            "ldr q26, [{",
            $p,
            "}]\n",
            "fmul v25.4s, v16.4s, v17.s[",
            $lane_idx,
            "]\n",
            ptq1_residue_pair_asm!("v27", "v8", "v9"),
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[0]\n",
            ptq1_residue_pair_asm!("v27", "v10", "v11"),
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[1]\n",
            "ldr d30, [{",
            $p,
            "}, #16]\n",
            "add {",
            $p,
            "}, {",
            $p,
            "}, #28\n",
            "dup v30.2d, v30.d[0]\n",
            "cmhi v28.16b, v19.16b, v26.16b\n",
            "cmhi v29.16b, v26.16b, v20.16b\n",
            "mul v26.16b, v30.16b, v22.16b\n",
            "movi v27.2d, #0\n",
            "sub v28.16b, v28.16b, v29.16b\n",
            "cmhi v29.16b, v19.16b, v26.16b\n",
            "sdot v27.4s, v28.16b, v12.16b\n",
            "cmhi v28.16b, v26.16b, v20.16b\n",
            "mul v26.16b, v30.16b, v23.16b\n",
            "sub v29.16b, v29.16b, v28.16b\n",
            "sdot v27.4s, v29.16b, v13.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[2]\n",
            "cmhi v28.16b, v19.16b, v26.16b\n",
            "cmhi v29.16b, v26.16b, v20.16b\n",
            "movi v27.2d, #0\n",
            "sub v28.16b, v28.16b, v29.16b\n",
            "sdot v27.4s, v28.16b, v14.16b\n",
            "dup v28.4h, v18.h[",
            $lane_idx,
            "]\n",
            "mov v30.d[1], v28.d[0]\n",
            "mul v30.16b, v30.16b, v24.16b\n",
            "cmhi v28.16b, v19.16b, v30.16b\n",
            "cmhi v29.16b, v30.16b, v20.16b\n",
            "sub v28.16b, v28.16b, v29.16b\n",
            "sdot v27.4s, v28.16b, v15.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[3]\n",
        )
    };
}

macro_rules! ptq1_8rows_unpack_scales_tails_asm {
    ($p0:literal, $p1:literal, $p2:literal, $p3:literal) => {
        concat!(
            "ldr s27, [{",
            $p0,
            "}, #24]\n",
            "ldr s28, [{",
            $p1,
            "}, #24]\n",
            "ldr s29, [{",
            $p2,
            "}, #24]\n",
            "ldr s30, [{",
            $p3,
            "}, #24]\n",
            "trn1 v27.2s, v27.2s, v28.2s\n",
            "trn1 v29.2s, v29.2s, v30.2s\n",
            "uzp1 v18.4h, v27.4h, v29.4h\n",
            "uzp2 v17.4h, v27.4h, v29.4h\n",
            "fmov d27, d17\n",
            "bic v27.4h, #0x80, lsl #8\n",
            "umax v31.4h, v31.4h, v27.4h\n",
            "fcvtl v17.4s, v17.4h\n",
        )
    };
}

macro_rules! ptq1_8rows_pinned_block_asm {
    ($stride:literal) => {
        concat!(
            "ldr q16, [{act}]\n",
            "ldp q8, q9, [{act}, #16]\n",
            "ldp q10, q11, [{act}, #48]\n",
            "ldp q12, q13, [{act}, #80]\n",
            "ldp q14, q15, [{act}, #112]\n",
            "add {act}, {act}, #",
            $stride,
            "\n",
            ptq1_8rows_unpack_scales_tails_asm!("p0", "p1", "p2", "p3"),
            ptq1_row_pinned_v2_asm!("p0", "v0", "0"),
            ptq1_row_pinned_v2_asm!("p1", "v1", "1"),
            ptq1_row_pinned_v2_asm!("p2", "v2", "2"),
            ptq1_row_pinned_v2_asm!("p3", "v3", "3"),
            ptq1_8rows_unpack_scales_tails_asm!("p4", "p5", "p6", "p7"),
            ptq1_row_pinned_v2_asm!("p4", "v4", "0"),
            ptq1_row_pinned_v2_asm!("p5", "v5", "1"),
            ptq1_row_pinned_v2_asm!("p6", "v6", "2"),
            ptq1_row_pinned_v2_asm!("p7", "v7", "3"),
        )
    };
}

macro_rules! ptq1_8rows_pinned_asm_loop {
    (
        $p0:ident, $p1:ident, $p2:ident, $p3:ident,
        $p4:ident, $p5:ident, $p6:ident, $p7:ident,
        $act:ident, $cnt:ident, $ok:ident,
        $l0:ident, $l1:ident, $l2:ident, $l3:ident,
        $l4:ident, $l5:ident, $l6:ident, $l7:ident,
        $pow_mid01:ident, $pow_mid23:ident, $pow_tail:ident,
        $stride:literal, $pf:literal
    ) => {
        core::arch::asm!(
            "movi v31.2d, #0",
            "movi v19.16b, #86",
            "movi v20.16b, #170",
            "movi v21.16b, #3",
            "tbz {cnt}, #0, 2f",
            ptq1_8rows_pinned_block_asm!($stride),
            "sub {cnt}, {cnt}, #1",
            "cbz {cnt}, 4f",
            "2:",
            "cmp {cnt}, #2",
            "b.ls 5f",
            concat!("prfm pldl1keep, [{act}, #", $pf, "]"),
            "cmp {cnt}, #4",
            "b.ls 5f",
            "prfm pldl1keep, [{p0}, #112]",
            "prfm pldl1keep, [{p1}, #112]",
            "prfm pldl1keep, [{p2}, #112]",
            "prfm pldl1keep, [{p3}, #112]",
            "prfm pldl1keep, [{p4}, #112]",
            "prfm pldl1keep, [{p5}, #112]",
            "prfm pldl1keep, [{p6}, #112]",
            "prfm pldl1keep, [{p7}, #112]",
            "5:",
            ptq1_8rows_pinned_block_asm!($stride),
            "cmp {cnt}, #2",
            "b.ls 6f",
            concat!("prfm pldl1keep, [{act}, #", $pf, "]"),
            "6:",
            ptq1_8rows_pinned_block_asm!($stride),
            "subs {cnt}, {cnt}, #2",
            "b.ne 2b",
            "4:",
            "umaxv h28, v31.4h",
            "fmov {t0:w}, s28",
            "lsr {t0:w}, {t0:w}, #10",
            "cmp {t0:w}, #30",
            "cset {ok}, ls",
            p0 = inout(reg) $p0 => _,
            p1 = inout(reg) $p1 => _,
            p2 = inout(reg) $p2 => _,
            p3 = inout(reg) $p3 => _,
            p4 = inout(reg) $p4 => _,
            p5 = inout(reg) $p5 => _,
            p6 = inout(reg) $p6 => _,
            p7 = inout(reg) $p7 => _,
            act = inout(reg) $act => _,
            cnt = inout(reg) $cnt => _,
            t0 = out(reg) _,
            ok = out(reg) $ok,
            inout("v0") $l0,
            inout("v1") $l1,
            inout("v2") $l2,
            inout("v3") $l3,
            inout("v4") $l4,
            inout("v5") $l5,
            inout("v6") $l6,
            inout("v7") $l7,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") $pow_mid01,
            in("v23") $pow_mid23,
            in("v24") $pow_tail,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack, readonly),
        )
    };
}

/// Caller must guarantee `block_count > 0`, every `row_ptrs[r]` covers
/// `block_count * 28` readable bytes, and `act_ptr` covers `block_count`
/// `Ptq1CompactActivation` (`COMPACT = true`) or `Ptq1Activation` (`COMPACT = false`) elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_8rows_pinned_accum<const COMPACT: bool>(
    row_ptrs: [*const u8; 8],
    act_ptr: *const u8,
    block_count: usize,
    lanes: &mut [[f32; 4]; 8],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let mut l0 = load_f32x4_neon(&lanes[0]);
    let mut l1 = load_f32x4_neon(&lanes[1]);
    let mut l2 = load_f32x4_neon(&lanes[2]);
    let mut l3 = load_f32x4_neon(&lanes[3]);
    let mut l4 = load_f32x4_neon(&lanes[4]);
    let mut l5 = load_f32x4_neon(&lanes[5]);
    let mut l6 = load_f32x4_neon(&lanes[6]);
    let mut l7 = load_f32x4_neon(&lanes[7]);
    let p0 = row_ptrs[0];
    let p1 = row_ptrs[1];
    let p2 = row_ptrs[2];
    let p3 = row_ptrs[3];
    let p4 = row_ptrs[4];
    let p5 = row_ptrs[5];
    let p6 = row_ptrs[6];
    let p7 = row_ptrs[7];
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    if COMPACT {
        // SAFETY: Caller guarantees `row_ptrs[0..8]` and `act_ptr` remain valid for
        // `block_count` 144-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_8rows_pinned_asm_loop!(
                p0, p1, p2, p3, p4, p5, p6, p7, act, cnt, ok, l0, l1, l2, l3, l4, l5, l6, l7,
                pow_mid01, pow_mid23, pow_tail, "144", "288"
            );
        }
    } else {
        // SAFETY: Caller guarantees `row_ptrs[0..8]` and `act_ptr` remain valid for
        // `block_count` 208-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_8rows_pinned_asm_loop!(
                p0, p1, p2, p3, p4, p5, p6, p7, act, cnt, ok, l0, l1, l2, l3, l4, l5, l6, l7,
                pow_mid01, pow_mid23, pow_tail, "208", "416"
            );
        }
    }
    if ok == 0 {
        return false;
    }
    store_f32x4_neon(l0, &mut lanes[0]);
    store_f32x4_neon(l1, &mut lanes[1]);
    store_f32x4_neon(l2, &mut lanes[2]);
    store_f32x4_neon(l3, &mut lanes[3]);
    store_f32x4_neon(l4, &mut lanes[4]);
    store_f32x4_neon(l5, &mut lanes[5]);
    store_f32x4_neon(l6, &mut lanes[6]);
    store_f32x4_neon(l7, &mut lanes[7]);
    true
}

macro_rules! ptq1_4rows_unpack_scales_tails_gpr_asm {
    ($stride:literal) => {
        concat!(
            "ldr s28, [{p0}, #24]\n",
            "ldr s29, [{p1}, #24]\n",
            "ldr s30, [{p2}, #24]\n",
            "ldr s31, [{p3}, #24]\n",
            "trn1 v28.2s, v28.2s, v29.2s\n",
            "trn1 v30.2s, v30.2s, v31.2s\n",
            "uzp1 v18.4h, v28.4h, v30.4h\n",
            "uzp2 v17.4h, v28.4h, v30.4h\n",
            "fmov {t0}, d17\n",
            "and {t0}, {t0}, {m7c}\n",
            "add {t0}, {t0}, {m04}\n",
            "orr {bad}, {bad}, {t0}\n",
            "fcvtl v17.4s, v17.4h\n",
            "ldr q16, [{act}]\n",
            "ldp q8, q9, [{act}, #16]\n",
            "ldp q10, q11, [{act}, #48]\n",
            "ldp q12, q13, [{act}, #80]\n",
            "ldp q14, q15, [{act}, #112]\n",
            "add {act}, {act}, #",
            $stride,
            "\n",
        )
    };
}

macro_rules! ptq1_pair_pinned_interleaved_asm {
    ($p_a:literal, $p_b:literal, $l_a:literal, $l_b:literal, $lane_a:literal, $lane_b:literal) => {
        concat!(
            "ldr q27, [{",
            $p_a,
            "}]\n",
            "ldr q28, [{",
            $p_b,
            "}]\n",
            "fmul v25.4s, v16.4s, v17.s[",
            $lane_a,
            "]\n",
            "fmul v26.4s, v16.4s, v17.s[",
            $lane_b,
            "]\n",
            // v27/v28 carry the even residues and v30/v31 the odd
            // residues for rows A/B. Advance each stream by x9, using
            // adjacent pairs for CMHS + USRA (see trit_from_residues).
            "mul v30.16b, v27.16b, v21.16b\n",
            "mul v31.16b, v28.16b, v21.16b\n",
            "movi v7.2d, #0\n",
            "movi v29.2d, #0\n",
            "cmhs v5.16b, v30.16b, v27.16b\n",
            "cmhs v6.16b, v31.16b, v28.16b\n",
            "usra v5.16b, v27.16b, #7\n",
            "usra v6.16b, v28.16b, #7\n",
            "mul v27.16b, v27.16b, v4.16b\n",
            "mul v28.16b, v28.16b, v4.16b\n",
            "sdot v7.4s, v5.16b, v8.16b\n",
            "sdot v29.4s, v6.16b, v8.16b\n",
            "cmhs v5.16b, v27.16b, v30.16b\n",
            "cmhs v6.16b, v28.16b, v31.16b\n",
            "usra v5.16b, v30.16b, #7\n",
            "usra v6.16b, v31.16b, #7\n",
            "mul v30.16b, v30.16b, v4.16b\n",
            "mul v31.16b, v31.16b, v4.16b\n",
            "sdot v7.4s, v5.16b, v9.16b\n",
            "sdot v29.4s, v6.16b, v9.16b\n",
            "scvtf v7.4s, v7.4s\n",
            "scvtf v29.4s, v29.4s\n",
            "cmhs v5.16b, v30.16b, v27.16b\n",
            "cmhs v6.16b, v31.16b, v28.16b\n",
            "fmla ",
            $l_a,
            ".4s, v7.4s, v25.s[0]\n",
            "fmla ",
            $l_b,
            ".4s, v29.4s, v26.s[0]\n",
            "usra v5.16b, v27.16b, #7\n",
            "usra v6.16b, v28.16b, #7\n",
            "mul v27.16b, v27.16b, v4.16b\n",
            "mul v28.16b, v28.16b, v4.16b\n",
            "movi v7.2d, #0\n",
            "movi v29.2d, #0\n",
            "sdot v7.4s, v5.16b, v10.16b\n",
            "sdot v29.4s, v6.16b, v10.16b\n",
            "cmhs v5.16b, v27.16b, v30.16b\n",
            "cmhs v6.16b, v28.16b, v31.16b\n",
            "usra v5.16b, v30.16b, #7\n",
            "usra v6.16b, v31.16b, #7\n",
            "sdot v7.4s, v5.16b, v11.16b\n",
            "sdot v29.4s, v6.16b, v11.16b\n",
            "scvtf v7.4s, v7.4s\n",
            "scvtf v29.4s, v29.4s\n",
            "fmla ",
            $l_a,
            ".4s, v7.4s, v25.s[1]\n",
            "fmla ",
            $l_b,
            ".4s, v29.4s, v26.s[1]\n",
            // Group 2: trit 4 (A, B) + mid01
            "movi v7.2d, #0\n",
            "movi v29.2d, #0\n",
            "cmhi v30.16b, v19.16b, v27.16b\n",
            "cmhi v31.16b, v27.16b, v20.16b\n",
            "ldr d27, [{",
            $p_a,
            "}, #16]\n",
            "sub v30.16b, v30.16b, v31.16b\n",
            "sdot v7.4s, v30.16b, v12.16b\n",
            "cmhi v30.16b, v19.16b, v28.16b\n",
            "cmhi v31.16b, v28.16b, v20.16b\n",
            "ldr d28, [{",
            $p_b,
            "}, #16]\n",
            "sub v30.16b, v30.16b, v31.16b\n",
            "sdot v29.4s, v30.16b, v12.16b\n",
            "dup v27.2d, v27.d[0]\n",
            "dup v28.2d, v28.d[0]\n",
            "mul v30.16b, v27.16b, v22.16b\n",
            "cmhi v31.16b, v30.16b, v20.16b\n",
            "cmhi v30.16b, v19.16b, v30.16b\n",
            "sub v30.16b, v30.16b, v31.16b\n",
            "mul v31.16b, v28.16b, v22.16b\n",
            "sdot v7.4s, v30.16b, v13.16b\n",
            "scvtf v7.4s, v7.4s\n",
            "cmhi v30.16b, v31.16b, v20.16b\n",
            "fmla ",
            $l_a,
            ".4s, v7.4s, v25.s[2]\n",
            "cmhi v31.16b, v19.16b, v31.16b\n",
            "sub v31.16b, v31.16b, v30.16b\n",
            "sdot v29.4s, v31.16b, v13.16b\n",
            "scvtf v29.4s, v29.4s\n",
            "fmla ",
            $l_b,
            ".4s, v29.4s, v26.s[2]\n",
            // Group 3: mid23 + tail (A, B)
            "mul v30.16b, v27.16b, v23.16b\n",
            "movi v7.2d, #0\n",
            "cmhi v31.16b, v30.16b, v20.16b\n",
            "cmhi v30.16b, v19.16b, v30.16b\n",
            "sub v30.16b, v30.16b, v31.16b\n",
            "mul v31.16b, v28.16b, v23.16b\n",
            "sdot v7.4s, v30.16b, v14.16b\n",
            "movi v29.2d, #0\n",
            "cmhi v30.16b, v31.16b, v20.16b\n",
            "cmhi v31.16b, v19.16b, v31.16b\n",
            "sub v31.16b, v31.16b, v30.16b\n",
            "sdot v29.4s, v31.16b, v14.16b\n",
            "dup v30.4h, v18.h[",
            $lane_a,
            "]\n",
            "dup v31.4h, v18.h[",
            $lane_b,
            "]\n",
            "mov v27.d[1], v30.d[0]\n",
            "mov v28.d[1], v31.d[0]\n",
            "mul v27.16b, v27.16b, v24.16b\n",
            "mul v28.16b, v28.16b, v24.16b\n",
            "cmhi v30.16b, v19.16b, v27.16b\n",
            "cmhi v31.16b, v27.16b, v20.16b\n",
            "add {",
            $p_a,
            "}, {",
            $p_a,
            "}, #28\n",
            "sub v30.16b, v30.16b, v31.16b\n",
            "sdot v7.4s, v30.16b, v15.16b\n",
            "scvtf v7.4s, v7.4s\n",
            "cmhi v30.16b, v19.16b, v28.16b\n",
            "cmhi v31.16b, v28.16b, v20.16b\n",
            "add {",
            $p_b,
            "}, {",
            $p_b,
            "}, #28\n",
            "fmla ",
            $l_a,
            ".4s, v7.4s, v25.s[3]\n",
            "sub v30.16b, v30.16b, v31.16b\n",
            "sdot v29.4s, v30.16b, v15.16b\n",
            "scvtf v29.4s, v29.4s\n",
            "fmla ",
            $l_b,
            ".4s, v29.4s, v26.s[3]\n",
        )
    };
}

macro_rules! ptq1_4rows_pinned_interleaved_block_asm {
    ($stride:literal) => {
        concat!(
            ptq1_4rows_unpack_scales_tails_gpr_asm!($stride),
            ptq1_pair_pinned_interleaved_asm!("p0", "p1", "v0", "v1", "0", "1"),
            ptq1_pair_pinned_interleaved_asm!("p2", "p3", "v2", "v3", "2", "3"),
        )
    };
}

macro_rules! ptq1_4rows_pinned_interleaved_asm_loop {
    (
        $p0:ident, $p1:ident, $p2:ident, $p3:ident,
        $act:ident, $cnt:ident, $ok:ident,
        $l0:ident, $l1:ident, $l2:ident, $l3:ident,
        $pow_mid01:ident, $pow_mid23:ident, $pow_tail:ident,
        $stride:literal, $pf:literal
    ) => {
        core::arch::asm!(
            "movi v4.16b, #9",
            "movi v19.16b, #86",
            "movi v20.16b, #170",
            "movi v21.16b, #3",
            "mov {bad}, xzr",
            "tbz {cnt}, #0, 2f",
            ptq1_4rows_pinned_interleaved_block_asm!($stride),
            "sub {cnt}, {cnt}, #1",
            "cbz {cnt}, 4f",
            "2:",
            "cmp {cnt}, #2",
            "b.ls 5f",
            concat!("prfm pldl1keep, [{act}, #", $pf, "]"),
            "cmp {cnt}, #4",
            "b.ls 5f",
            "prfm pldl1keep, [{p0}, #112]",
            "prfm pldl1keep, [{p1}, #112]",
            "prfm pldl1keep, [{p2}, #112]",
            "prfm pldl1keep, [{p3}, #112]",
            "5:",
            ptq1_4rows_pinned_interleaved_block_asm!($stride),
            "cmp {cnt}, #2",
            "b.ls 6f",
            concat!("prfm pldl1keep, [{act}, #", $pf, "]"),
            "6:",
            ptq1_4rows_pinned_interleaved_block_asm!($stride),
            "subs {cnt}, {cnt}, #2",
            "b.ne 2b",
            "4:",
            "tst {bad}, {m80}",
            "cset {ok}, eq",
            p0 = inout(reg) $p0 => _,
            p1 = inout(reg) $p1 => _,
            p2 = inout(reg) $p2 => _,
            p3 = inout(reg) $p3 => _,
            act = inout(reg) $act => _,
            cnt = inout(reg) $cnt => _,
            m7c = in(reg) 0x7c00_7c00_7c00_7c00_u64,
            m04 = in(reg) 0x0400_0400_0400_0400_u64,
            m80 = in(reg) 0x8000_8000_8000_8000_u64,
            bad = out(reg) _,
            t0 = out(reg) _,
            ok = out(reg) $ok,
            inout("v0") $l0,
            inout("v1") $l1,
            inout("v2") $l2,
            inout("v3") $l3,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") $pow_mid01,
            in("v23") $pow_mid23,
            in("v24") $pow_tail,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack, readonly),
        )
    };
}

/// Caller must guarantee `block_count > 0`, every `row_ptrs[r]` covers
/// `block_count * 28` readable bytes, and `act_ptr` covers `block_count`
/// `Ptq1CompactActivation` (`COMPACT = true`) or `Ptq1Activation` (`COMPACT = false`) elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_4rows_pinned_interleaved_accum<const COMPACT: bool>(
    row_ptrs: [*const u8; 4],
    act_ptr: *const u8,
    block_count: usize,
    lanes: &mut [[f32; 4]; 4],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let mut l0 = load_f32x4_neon(&lanes[0]);
    let mut l1 = load_f32x4_neon(&lanes[1]);
    let mut l2 = load_f32x4_neon(&lanes[2]);
    let mut l3 = load_f32x4_neon(&lanes[3]);
    let p0 = row_ptrs[0];
    let p1 = row_ptrs[1];
    let p2 = row_ptrs[2];
    let p3 = row_ptrs[3];
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    if COMPACT {
        // SAFETY: Caller guarantees `row_ptrs[0..4]` and `act_ptr` remain valid for
        // `block_count` 144-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_4rows_pinned_interleaved_asm_loop!(
                p0, p1, p2, p3, act, cnt, ok, l0, l1, l2, l3, pow_mid01, pow_mid23, pow_tail,
                "144", "288"
            );
        }
    } else {
        // SAFETY: Caller guarantees `row_ptrs[0..4]` and `act_ptr` remain valid for
        // `block_count` 208-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_4rows_pinned_interleaved_asm_loop!(
                p0, p1, p2, p3, act, cnt, ok, l0, l1, l2, l3, pow_mid01, pow_mid23, pow_tail,
                "208", "416"
            );
        }
    }
    if ok == 0 {
        return false;
    }
    store_f32x4_neon(l0, &mut lanes[0]);
    store_f32x4_neon(l1, &mut lanes[1]);
    store_f32x4_neon(l2, &mut lanes[2]);
    store_f32x4_neon(l3, &mut lanes[3]);
    true
}

/// Caller must guarantee `block_count > 0`, every `row_ptrs[r]` covers
/// `block_count * 28` readable bytes, and `act_ptr` covers `block_count`
/// `Ptq1CompactActivation` (`COMPACT = true`) or `Ptq1Activation` (`COMPACT = false`) elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_16rows_pinned_interleaved_accum<const COMPACT: bool>(
    row_ptrs: [*const u8; 16],
    act_ptr: *const u8,
    block_count: usize,
    lanes: &mut [[f32; 4]; 16],
) -> bool {
    const K_TILE: usize = 16;
    if block_count == 0 {
        return true;
    }
    let act_stride = if COMPACT {
        size_of::<super::Ptq1CompactActivation>()
    } else {
        size_of::<super::Ptq1Activation>()
    };
    for k_base in (0..block_count).step_by(K_TILE) {
        let tile_len = (block_count - k_base).min(K_TILE);
        // SAFETY: `k_base < block_count` and caller guarantees `act_ptr` covers `block_count` blocks.
        let tile_act = unsafe { act_ptr.add(k_base * act_stride) };
        let row_byte_off = k_base * 28;
        for (group, lanes4) in lanes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let rbase = group * 4;
            if group + 1 < 4 {
                let next_base = rbase + 4;
                for r in 0..4 {
                    // SAFETY: `row_byte_off < block_count * 28` and caller guarantees `row_ptrs[next_base + r]` covers `block_count * 28` bytes.
                    let next_ptr = unsafe { row_ptrs[next_base + r].add(row_byte_off) };
                    prefetch_l1(next_ptr);
                }
            }
            let ptrs4: [*const u8; 4] = std::array::from_fn(|r| {
                // SAFETY: `row_byte_off < block_count * 28` and caller guarantees `row_ptrs[rbase + r]` covers `block_count * 28` bytes.
                unsafe { row_ptrs[rbase + r].add(row_byte_off) }
            });
            // SAFETY: `ptrs4` and `tile_act` remain valid for `tile_len` blocks.
            let ok = unsafe {
                ptq1_4rows_pinned_interleaved_accum::<COMPACT>(ptrs4, tile_act, tile_len, lanes4)
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

macro_rules! ptq1_1row_pinned_asm_loop {
    (
        $p0:ident, $act:ident, $cnt:ident, $ok:ident, $l0:ident,
        $pow_mid01:ident, $pow_mid23:ident, $pow_tail:ident,
        $stride:literal
    ) => {
        core::arch::asm!(
            "movi v19.16b, #86",
            "movi v20.16b, #170",
            "movi v21.16b, #3",
            "1:",
            "add {t0}, {p0}, #26",
            "ldr h17, [{t0}]",
            "umov {t0:w}, v17.h[0]",
            "and {t0:w}, {t0:w}, #0x7fff",
            "lsr {t0:w}, {t0:w}, #10",
            "cmp {t0:w}, #30",
            "b.hi 2f",
            "fcvtl v17.4s, v17.4h",
            "ldr q16, [{act}]",
            "ldp q8, q9, [{act}, #16]",
            "ldp q10, q11, [{act}, #48]",
            "ldp q12, q13, [{act}, #80]",
            "ldp q14, q15, [{act}, #112]",
            concat!("add {act}, {act}, #", $stride),
            ptq1_row_pinned_asm!("p0", "v0", "v17", "0", "step4"),
            "subs {cnt}, {cnt}, #1",
            "b.ne 1b",
            "mov {ok}, #1",
            "b 3f",
            "2:",
            "mov {ok}, #0",
            "3:",
            p0 = inout(reg) $p0 => _,
            act = inout(reg) $act => _,
            cnt = inout(reg) $cnt => _,
            step4 = in(reg) 4_usize,
            t0 = out(reg) _,
            ok = out(reg) $ok,
            inout("v0") $l0,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") $pow_mid01,
            in("v23") $pow_mid23,
            in("v24") $pow_tail,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack, readonly),
        )
    };
}

/// Caller must guarantee `block_count > 0`, `row_ptr` covers `block_count * 28`
/// readable bytes, and `act_ptr` covers `block_count` `Ptq1CompactActivation`
/// (`COMPACT = true`) or `Ptq1Activation` (`COMPACT = false`) elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_1row_pinned_accum<const COMPACT: bool>(
    row_ptr: *const u8,
    act_ptr: *const u8,
    block_count: usize,
    lanes: &mut [f32; 4],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let mut l0 = load_f32x4_neon(lanes);
    let p0 = row_ptr;
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    if COMPACT {
        // SAFETY: Caller guarantees `row_ptr` and `act_ptr` remain valid for
        // `block_count` 144-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_1row_pinned_asm_loop!(p0, act, cnt, ok, l0, pow_mid01, pow_mid23, pow_tail, "144");
        }
    } else {
        // SAFETY: Caller guarantees `row_ptr` and `act_ptr` remain valid for
        // `block_count` 208-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_1row_pinned_asm_loop!(p0, act, cnt, ok, l0, pow_mid01, pow_mid23, pow_tail, "208");
        }
    }
    if ok == 0 {
        return false;
    }
    store_f32x4_neon(l0, lanes);
    true
}

macro_rules! ptq1_8rows_source_asm_loop {
    (
        $p0:ident, $p1:ident, $p2:ident, $p3:ident,
        $p4:ident, $p5:ident, $p6:ident, $p7:ident,
        $act:ident, $cnt:ident, $ok:ident,
        $sum_lo:ident, $sum_hi:ident,
        $pow_mid01:ident, $pow_mid23:ident, $pow_tail:ident,
        $stride:literal
    ) => {
        core::arch::asm!(
            "movi v19.16b, #86",
            "movi v20.16b, #170",
            "movi v21.16b, #3",
            "1:",
            "ldrh {t0:w}, [{p0}, #26]",
            "ldrh {t1:w}, [{p1}, #26]",
            "fmov s17, {t0:w}",
            "ldrh {t0:w}, [{p4}, #26]",
            "ins v17.h[1], {t1:w}",
            "ldrh {t1:w}, [{p5}, #26]",
            "fmov s18, {t0:w}",
            "ldrh {t0:w}, [{p2}, #26]",
            "ins v18.h[1], {t1:w}",
            "ldrh {t1:w}, [{p3}, #26]",
            "ins v17.h[2], {t0:w}",
            "ldrh {t0:w}, [{p6}, #26]",
            "ins v17.h[3], {t1:w}",
            "ldrh {t1:w}, [{p7}, #26]",
            "ins v18.h[2], {t0:w}",
            "ins v18.h[3], {t1:w}",
            "mov v28.16b, v17.16b",
            "mov v28.d[1], v18.d[0]",
            "bic v28.8h, #0x80, lsl #8",
            "umaxv h28, v28.8h",
            "fmov {t0:w}, s28",
            "lsr {t0:w}, {t0:w}, #10",
            "cmp {t0:w}, #30",
            "b.hi 2f",
            "fcvtl v17.4s, v17.4h",
            "fcvtl v18.4s, v18.4h",
            "ldr q16, [{act}]",
            "ldp q8, q9, [{act}, #16]",
            "ldp q10, q11, [{act}, #48]",
            "ldp q12, q13, [{act}, #80]",
            "ldp q14, q15, [{act}, #112]",
            concat!("add {act}, {act}, #", $stride),
            ptq1_row_source_asm!("p0", "v6", "0", "step4"),
            ptq1_row_source_asm!("p1", "v6", "1", "step4"),
            ptq1_row_source_asm!("p2", "v6", "2", "step4"),
            ptq1_row_source_asm!("p3", "v6", "3", "step4"),
            "fmul v6.4s, v6.4s, v17.4s",
            "fadd v0.4s, v0.4s, v6.4s",
            ptq1_row_source_asm!("p4", "v6", "0", "step4"),
            ptq1_row_source_asm!("p5", "v6", "1", "step4"),
            ptq1_row_source_asm!("p6", "v6", "2", "step4"),
            ptq1_row_source_asm!("p7", "v6", "3", "step4"),
            "fmul v6.4s, v6.4s, v18.4s",
            "fadd v1.4s, v1.4s, v6.4s",
            "subs {cnt}, {cnt}, #1",
            "b.ne 1b",
            "mov {ok}, #1",
            "b 3f",
            "2:",
            "mov {ok}, #0",
            "3:",
            p0 = inout(reg) $p0 => _,
            p1 = inout(reg) $p1 => _,
            p2 = inout(reg) $p2 => _,
            p3 = inout(reg) $p3 => _,
            p4 = inout(reg) $p4 => _,
            p5 = inout(reg) $p5 => _,
            p6 = inout(reg) $p6 => _,
            p7 = inout(reg) $p7 => _,
            act = inout(reg) $act => _,
            cnt = inout(reg) $cnt => _,
            step4 = in(reg) 4_usize,
            t0 = out(reg) _,
            t1 = out(reg) _,
            ok = out(reg) $ok,
            inout("v0") $sum_lo,
            inout("v1") $sum_hi,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") $pow_mid01,
            in("v23") $pow_mid23,
            in("v24") $pow_tail,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack, readonly),
        )
    };
}

/// Caller must guarantee `block_count > 0`, every `row_ptrs[r]` covers
/// `block_count * 28` readable bytes, and `act_ptr` covers `block_count`
/// `Ptq1CompactActivation` (`COMPACT = true`) or `Ptq1Activation` (`COMPACT = false`) elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_8rows_source_accum<const COMPACT: bool>(
    row_ptrs: [*const u8; 8],
    act_ptr: *const u8,
    block_count: usize,
    sums: &mut [f32; 8],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let [sum_lo_arr, sum_hi_arr] = sums.as_chunks::<4>().0 else {
        return false;
    };
    let mut sum_lo = load_f32x4_neon(sum_lo_arr);
    let mut sum_hi = load_f32x4_neon(sum_hi_arr);
    let p0 = row_ptrs[0];
    let p1 = row_ptrs[1];
    let p2 = row_ptrs[2];
    let p3 = row_ptrs[3];
    let p4 = row_ptrs[4];
    let p5 = row_ptrs[5];
    let p6 = row_ptrs[6];
    let p7 = row_ptrs[7];
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    if COMPACT {
        // SAFETY: Caller guarantees `row_ptrs[0..8]` and `act_ptr` remain valid for
        // `block_count` 144-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_8rows_source_asm_loop!(
                p0, p1, p2, p3, p4, p5, p6, p7, act, cnt, ok, sum_lo, sum_hi, pow_mid01, pow_mid23,
                pow_tail, "144"
            );
        }
    } else {
        // SAFETY: Caller guarantees `row_ptrs[0..8]` and `act_ptr` remain valid for
        // `block_count` 208-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_8rows_source_asm_loop!(
                p0, p1, p2, p3, p4, p5, p6, p7, act, cnt, ok, sum_lo, sum_hi, pow_mid01, pow_mid23,
                pow_tail, "208"
            );
        }
    }
    if ok == 0 {
        return false;
    }
    let out_halves = sums.as_chunks_mut::<4>().0;
    store_f32x4_neon(sum_lo, &mut out_halves[0]);
    store_f32x4_neon(sum_hi, &mut out_halves[1]);
    true
}

macro_rules! ptq1_4rows_source_asm_loop {
    (
        $p0:ident, $p1:ident, $p2:ident, $p3:ident,
        $act:ident, $cnt:ident, $ok:ident, $sum_v:ident,
        $pow_mid01:ident, $pow_mid23:ident, $pow_tail:ident,
        $stride:literal
    ) => {
        core::arch::asm!(
            "movi v19.16b, #86",
            "movi v20.16b, #170",
            "movi v21.16b, #3",
            "1:",
            "ldrh {t0:w}, [{p0}, #26]",
            "ldrh {t1:w}, [{p1}, #26]",
            "fmov s17, {t0:w}",
            "ldrh {t0:w}, [{p2}, #26]",
            "ins v17.h[1], {t1:w}",
            "ldrh {t1:w}, [{p3}, #26]",
            "ins v17.h[2], {t0:w}",
            "ins v17.h[3], {t1:w}",
            "fmov d28, d17",
            "bic v28.4h, #0x80, lsl #8",
            "umaxv h28, v28.4h",
            "fmov {t0:w}, s28",
            "lsr {t0:w}, {t0:w}, #10",
            "cmp {t0:w}, #30",
            "b.hi 2f",
            "fcvtl v17.4s, v17.4h",
            "ldr q16, [{act}]",
            "ldp q8, q9, [{act}, #16]",
            "ldp q10, q11, [{act}, #48]",
            "ldp q12, q13, [{act}, #80]",
            "ldp q14, q15, [{act}, #112]",
            concat!("add {act}, {act}, #", $stride),
            ptq1_row_source_asm!("p0", "v6", "0", "step4"),
            ptq1_row_source_asm!("p1", "v6", "1", "step4"),
            ptq1_row_source_asm!("p2", "v6", "2", "step4"),
            ptq1_row_source_asm!("p3", "v6", "3", "step4"),
            "fmul v6.4s, v6.4s, v17.4s",
            "fadd v0.4s, v0.4s, v6.4s",
            "subs {cnt}, {cnt}, #1",
            "b.ne 1b",
            "mov {ok}, #1",
            "b 3f",
            "2:",
            "mov {ok}, #0",
            "3:",
            p0 = inout(reg) $p0 => _,
            p1 = inout(reg) $p1 => _,
            p2 = inout(reg) $p2 => _,
            p3 = inout(reg) $p3 => _,
            act = inout(reg) $act => _,
            cnt = inout(reg) $cnt => _,
            step4 = in(reg) 4_usize,
            t0 = out(reg) _,
            t1 = out(reg) _,
            ok = out(reg) $ok,
            inout("v0") $sum_v,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") $pow_mid01,
            in("v23") $pow_mid23,
            in("v24") $pow_tail,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack, readonly),
        )
    };
}

/// Caller must guarantee `block_count > 0`, every `row_ptrs[r]` covers
/// `block_count * 28` readable bytes, and `act_ptr` covers `block_count`
/// `Ptq1CompactActivation` (`COMPACT = true`) or `Ptq1Activation` (`COMPACT = false`) elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_4rows_source_accum<const COMPACT: bool>(
    row_ptrs: [*const u8; 4],
    act_ptr: *const u8,
    block_count: usize,
    sums: &mut [f32; 4],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let mut sum_v = load_f32x4_neon(sums);
    let p0 = row_ptrs[0];
    let p1 = row_ptrs[1];
    let p2 = row_ptrs[2];
    let p3 = row_ptrs[3];
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    if COMPACT {
        // SAFETY: Caller guarantees `row_ptrs[0..4]` and `act_ptr` remain valid for
        // `block_count` 144-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_4rows_source_asm_loop!(
                p0, p1, p2, p3, act, cnt, ok, sum_v, pow_mid01, pow_mid23, pow_tail, "144"
            );
        }
    } else {
        // SAFETY: Caller guarantees `row_ptrs[0..4]` and `act_ptr` remain valid for
        // `block_count` 208-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_4rows_source_asm_loop!(
                p0, p1, p2, p3, act, cnt, ok, sum_v, pow_mid01, pow_mid23, pow_tail, "208"
            );
        }
    }
    if ok == 0 {
        return false;
    }
    store_f32x4_neon(sum_v, sums);
    true
}

macro_rules! ptq1_1row_source_asm_loop {
    (
        $p0:ident, $act:ident, $cnt:ident, $ok:ident, $sum_v:ident,
        $pow_mid01:ident, $pow_mid23:ident, $pow_tail:ident,
        $stride:literal
    ) => {
        core::arch::asm!(
            "movi v19.16b, #86",
            "movi v20.16b, #170",
            "movi v21.16b, #3",
            "1:",
            "add {t0}, {p0}, #26",
            "ldr h17, [{t0}]",
            "umov {t0:w}, v17.h[0]",
            "and {t0:w}, {t0:w}, #0x7fff",
            "lsr {t0:w}, {t0:w}, #10",
            "cmp {t0:w}, #30",
            "b.hi 2f",
            "fcvtl v17.4s, v17.4h",
            "ldr q16, [{act}]",
            "ldp q8, q9, [{act}, #16]",
            "ldp q10, q11, [{act}, #48]",
            "ldp q12, q13, [{act}, #80]",
            "ldp q14, q15, [{act}, #112]",
            concat!("add {act}, {act}, #", $stride),
            ptq1_row_source_asm!("p0", "v6", "0", "step4"),
            "fmul s6, s6, s17",
            "fadd s0, s0, s6",
            "subs {cnt}, {cnt}, #1",
            "b.ne 1b",
            "mov {ok}, #1",
            "b 3f",
            "2:",
            "mov {ok}, #0",
            "3:",
            p0 = inout(reg) $p0 => _,
            act = inout(reg) $act => _,
            cnt = inout(reg) $cnt => _,
            step4 = in(reg) 4_usize,
            t0 = out(reg) _,
            ok = out(reg) $ok,
            inout("v0") $sum_v,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") $pow_mid01,
            in("v23") $pow_mid23,
            in("v24") $pow_tail,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack, readonly),
        )
    };
}

/// Caller must guarantee `block_count > 0`, `row_ptr` covers `block_count * 28`
/// readable bytes, and `act_ptr` covers `block_count` `Ptq1CompactActivation`
/// (`COMPACT = true`) or `Ptq1Activation` (`COMPACT = false`) elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_1row_source_accum<const COMPACT: bool>(
    row_ptr: *const u8,
    act_ptr: *const u8,
    block_count: usize,
    sum: &mut f32,
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let mut sum_buf = [*sum, 0.0, 0.0, 0.0];
    let mut sum_v = load_f32x4_neon(&sum_buf);
    let p0 = row_ptr;
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    if COMPACT {
        // SAFETY: Caller guarantees `row_ptr` and `act_ptr` remain valid for
        // `block_count` 144-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_1row_source_asm_loop!(
                p0, act, cnt, ok, sum_v, pow_mid01, pow_mid23, pow_tail, "144"
            );
        }
    } else {
        // SAFETY: Caller guarantees `row_ptr` and `act_ptr` remain valid for
        // `block_count` 208-byte blocks; all clobbered SIMD registers are listed in operands.
        unsafe {
            ptq1_1row_source_asm_loop!(
                p0, act, cnt, ok, sum_v, pow_mid01, pow_mid23, pow_tail, "208"
            );
        }
    }
    if ok == 0 {
        return false;
    }
    store_f32x4_neon(sum_v, &mut sum_buf);
    *sum = sum_buf[0];
    true
}

macro_rules! ptq1_row_pinned_sve_asm {
    ($p:literal, $lane:literal, $rs_reg:literal, $rs_lane:literal, $row_idx:literal) => {
        concat!(
            "ldr q26, [{",
            $p,
            "}], #16\n",
            "fmul v25.4s, v16.4s, ",
            $rs_reg,
            ".s[",
            $rs_lane,
            "]\n",
            "shl v28.16b, v26.16b, #1\n",
            "shl v29.16b, v26.16b, #3\n",
            "add v28.16b, v28.16b, v26.16b\n",
            "add v29.16b, v29.16b, v26.16b\n",
            "mov v27.16b, v30.16b\n",
            "umulh z26.b, p0/m, z26.b, z21.b\n",
            "umulh z28.b, p0/m, z28.b, z21.b\n",
            "sdot v27.4s, v26.16b, v8.16b\n",
            "sdot v27.4s, v28.16b, v9.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[0]\n",
            "shl v28.16b, v29.16b, #1\n",
            "shl v26.16b, v29.16b, #3\n",
            "add v28.16b, v28.16b, v29.16b\n",
            "add v26.16b, v26.16b, v29.16b\n",
            "mov v27.16b, v31.16b\n",
            "umulh z29.b, p0/m, z29.b, z21.b\n",
            "umulh z28.b, p0/m, z28.b, z21.b\n",
            "sdot v27.4s, v29.16b, v10.16b\n",
            "sdot v27.4s, v28.16b, v11.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[1]\n",
            "ldr d28, [{",
            $p,
            "}], #12\n",
            "dup v28.2d, v28.d[0]\n",
            "mul v29.16b, v28.16b, v22.16b\n",
            "ldr q27, [{act}, #176]\n",
            "umulh z26.b, p0/m, z26.b, z21.b\n",
            "umulh z29.b, p0/m, z29.b, z21.b\n",
            "sdot v27.4s, v26.16b, v12.16b\n",
            "sdot v27.4s, v29.16b, v13.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[2]\n",
            "mul v26.16b, v28.16b, v23.16b\n",
            "dup v29.4h, v20.h[",
            $row_idx,
            "]\n",
            "mov v28.d[1], v29.d[0]\n",
            "mul v28.16b, v28.16b, v24.16b\n",
            "ldr q27, [{act}, #192]\n",
            "umulh z26.b, p0/m, z26.b, z21.b\n",
            "umulh z28.b, p0/m, z28.b, z21.b\n",
            "sdot v27.4s, v26.16b, v14.16b\n",
            "sdot v27.4s, v28.16b, v15.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[3]\n",
        )
    };
}

macro_rules! ptq1_8rows_pinned_sve_block_asm {
    () => {
        concat!(
            "ldr q16, [{act}]\n",
            "ldp q8, q9, [{act}, #16]\n",
            "ldp q10, q11, [{act}, #48]\n",
            "ldp q12, q13, [{act}, #80]\n",
            "ldp q14, q15, [{act}, #112]\n",
            "ldp q30, q31, [{act}, #144]\n",
            "ldr s25, [{p0}, #24]\n",
            "ldr s26, [{p1}, #24]\n",
            "ldr s27, [{p2}, #24]\n",
            "ldr s28, [{p3}, #24]\n",
            "trn1 v25.4s, v25.4s, v26.4s\n",
            "trn1 v27.4s, v27.4s, v28.4s\n",
            "trn1 v25.2d, v25.2d, v27.2d\n",
            "ldr s26, [{p4}, #24]\n",
            "ldr s27, [{p5}, #24]\n",
            "ldr s28, [{p6}, #24]\n",
            "ldr s29, [{p7}, #24]\n",
            "trn1 v26.4s, v26.4s, v27.4s\n",
            "trn1 v28.4s, v28.4s, v29.4s\n",
            "trn1 v26.2d, v26.2d, v28.2d\n",
            "uzp1 v20.8h, v25.8h, v26.8h\n",
            "uzp2 v28.8h, v25.8h, v26.8h\n",
            "fcvtl v17.4s, v28.4h\n",
            "fcvtl2 v18.4s, v28.8h\n",
            "bic v28.8h, #0x80, lsl #8\n",
            "umax v19.8h, v19.8h, v28.8h\n",
            ptq1_row_pinned_sve_asm!("p0", "v0", "v17", "0", "0"),
            ptq1_row_pinned_sve_asm!("p1", "v1", "v17", "1", "1"),
            ptq1_row_pinned_sve_asm!("p2", "v2", "v17", "2", "2"),
            ptq1_row_pinned_sve_asm!("p3", "v3", "v17", "3", "3"),
            ptq1_row_pinned_sve_asm!("p4", "v4", "v18", "0", "4"),
            ptq1_row_pinned_sve_asm!("p5", "v5", "v18", "1", "5"),
            ptq1_row_pinned_sve_asm!("p6", "v6", "v18", "2", "6"),
            ptq1_row_pinned_sve_asm!("p7", "v7", "v18", "3", "7"),
            "add {act}, {act}, #208\n",
        )
    };
}

macro_rules! ptq1_row_pinned_4sve_asm {
    ($p:literal, $lane:literal, $row_idx:literal) => {
        concat!(
            "ldr q26, [{",
            $p,
            "}], #16\n",
            "fmul v25.4s, v16.4s, v17.s[",
            $row_idx,
            "]\n",
            "shl v28.16b, v26.16b, #1\n",
            "shl v29.16b, v26.16b, #3\n",
            "add v28.16b, v28.16b, v26.16b\n",
            "add v29.16b, v29.16b, v26.16b\n",
            "mov v27.16b, v4.16b\n",
            "umulh z26.b, p0/m, z26.b, z21.b\n",
            "umulh z28.b, p0/m, z28.b, z21.b\n",
            "sdot v27.4s, v26.16b, v8.16b\n",
            "sdot v27.4s, v28.16b, v9.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[0]\n",
            "shl v28.16b, v29.16b, #1\n",
            "shl v26.16b, v29.16b, #3\n",
            "add v28.16b, v28.16b, v29.16b\n",
            "add v26.16b, v26.16b, v29.16b\n",
            "mov v27.16b, v5.16b\n",
            "umulh z29.b, p0/m, z29.b, z21.b\n",
            "umulh z28.b, p0/m, z28.b, z21.b\n",
            "sdot v27.4s, v29.16b, v10.16b\n",
            "sdot v27.4s, v28.16b, v11.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[1]\n",
            "ldr d28, [{",
            $p,
            "}], #12\n",
            "dup v28.2d, v28.d[0]\n",
            "mul v29.16b, v28.16b, v22.16b\n",
            "mov v27.16b, v6.16b\n",
            "umulh z26.b, p0/m, z26.b, z21.b\n",
            "umulh z29.b, p0/m, z29.b, z21.b\n",
            "sdot v27.4s, v26.16b, v12.16b\n",
            "sdot v27.4s, v29.16b, v13.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[2]\n",
            "mul v26.16b, v28.16b, v23.16b\n",
            "dup v29.4h, v20.h[",
            $row_idx,
            "]\n",
            "mov v28.d[1], v29.d[0]\n",
            "mul v28.16b, v28.16b, v24.16b\n",
            "mov v27.16b, v7.16b\n",
            "umulh z26.b, p0/m, z26.b, z21.b\n",
            "umulh z28.b, p0/m, z28.b, z21.b\n",
            "sdot v27.4s, v26.16b, v14.16b\n",
            "sdot v27.4s, v28.16b, v15.16b\n",
            "scvtf v27.4s, v27.4s\n",
            "fmla ",
            $lane,
            ".4s, v27.4s, v25.s[3]\n",
        )
    };
}

macro_rules! ptq1_4rows_pinned_sve_block_asm {
    () => {
        concat!(
            "ldr q16, [{act}]\n",
            "ldp q8, q9, [{act}, #16]\n",
            "ldp q10, q11, [{act}, #48]\n",
            "ldp q12, q13, [{act}, #80]\n",
            "ldp q14, q15, [{act}, #112]\n",
            "ldp q4, q5, [{act}, #144]\n",
            "ldp q6, q7, [{act}, #176]\n",
            "add {act}, {act}, #208\n",
            "ldr s25, [{p0}, #24]\n",
            "ldr s26, [{p1}, #24]\n",
            "ldr s27, [{p2}, #24]\n",
            "ldr s28, [{p3}, #24]\n",
            "trn1 v25.2s, v25.2s, v26.2s\n",
            "trn1 v27.2s, v27.2s, v28.2s\n",
            "uzp1 v20.4h, v25.4h, v27.4h\n",
            "uzp2 v28.4h, v25.4h, v27.4h\n",
            "fcvtl v17.4s, v28.4h\n",
            "bic v28.4h, #0x80, lsl #8\n",
            "umax v19.4h, v19.4h, v28.4h\n",
            ptq1_row_pinned_4sve_asm!("p0", "v0", "0"),
            ptq1_row_pinned_4sve_asm!("p1", "v1", "1"),
            ptq1_row_pinned_4sve_asm!("p2", "v2", "2"),
            ptq1_row_pinned_4sve_asm!("p3", "v3", "3"),
        )
    };
}

/// Caller must guarantee `has_sve()` and `dotprod`, `block_count > 0`, every
/// `row_ptrs[r]` covers `block_count * 28` readable bytes, and `act_ptr` covers
/// `block_count` `Ptq1Activation` elements.
#[expect(
    clippy::too_many_lines,
    reason = "Non-streaming SVE+NEON 8-row PTQ1 pinned asm kernel avoids stack spills."
)]
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_packed_8rows_pinned_sve(
    row_ptrs: [*const u8; 8],
    act_ptr: *const super::Ptq1Activation,
    block_count: usize,
    lanes: &mut [[f32; 4]; 8],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let mut l0 = load_f32x4_neon(&lanes[0]);
    let mut l1 = load_f32x4_neon(&lanes[1]);
    let mut l2 = load_f32x4_neon(&lanes[2]);
    let mut l3 = load_f32x4_neon(&lanes[3]);
    let mut l4 = load_f32x4_neon(&lanes[4]);
    let mut l5 = load_f32x4_neon(&lanes[5]);
    let mut l6 = load_f32x4_neon(&lanes[6]);
    let mut l7 = load_f32x4_neon(&lanes[7]);
    let p0 = row_ptrs[0];
    let p1 = row_ptrs[1];
    let p2 = row_ptrs[2];
    let p3 = row_ptrs[3];
    let p4 = row_ptrs[4];
    let p5 = row_ptrs[5];
    let p6 = row_ptrs[6];
    let p7 = row_ptrs[7];
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    // SAFETY: Caller verified non-streaming SVE + dotprod and valid extents
    // for all 8 rows and activations.
    unsafe {
        core::arch::asm!(
            ".arch_extension sve",
            "mov {t0}, #16",
            "whilelt p0.b, xzr, {t0}",
            "movi v19.2d, #0",
            "movi v21.16b, #3",
            "tst {cnt}, #1",
            "b.eq 1f",
            ptq1_8rows_pinned_sve_block_asm!(),
            "sub {cnt}, {cnt}, #1",
            "cbz {cnt}, 2f",
            "1:",
            "prfm pldl1keep, [{p0}, #112]",
            "prfm pldl1keep, [{p1}, #112]",
            "prfm pldl1keep, [{p2}, #112]",
            "prfm pldl1keep, [{p3}, #112]",
            "prfm pldl1keep, [{p4}, #112]",
            "prfm pldl1keep, [{p5}, #112]",
            "prfm pldl1keep, [{p6}, #112]",
            "prfm pldl1keep, [{p7}, #112]",
            ptq1_8rows_pinned_sve_block_asm!(),
            ptq1_8rows_pinned_sve_block_asm!(),
            "subs {cnt}, {cnt}, #2",
            "b.ne 1b",
            "2:",
            "umaxv h28, v19.8h",
            "fmov {t0:w}, s28",
            "lsr {t0:w}, {t0:w}, #10",
            "cmp {t0:w}, #30",
            "cset {ok}, ls",
            p0 = inout(reg) p0 => _,
            p1 = inout(reg) p1 => _,
            p2 = inout(reg) p2 => _,
            p3 = inout(reg) p3 => _,
            p4 = inout(reg) p4 => _,
            p5 = inout(reg) p5 => _,
            p6 = inout(reg) p6 => _,
            p7 = inout(reg) p7 => _,
            act = inout(reg) act => _,
            cnt = inout(reg) cnt => _,
            t0 = out(reg) _,
            ok = out(reg) ok,
            inout("v0") l0,
            inout("v1") l1,
            inout("v2") l2,
            inout("v3") l3,
            inout("v4") l4,
            inout("v5") l5,
            inout("v6") l6,
            inout("v7") l7,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") pow_mid01,
            in("v23") pow_mid23,
            in("v24") pow_tail,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            out("p0") _,
            options(nostack, readonly),
        );
    }
    if ok == 0 {
        return false;
    }
    store_f32x4_neon(l0, &mut lanes[0]);
    store_f32x4_neon(l1, &mut lanes[1]);
    store_f32x4_neon(l2, &mut lanes[2]);
    store_f32x4_neon(l3, &mut lanes[3]);
    store_f32x4_neon(l4, &mut lanes[4]);
    store_f32x4_neon(l5, &mut lanes[5]);
    store_f32x4_neon(l6, &mut lanes[6]);
    store_f32x4_neon(l7, &mut lanes[7]);
    true
}

/// Caller must guarantee `has_sve()` and `dotprod`, `block_count > 0`, every
/// `row_ptrs[r]` covers `block_count * 28` readable bytes, and `act_ptr` covers
/// `block_count` `Ptq1Activation` elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_packed_16rows_pinned_sve(
    row_ptrs: [*const u8; 16],
    act_ptr: *const super::Ptq1Activation,
    block_count: usize,
    lanes: &mut [[f32; 4]; 16],
) -> bool {
    const K_TILE: usize = 16;
    if block_count == 0 {
        return true;
    }
    for k_base in (0..block_count).step_by(K_TILE) {
        let tile_len = (block_count - k_base).min(K_TILE);
        // SAFETY: `k_base < block_count` and caller guarantees `act_ptr` covers `block_count` blocks.
        let tile_act = unsafe { act_ptr.add(k_base) };
        let row_byte_off = k_base * 28;
        for (half, lanes8) in lanes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let rbase = half * 8;
            if half == 0 {
                for &next_row in &row_ptrs[8..] {
                    // SAFETY: `row_byte_off < block_count * 28` and caller guarantees every row covers `block_count * 28` bytes.
                    let next_ptr = unsafe { next_row.add(row_byte_off) };
                    prefetch_l1(next_ptr);
                }
            }
            let ptrs8: [*const u8; 8] = std::array::from_fn(|r| {
                // SAFETY: `row_byte_off < block_count * 28` and caller guarantees every row covers `block_count * 28` bytes.
                unsafe { row_ptrs[rbase + r].add(row_byte_off) }
            });
            // SAFETY: `ptrs8` and `tile_act` remain valid for `tile_len` blocks; `sve` and `dotprod` were verified by caller.
            let ok = unsafe { ptq1_packed_8rows_pinned_sve(ptrs8, tile_act, tile_len, lanes8) };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// Caller must guarantee `has_sve()` and `dotprod`, `block_count > 0`, every
/// `row_ptrs[r]` covers `block_count * 28` readable bytes, and `act_ptr` covers
/// `block_count` `Ptq1Activation` elements.
#[target_feature(enable = "neon,dotprod")]
unsafe fn ptq1_packed_4rows_pinned_sve(
    row_ptrs: [*const u8; 4],
    act_ptr: *const super::Ptq1Activation,
    block_count: usize,
    lanes: &mut [[f32; 4]; 4],
) -> bool {
    if block_count == 0 {
        return true;
    }
    let pow_mid01 = load_u8x16(&PTQ1_POW3_MID_01);
    let pow_mid23 = load_u8x16(&PTQ1_POW3_MID_23);
    let pow_tail = load_u8x16(&PTQ1_POW3_TAIL);
    let mut l0 = load_f32x4_neon(&lanes[0]);
    let mut l1 = load_f32x4_neon(&lanes[1]);
    let mut l2 = load_f32x4_neon(&lanes[2]);
    let mut l3 = load_f32x4_neon(&lanes[3]);
    let p0 = row_ptrs[0];
    let p1 = row_ptrs[1];
    let p2 = row_ptrs[2];
    let p3 = row_ptrs[3];
    let act = act_ptr;
    let cnt = block_count;
    let ok: usize;

    // SAFETY: Caller verified non-streaming SVE + dotprod and valid extents
    // for all 4 rows and activations.
    unsafe {
        core::arch::asm!(
            ".arch_extension sve",
            "mov {t0}, #16",
            "whilelt p0.b, xzr, {t0}",
            "movi v19.2d, #0",
            "movi v21.16b, #3",
            "tst {cnt}, #1",
            "b.eq 1f",
            ptq1_4rows_pinned_sve_block_asm!(),
            "sub {cnt}, {cnt}, #1",
            "cbz {cnt}, 2f",
            "1:",
            "prfm pldl1keep, [{p0}, #112]",
            "prfm pldl1keep, [{p1}, #112]",
            "prfm pldl1keep, [{p2}, #112]",
            "prfm pldl1keep, [{p3}, #112]",
            ptq1_4rows_pinned_sve_block_asm!(),
            ptq1_4rows_pinned_sve_block_asm!(),
            "subs {cnt}, {cnt}, #2",
            "b.ne 1b",
            "2:",
            "umaxv h28, v19.4h",
            "fmov {t0:w}, s28",
            "lsr {t0:w}, {t0:w}, #10",
            "cmp {t0:w}, #30",
            "cset {ok}, ls",
            p0 = inout(reg) p0 => _,
            p1 = inout(reg) p1 => _,
            p2 = inout(reg) p2 => _,
            p3 = inout(reg) p3 => _,
            act = inout(reg) act => _,
            cnt = inout(reg) cnt => _,
            t0 = out(reg) _,
            ok = out(reg) ok,
            inout("v0") l0,
            inout("v1") l1,
            inout("v2") l2,
            inout("v3") l3,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            in("v22") pow_mid01,
            in("v23") pow_mid23,
            in("v24") pow_tail,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            out("p0") _,
            options(nostack, readonly),
        );
    }
    if ok == 0 {
        return false;
    }
    store_f32x4_neon(l0, &mut lanes[0]);
    store_f32x4_neon(l1, &mut lanes[1]);
    store_f32x4_neon(l2, &mut lanes[2]);
    store_f32x4_neon(l3, &mut lanes[3]);
    true
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_rows_pinned_dotprod<const ROWS: usize, const COMPACT: bool>(
    rows: [&[u8]; ROWS],
    act_ptr: *const u8,
    block_count: usize,
    sve_act: Option<&[super::Ptq1Activation]>,
) -> Option<[f32; ROWS]> {
    let mut out = [0.0_f32; ROWS];
    if ROWS == 1 {
        let mut lanes = [0.0_f32; 4];
        // SAFETY: Safe parent checked `rows[0].len() == block_count * 28`.
        let ok = unsafe {
            ptq1_1row_pinned_accum::<COMPACT>(rows[0].as_ptr(), act_ptr, block_count, &mut lanes)
        };
        if !ok {
            return None;
        }
        let val = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        out[0] = val;
        return val.is_finite().then_some(out);
    }
    if ROWS == 4 {
        let mut lanes = [[0.0_f32; 4]; 4];
        let ptrs = [
            rows[0].as_ptr(),
            rows[1].as_ptr(),
            rows[2].as_ptr(),
            rows[3].as_ptr(),
        ];
        let ok = if let Some(sve_slice) = sve_act {
            // SAFETY: Safe parent checked `rows[0..4]` extents; `sve` was runtime-verified.
            unsafe {
                ptq1_packed_4rows_pinned_sve(ptrs, sve_slice.as_ptr(), block_count, &mut lanes)
            }
        } else {
            // SAFETY: Safe parent checked `rows[0..4]` each have `block_count * 28` bytes.
            unsafe {
                ptq1_4rows_pinned_interleaved_accum::<COMPACT>(
                    ptrs,
                    act_ptr,
                    block_count,
                    &mut lanes,
                )
            }
        };
        if !ok {
            return None;
        }
        for (dst, l) in out.iter_mut().zip(lanes) {
            *dst = (l[0] + l[1]) + (l[2] + l[3]);
        }
        return out.iter().all(|v| v.is_finite()).then_some(out);
    }
    if ROWS == 16 {
        let mut lanes = [[0.0_f32; 4]; 16];
        let ptrs: [*const u8; 16] = std::array::from_fn(|r| rows[r].as_ptr());
        let ok = if let Some(sve_slice) = sve_act {
            // SAFETY: Safe parent checked all 16 rows extents; `sve` was runtime-verified.
            unsafe {
                ptq1_packed_16rows_pinned_sve(ptrs, sve_slice.as_ptr(), block_count, &mut lanes)
            }
        } else {
            // SAFETY: Safe parent checked all 16 rows have `block_count * 28` bytes.
            unsafe {
                ptq1_16rows_pinned_interleaved_accum::<COMPACT>(
                    ptrs,
                    act_ptr,
                    block_count,
                    &mut lanes,
                )
            }
        };
        if !ok {
            return None;
        }
        for (dst, l) in out.iter_mut().zip(lanes) {
            *dst = (l[0] + l[1]) + (l[2] + l[3]);
        }
        return out.iter().all(|v| v.is_finite()).then_some(out);
    }
    for (rows8, dst8) in rows
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<8>().0)
    {
        let mut lanes = [[0.0_f32; 4]; 8];
        let ptrs: [*const u8; 8] = std::array::from_fn(|r| rows8[r].as_ptr());
        let ok = if let Some(sve_slice) = sve_act {
            // SAFETY: Safe parent checked every row in `rows8` extents; `sve` was runtime-verified.
            unsafe {
                ptq1_packed_8rows_pinned_sve(ptrs, sve_slice.as_ptr(), block_count, &mut lanes)
            }
        } else {
            // SAFETY: Safe parent checked every row in `rows8` has `block_count * 28` bytes.
            unsafe { ptq1_8rows_pinned_accum::<COMPACT>(ptrs, act_ptr, block_count, &mut lanes) }
        };
        if !ok {
            return None;
        }
        for (dst, l) in dst8.iter_mut().zip(lanes) {
            *dst = (l[0] + l[1]) + (l[2] + l[3]);
        }
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_rows_source_dotprod<const ROWS: usize, const COMPACT: bool>(
    rows: [&[u8]; ROWS],
    act_ptr: *const u8,
    block_count: usize,
) -> Option<[f32; ROWS]> {
    let mut out = [0.0_f32; ROWS];
    if ROWS == 1 {
        let mut sum = 0.0_f32;
        // SAFETY: Safe parent checked `rows[0].len() == block_count * 28`.
        let ok = unsafe {
            ptq1_1row_source_accum::<COMPACT>(rows[0].as_ptr(), act_ptr, block_count, &mut sum)
        };
        if !ok {
            return None;
        }
        out[0] = sum;
        return sum.is_finite().then_some(out);
    }
    if ROWS == 4 {
        let ptrs = [
            rows[0].as_ptr(),
            rows[1].as_ptr(),
            rows[2].as_ptr(),
            rows[3].as_ptr(),
        ];
        let mut sums = [0.0_f32; 4];
        // SAFETY: Safe parent checked `rows[0..4]` each have `block_count * 28` bytes.
        let ok =
            unsafe { ptq1_4rows_source_accum::<COMPACT>(ptrs, act_ptr, block_count, &mut sums) };
        if !ok {
            return None;
        }
        out.copy_from_slice(&sums);
        return out.iter().all(|v| v.is_finite()).then_some(out);
    }
    for (rows8, dst8) in rows
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<8>().0)
    {
        let ptrs: [*const u8; 8] = std::array::from_fn(|r| rows8[r].as_ptr());
        let mut sums = [0.0_f32; 8];
        // SAFETY: Safe parent checked every row in `rows8` has `block_count * 28` bytes.
        let ok =
            unsafe { ptq1_8rows_source_accum::<COMPACT>(ptrs, act_ptr, block_count, &mut sums) };
        if !ok {
            return None;
        }
        dst8.copy_from_slice(&sums);
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_packed_rows_dotprod<const ROWS: usize, const PINNED: bool>(
    rows: [&[u8]; ROWS],
    activation: &[super::Ptq1Activation],
    sve: bool,
) -> Option<[f32; ROWS]> {
    let act_ptr = activation.as_ptr().cast::<u8>();
    if PINNED {
        ptq1_rows_pinned_dotprod::<ROWS, false>(
            rows,
            act_ptr,
            activation.len(),
            sve.then_some(activation),
        )
    } else {
        ptq1_rows_source_dotprod::<ROWS, false>(rows, act_ptr, activation.len())
    }
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_compact_rows_dotprod<const ROWS: usize, const PINNED: bool>(
    rows: [&[u8]; ROWS],
    activation: &[super::Ptq1CompactActivation],
) -> Option<[f32; ROWS]> {
    let act_ptr = activation.as_ptr().cast::<u8>();
    if PINNED {
        ptq1_rows_pinned_dotprod::<ROWS, true>(rows, act_ptr, activation.len(), None)
    } else {
        ptq1_rows_source_dotprod::<ROWS, true>(rows, act_ptr, activation.len())
    }
}

fn ptq1_pack_chunk_compact_activations<A: super::Q8ActivationView>(
    activation: &[A],
    chunk_start: usize,
    dst: &mut [super::Ptq1CompactActivation],
) {
    for (k, slot) in dst.iter_mut().enumerate() {
        let g_base = (chunk_start + k) * 4;
        let g0 = &activation[g_base];
        let g1 = &activation[g_base + 1];
        let g2 = &activation[g_base + 2];
        let g3 = &activation[g_base + 3];
        *slot = super::Ptq1CompactActivation::from_groups(
            [g0.scale(), g1.scale(), g2.scale(), g3.scale()],
            [g0.values(), g1.values(), g2.values(), g3.values()],
        );
    }
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_pinned_chunk<const ROWS: usize>(
    rows: [&[u8]; ROWS],
    byte_off: usize,
    act_ptr: *const u8,
    chunk_blocks: usize,
    lanes: &mut [[f32; 4]; ROWS],
) -> bool {
    if ROWS == 1 {
        let mut l1 = lanes[0];
        let p0 = rows[0][byte_off..].as_ptr();
        // SAFETY: `rows[0][byte_off..]` has at least `chunk_blocks * 28` readable bytes.
        let ok = unsafe { ptq1_1row_pinned_accum::<true>(p0, act_ptr, chunk_blocks, &mut l1) };
        if !ok {
            return false;
        }
        lanes[0] = l1;
        return true;
    }
    if ROWS == 4 {
        let mut l4: [[f32; 4]; 4] = [lanes[0], lanes[1], lanes[2], lanes[3]];
        let ptrs: [*const u8; 4] = std::array::from_fn(|r| rows[r][byte_off..].as_ptr());
        // SAFETY: Each `rows[r][byte_off..]` has at least `chunk_blocks * 28` readable bytes.
        let ok = unsafe {
            ptq1_4rows_pinned_interleaved_accum::<true>(ptrs, act_ptr, chunk_blocks, &mut l4)
        };
        if !ok {
            return false;
        }
        lanes[..4].copy_from_slice(&l4);
        return true;
    }
    if ROWS == 16 {
        let mut l16: [[f32; 4]; 16] = std::array::from_fn(|r| lanes[r]);
        let ptrs: [*const u8; 16] = std::array::from_fn(|r| rows[r][byte_off..].as_ptr());
        // SAFETY: Each `rows[r][byte_off..]` has at least `chunk_blocks * 28` readable bytes.
        let ok = unsafe {
            ptq1_16rows_pinned_interleaved_accum::<true>(ptrs, act_ptr, chunk_blocks, &mut l16)
        };
        if !ok {
            return false;
        }
        lanes.copy_from_slice(&l16);
        return true;
    }
    for (rows8, lanes8) in rows
        .as_chunks::<8>()
        .0
        .iter()
        .zip(lanes.as_chunks_mut::<8>().0)
    {
        let mut l8 = *lanes8;
        let ptrs: [*const u8; 8] = std::array::from_fn(|r| rows8[r][byte_off..].as_ptr());
        // SAFETY: Each `rows8[r][byte_off..]` has at least `chunk_blocks * 28` readable bytes.
        let ok = unsafe { ptq1_8rows_pinned_accum::<true>(ptrs, act_ptr, chunk_blocks, &mut l8) };
        if !ok {
            return false;
        }
        lanes8.copy_from_slice(&l8);
    }
    true
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_source_chunk<const ROWS: usize>(
    rows: [&[u8]; ROWS],
    byte_off: usize,
    act_ptr: *const u8,
    chunk_blocks: usize,
    out: &mut [f32; ROWS],
) -> bool {
    if ROWS == 1 {
        let mut s1 = out[0];
        let p0 = rows[0][byte_off..].as_ptr();
        // SAFETY: `rows[0][byte_off..]` has at least `chunk_blocks * 28` readable bytes.
        let ok = unsafe { ptq1_1row_source_accum::<true>(p0, act_ptr, chunk_blocks, &mut s1) };
        if !ok {
            return false;
        }
        out[0] = s1;
        return true;
    }
    if ROWS == 4 {
        let mut s4 = [out[0], out[1], out[2], out[3]];
        let ptrs: [*const u8; 4] = std::array::from_fn(|r| rows[r][byte_off..].as_ptr());
        // SAFETY: Each `rows[r][byte_off..]` has at least `chunk_blocks * 28` readable bytes.
        let ok = unsafe { ptq1_4rows_source_accum::<true>(ptrs, act_ptr, chunk_blocks, &mut s4) };
        if !ok {
            return false;
        }
        out[..4].copy_from_slice(&s4);
        return true;
    }
    for (rows8, out8) in rows
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<8>().0)
    {
        let mut s8 = *out8;
        let ptrs: [*const u8; 8] = std::array::from_fn(|r| rows8[r][byte_off..].as_ptr());
        // SAFETY: Each `rows8[r][byte_off..]` has at least `chunk_blocks * 28` readable bytes.
        let ok = unsafe { ptq1_8rows_source_accum::<true>(ptrs, act_ptr, chunk_blocks, &mut s8) };
        if !ok {
            return false;
        }
        out8.copy_from_slice(&s8);
    }
    true
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_rows_dotprod<const ROWS: usize, const PINNED: bool, A: super::Q8ActivationView>(
    rows: [&[u8]; ROWS],
    activation: &[A],
) -> Option<[f32; ROWS]> {
    const CHUNK_BLOCKS: usize = 16;
    let total_blocks = rows[0].len() / 28;
    if total_blocks == 0 {
        return None;
    }
    let mut act_buf = [super::Ptq1CompactActivation::zeroed(); CHUNK_BLOCKS];
    let mut out = [0.0_f32; ROWS];
    let mut lanes = [[0.0_f32; 4]; ROWS];

    for chunk_start in (0..total_blocks).step_by(CHUNK_BLOCKS) {
        let chunk_blocks = (total_blocks - chunk_start).min(CHUNK_BLOCKS);
        ptq1_pack_chunk_compact_activations(activation, chunk_start, &mut act_buf[..chunk_blocks]);
        let byte_off = chunk_start * 28;
        let act_ptr = act_buf.as_ptr().cast::<u8>();
        let ok = if PINNED {
            ptq1_scaled_pinned_chunk(rows, byte_off, act_ptr, chunk_blocks, &mut lanes)
        } else {
            ptq1_scaled_source_chunk(rows, byte_off, act_ptr, chunk_blocks, &mut out)
        };
        if !ok {
            return None;
        }
    }
    if PINNED {
        for (dst, l) in out.iter_mut().zip(lanes) {
            *dst = (l[0] + l[1]) + (l[2] + l[3]);
        }
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_8x_2_pinned_dotprod<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32};

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut lanes = [[vdupq_n_f32(0.0); 2]; 8];
    for block_idx in 0..block_count {
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        for group in 0..4 {
            let act0 = &tokens[0][block_idx * 4 + group];
            let act1 = &tokens[1][block_idx * 4 + group];
            let ah0 = act0.values().as_chunks::<16>().0;
            let ah1 = act1.values().as_chunks::<16>().0;
            let a00 = load_s8x16(&ah0[0]);
            let a01 = load_s8x16(&ah0[1]);
            let a10 = load_s8x16(&ah1[0]);
            let a11 = load_s8x16(&ah1[1]);
            let s0 = act0.scale();
            let s1 = act1.scale();
            for (r, (&block, &rs)) in blocks.iter().zip(row_scales.iter()).enumerate() {
                let (w0, w1) = unpack_ptq1_group(block, group);
                let d0 = sdot32_vec(w0, w1, a00, a01);
                let d1 = sdot32_vec(w0, w1, a10, a11);
                lanes[r][0] = vfmaq_f32(lanes[r][0], vcvtq_f32_s32(d0), vdupq_n_f32(rs * s0));
                lanes[r][1] = vfmaq_f32(lanes[r][1], vcvtq_f32_s32(d1), vdupq_n_f32(rs * s1));
            }
        }
    }
    *out = [[0.0_f32; 8]; 8];
    for (r, row_lanes) in lanes.into_iter().enumerate() {
        for (t, lane) in row_lanes.into_iter().enumerate() {
            let mut l = [0.0_f32; 4];
            store_f32x4_neon(lane, &mut l);
            out[r][t] = (l[0] + l[1]) + (l[2] + l[3]);
        }
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_8x_n_pinned_dotprod<const N_TOK: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32};

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut lanes = [[[0.0_f32; 4]; N_TOK]; 8];
    for block_idx in 0..block_count {
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        for group in 0..4 {
            let a_scales: [f32; N_TOK] =
                std::array::from_fn(|t| tokens[t][block_idx * 4 + group].scale());
            let acts: [(int8x16_t, int8x16_t); N_TOK] = std::array::from_fn(|t| {
                let ah = tokens[t][block_idx * 4 + group]
                    .values()
                    .as_chunks::<16>()
                    .0;
                (load_s8x16(&ah[0]), load_s8x16(&ah[1]))
            });
            for (r, (&block, &rs)) in blocks.iter().zip(row_scales.iter()).enumerate() {
                let (w0, w1) = unpack_ptq1_group(block, group);
                for (t, ((&(a0, a1), &a_s), lane_buf)) in acts
                    .iter()
                    .zip(a_scales.iter())
                    .zip(lanes[r].iter_mut())
                    .enumerate()
                {
                    let _ = t;
                    let sdot = sdot32_vec(w0, w1, a0, a1);
                    let cur = load_f32x4_neon(lane_buf);
                    let next = vfmaq_f32(cur, vcvtq_f32_s32(sdot), vdupq_n_f32(rs * a_s));
                    store_f32x4_neon(next, lane_buf);
                }
            }
        }
    }
    *out = [[0.0_f32; 8]; 8];
    for (r, row_lanes) in lanes.iter().enumerate() {
        for (t, l) in row_lanes.iter().enumerate() {
            out[r][t] = (l[0] + l[1]) + (l[2] + l[3]);
        }
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn ptq1_scaled_8x_pairs_source_i8mm<
    const PAIRS: usize,
    const HAS_ODD: bool,
    A: super::Q8ActivationView,
>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vaddq_f32, vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut sums_pair = [[[0.0_f32; 4]; PAIRS]; 4];
    let mut sums_odd = [[0.0_f32; 4]; 4];
    let zero_s32 = vdupq_n_s32(0);

    for block_idx in 0..block_count {
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        for row_pair in 0..4 {
            let r0 = row_pair * 2;
            let r1 = r0 + 1;
            let t_r0 = unpack_ptq1_vectors(blocks[r0]);
            let t_r1 = unpack_ptq1_vectors(blocks[r1]);
            let mut dot_sum_pairs = [vdupq_n_f32(0.0); PAIRS];
            let mut dot_sum_odd = vdupq_n_f32(0.0);
            for group in 0..4 {
                let (w_h0_lo, w_h0_hi) = pair_s8_lo_hi(t_r0[group * 2], t_r1[group * 2]);
                let (w_h1_lo, w_h1_hi) = pair_s8_lo_hi(t_r0[group * 2 + 1], t_r1[group * 2 + 1]);
                for (p, dot_sum) in dot_sum_pairs.iter_mut().enumerate() {
                    let act0 = &tokens[2 * p][block_idx * 4 + group];
                    let act1 = &tokens[2 * p + 1][block_idx * 4 + group];
                    let a0_h = act0.values().as_chunks::<16>().0;
                    let a1_h = act1.values().as_chunks::<16>().0;
                    let (a_h0_lo, a_h0_hi) =
                        pair_s8_lo_hi(load_s8x16(&a0_h[0]), load_s8x16(&a1_h[0]));
                    let (a_h1_lo, a_h1_hi) =
                        pair_s8_lo_hi(load_s8x16(&a0_h[1]), load_s8x16(&a1_h[1]));
                    let mut acc = smmla_s32(zero_s32, w_h0_lo, a_h0_lo);
                    acc = smmla_s32(acc, w_h0_hi, a_h0_hi);
                    acc = smmla_s32(acc, w_h1_lo, a_h1_lo);
                    acc = smmla_s32(acc, w_h1_hi, a_h1_hi);
                    let as_vec =
                        load_f32x4_neon(&[act0.scale(), act1.scale(), act0.scale(), act1.scale()]);
                    *dot_sum = vaddq_f32(*dot_sum, vmulq_f32(vcvtq_f32_s32(acc), as_vec));
                }
                if HAS_ODD {
                    let act_odd = &tokens[PAIRS * 2][block_idx * 4 + group];
                    let ao_h = act_odd.values().as_chunks::<16>().0;
                    let ao0 = load_s8x16(&ao_h[0]);
                    let ao1 = load_s8x16(&ao_h[1]);
                    let s0 = sdot32_vec(t_r0[group * 2], t_r0[group * 2 + 1], ao0, ao1);
                    let s1 = sdot32_vec(t_r1[group * 2], t_r1[group * 2 + 1], ao0, ao1);
                    let dots_01 = reduce4_s32x4_addp(s0, s1, zero_s32, zero_s32);
                    dot_sum_odd = vaddq_f32(
                        dot_sum_odd,
                        vmulq_f32(vcvtq_f32_s32(dots_01), vdupq_n_f32(act_odd.scale())),
                    );
                }
            }
            let rs0 = row_scales[r0];
            let rs1 = row_scales[r1];
            let rs_01 = load_f32x4_neon(&[rs0, rs0, rs1, rs1]);
            for (p, &dot_sum) in dot_sum_pairs.iter().enumerate() {
                let cur = load_f32x4_neon(&sums_pair[row_pair][p]);
                let next = vaddq_f32(cur, vmulq_f32(rs_01, dot_sum));
                store_f32x4_neon(next, &mut sums_pair[row_pair][p]);
            }
            if HAS_ODD {
                let rs_odd = load_f32x4_neon(&[rs0, rs1, 0.0, 0.0]);
                let cur = load_f32x4_neon(&sums_odd[row_pair]);
                let next = vaddq_f32(cur, vmulq_f32(rs_odd, dot_sum_odd));
                store_f32x4_neon(next, &mut sums_odd[row_pair]);
            }
        }
    }

    *out = [[0.0_f32; 8]; 8];
    for row_pair in 0..4 {
        let r0 = row_pair * 2;
        let r1 = r0 + 1;
        for (p, pair_vals) in sums_pair[row_pair].iter().enumerate() {
            out[r0][2 * p] = pair_vals[0];
            out[r0][2 * p + 1] = pair_vals[1];
            out[r1][2 * p] = pair_vals[2];
            out[r1][2 * p + 1] = pair_vals[3];
        }
        if HAS_ODD {
            out[r0][PAIRS * 2] = sums_odd[row_pair][0];
            out[r1][PAIRS * 2] = sums_odd[row_pair][1];
        }
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_8x_n_source_dotprod<const N_TOK: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vaddq_f32, vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut sums = [[0.0_f32; 8]; 8];
    let zero_s32 = vdupq_n_s32(0);

    for block_idx in 0..block_count {
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        let mut dot_sum_lo = [vdupq_n_f32(0.0); 8];
        let mut dot_sum_hi = [vdupq_n_f32(0.0); 8];
        for group in 0..4 {
            let a_scales: [f32; 8] = std::array::from_fn(|t| {
                if t < N_TOK {
                    tokens[t][block_idx * 4 + group].scale()
                } else {
                    0.0
                }
            });
            let acts: [(int8x16_t, int8x16_t); N_TOK] = std::array::from_fn(|t| {
                let ah = tokens[t][block_idx * 4 + group]
                    .values()
                    .as_chunks::<16>()
                    .0;
                (load_s8x16(&ah[0]), load_s8x16(&ah[1]))
            });
            let as_lo = load_f32x4_neon(&[a_scales[0], a_scales[1], a_scales[2], a_scales[3]]);
            let as_hi = load_f32x4_neon(&[a_scales[4], a_scales[5], a_scales[6], a_scales[7]]);
            for (r, &block) in blocks.iter().enumerate() {
                let (w0, w1) = unpack_ptq1_group(block, group);
                let l0 = sdot32_vec(w0, w1, acts[0].0, acts[0].1);
                let l1 = if N_TOK > 1 {
                    sdot32_vec(w0, w1, acts[1].0, acts[1].1)
                } else {
                    zero_s32
                };
                let l2 = if N_TOK > 2 {
                    sdot32_vec(w0, w1, acts[2].0, acts[2].1)
                } else {
                    zero_s32
                };
                let l3 = if N_TOK > 3 {
                    sdot32_vec(w0, w1, acts[3].0, acts[3].1)
                } else {
                    zero_s32
                };
                let d_lo = vcvtq_f32_s32(reduce4_s32x4_addp(l0, l1, l2, l3));
                dot_sum_lo[r] = vaddq_f32(dot_sum_lo[r], vmulq_f32(d_lo, as_lo));
                if N_TOK > 4 {
                    let l4 = sdot32_vec(w0, w1, acts[4].0, acts[4].1);
                    let l5 = if N_TOK > 5 {
                        sdot32_vec(w0, w1, acts[5].0, acts[5].1)
                    } else {
                        zero_s32
                    };
                    let l6 = if N_TOK > 6 {
                        sdot32_vec(w0, w1, acts[6].0, acts[6].1)
                    } else {
                        zero_s32
                    };
                    let l7 = if N_TOK > 7 {
                        sdot32_vec(w0, w1, acts[7].0, acts[7].1)
                    } else {
                        zero_s32
                    };
                    let d_hi = vcvtq_f32_s32(reduce4_s32x4_addp(l4, l5, l6, l7));
                    dot_sum_hi[r] = vaddq_f32(dot_sum_hi[r], vmulq_f32(d_hi, as_hi));
                }
            }
        }
        for (r, &rs) in row_scales.iter().enumerate() {
            let rs_vec = vdupq_n_f32(rs);
            let quads = sums[r].as_chunks_mut::<4>().0;
            let cur_lo = load_f32x4_neon(&quads[0]);
            let next_lo = vaddq_f32(cur_lo, vmulq_f32(rs_vec, dot_sum_lo[r]));
            store_f32x4_neon(next_lo, &mut quads[0]);
            if N_TOK > 4 {
                let cur_hi = load_f32x4_neon(&quads[1]);
                let next_hi = vaddq_f32(cur_hi, vmulq_f32(rs_vec, dot_sum_hi[r]));
                store_f32x4_neon(next_hi, &mut quads[1]);
            }
        }
    }
    *out = sums;
    for row in out.iter_mut() {
        row[N_TOK..].fill(0.0);
    }
    out.iter().flatten().all(|v| v.is_finite()).then_some(())
}

#[inline]
#[target_feature(enable = "neon")]
fn ptq1_pinned_reduce_odd_acc(
    acc_odd: [core::arch::aarch64::float32x4_t; 2],
    r0: usize,
    odd_token_idx: usize,
    out_buf: &mut [[f32; 8]; 8],
) -> Option<()> {
    for (dr, lane_vec) in acc_odd.into_iter().enumerate() {
        let mut l = [0.0_f32; 4];
        store_f32x4_neon(lane_vec, &mut l);
        let val = (l[0] + l[1]) + (l[2] + l[3]);
        if !val.is_finite() {
            return None;
        }
        out_buf[r0 + dr][odd_token_idx] = val;
    }
    Some(())
}

#[inline]
#[target_feature(enable = "neon,i8mm,dotprod")]
fn ptq1_pinned_pair_half_row_pair_i8mm<
    const PAIR_START: usize,
    const PAIR_COUNT: usize,
    const HAS_ODD: bool,
    const USE_PANELS: bool,
    const CHECK_SCALES: bool,
    A: super::Q8ActivationView,
>(
    row_pair: &[&[[u8; 28]]; 2],
    tokens: &[&[A]],
    panels: &[&[super::Ptq1PinnedI8mmPairBlock]],
    r0: usize,
    odd_token_idx: usize,
    out_buf: &mut [[f32; 8]; 8],
    umax_scales: &mut core::arch::aarch64::uint16x4_t,
) -> Option<()> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vcvtq_f32_s32, vdup_n_u16, vdupq_laneq_f32, vdupq_n_f32, vfmaq_f32,
        vld1_u16, vmax_u16, vmulq_f32, vreinterpret_f16_u16,
    };

    let block_count = row_pair[0].len();
    let mut acc_pairs = [[vdupq_n_f32(0.0); 4]; PAIR_COUNT];
    let mut acc_odd = [vdupq_n_f32(0.0); 2];
    let zero_s32 = vdupq_n_s32(0);
    let mask_7fff = vdup_n_u16(0x7fff);

    for block_idx in 0..block_count {
        prefetch_row_blocks(row_pair, block_idx, block_count);
        let b0 = &row_pair[0][block_idx];
        let b1 = &row_pair[1][block_idx];
        let s_arr = [
            ptq1_scale_u16(b0),
            ptq1_scale_u16(b0),
            ptq1_scale_u16(b1),
            ptq1_scale_u16(b1),
        ];
        // SAFETY: `s_arr` is an initialized four-element `u16` array.
        let raw = unsafe { vld1_u16(s_arr.as_ptr()) };
        if CHECK_SCALES {
            *umax_scales = vmax_u16(*umax_scales, vand_u16(raw, mask_7fff));
        }
        let rs = vcvt_f32_f16(vreinterpret_f16_u16(raw));
        let [t0_0, t0_1, t0_2, t0_3, t0_4, t0_5, t0_6, t0_7] = unpack_ptq1_vectors(b0);
        let [t1_0, t1_1, t1_2, t1_3, t1_4, t1_5, t1_6, t1_7] = unpack_ptq1_vectors(b1);
        let groups = [
            (t0_0, t0_1, t1_0, t1_1),
            (t0_2, t0_3, t1_2, t1_3),
            (t0_4, t0_5, t1_4, t1_5),
            (t0_6, t0_7, t1_6, t1_7),
        ];
        let act_base = block_idx * 4;
        for (group, (w0_a, w0_b, w1_a, w1_b)) in groups.into_iter().enumerate() {
            let act_idx = act_base + group;
            if PAIR_COUNT > 0 {
                let w = pack_pinned_lane_pair(w0_a, w0_b, w1_a, w1_b);
                for (dp, acc_slot) in acc_pairs.iter_mut().enumerate().take(PAIR_COUNT) {
                    let p = PAIR_START + dp;
                    if USE_PANELS {
                        if block_idx + 1 < block_count {
                            prefetch_l1(panels[p][act_idx + 4].planes.as_ptr().cast::<u8>());
                        }
                        ptq1_pinned_smmla_step(w, &panels[p][act_idx], rs, zero_s32, acc_slot);
                    } else {
                        let a0 = &tokens[2 * p][act_idx];
                        let a1 = &tokens[2 * p + 1][act_idx];
                        let a0_h = a0.values().as_chunks::<16>().0;
                        let a1_h = a1.values().as_chunks::<16>().0;
                        let packed_act = pack_pinned_lane_pair(
                            load_s8x16(&a0_h[0]),
                            load_s8x16(&a0_h[1]),
                            load_s8x16(&a1_h[0]),
                            load_s8x16(&a1_h[1]),
                        );
                        ptq1_pinned_smmla_planes(
                            w,
                            packed_act,
                            load_f32x2_dup_neon(&[a0.scale(), a1.scale()]),
                            rs,
                            zero_s32,
                            acc_slot,
                        );
                    }
                }
            }
            if HAS_ODD {
                let odd_block = &tokens[odd_token_idx][act_idx];
                if block_idx + 1 < block_count {
                    prefetch_l1(
                        tokens[odd_token_idx][act_idx + 4]
                            .values()
                            .as_ptr()
                            .cast::<u8>(),
                    );
                }
                let ao_h = odd_block.values().as_chunks::<16>().0;
                let ao0 = load_s8x16(&ao_h[0]);
                let ao1 = load_s8x16(&ao_h[1]);
                let d_odd0 = sdot32_vec(w0_a, w0_b, ao0, ao1);
                let d_odd1 = sdot32_vec(w1_a, w1_b, ao0, ao1);
                let as_odd = vdupq_n_f32(odd_block.scale());
                let rs0 = vdupq_laneq_f32::<0>(rs);
                let rs1 = vdupq_laneq_f32::<2>(rs);
                acc_odd[0] = vfmaq_f32(acc_odd[0], vcvtq_f32_s32(d_odd0), vmulq_f32(rs0, as_odd));
                acc_odd[1] = vfmaq_f32(acc_odd[1], vcvtq_f32_s32(d_odd1), vmulq_f32(rs1, as_odd));
            }
        }
    }

    for (dp, pair_acc) in acc_pairs.iter().enumerate() {
        ptq1_pinned_reduce_pair_acc(pair_acc, r0, PAIR_START + dp, out_buf)?;
    }
    if HAS_ODD {
        ptq1_pinned_reduce_odd_acc(acc_odd, r0, odd_token_idx, out_buf)?;
    }
    Some(())
}

#[inline]
#[target_feature(enable = "neon,i8mm,dotprod")]
fn ptq1_pinned_dispatch_row_pair_i8mm<const USE_PANELS: bool, A: super::Q8ActivationView>(
    tokens_len: usize,
    row_pair: &[&[[u8; 28]]; 2],
    tokens: &[&[A]],
    panels: &[&[super::Ptq1PinnedI8mmPairBlock]],
    r0: usize,
    out_buf: &mut [[f32; 8]; 8],
    umax_scales: &mut core::arch::aarch64::uint16x4_t,
) -> Option<()> {
    let odd_tok = tokens_len - 1;
    match tokens_len {
        2 => ptq1_pinned_pair_half_row_pair_i8mm::<0, 1, false, USE_PANELS, true, A>(
            row_pair,
            tokens,
            panels,
            r0,
            odd_tok,
            out_buf,
            umax_scales,
        ),
        3 => ptq1_pinned_pair_half_row_pair_i8mm::<0, 1, true, USE_PANELS, true, A>(
            row_pair,
            tokens,
            panels,
            r0,
            odd_tok,
            out_buf,
            umax_scales,
        ),
        4 => ptq1_pinned_pair_half_row_pair_i8mm::<0, 2, false, USE_PANELS, true, A>(
            row_pair,
            tokens,
            panels,
            r0,
            odd_tok,
            out_buf,
            umax_scales,
        ),
        5 => ptq1_pinned_pair_half_row_pair_i8mm::<2, 0, true, USE_PANELS, false, A>(
            row_pair,
            tokens,
            panels,
            r0,
            odd_tok,
            out_buf,
            umax_scales,
        ),
        6 => ptq1_pinned_pair_half_row_pair_i8mm::<2, 1, false, USE_PANELS, false, A>(
            row_pair,
            tokens,
            panels,
            r0,
            odd_tok,
            out_buf,
            umax_scales,
        ),
        7 => ptq1_pinned_pair_half_row_pair_i8mm::<2, 1, true, USE_PANELS, false, A>(
            row_pair,
            tokens,
            panels,
            r0,
            odd_tok,
            out_buf,
            umax_scales,
        ),
        _ => ptq1_pinned_pair_half_row_pair_i8mm::<2, 2, false, USE_PANELS, false, A>(
            row_pair,
            tokens,
            panels,
            r0,
            odd_tok,
            out_buf,
            umax_scales,
        ),
    }
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn ptq1_scaled_8x_pairs_pinned_i8mm<
    const TOKENS: usize,
    const USE_PANELS: bool,
    A: super::Q8ActivationView,
>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: &[&[super::Ptq1PinnedI8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vdup_n_u16, vmaxv_u16};

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let mut out_buf = [[0.0_f32; 8]; 8];
    let mut umax_scales = vdup_n_u16(0);

    if TOKENS <= 4 {
        for (rp, row_pair) in row_chunks.as_chunks::<2>().0.iter().enumerate() {
            ptq1_pinned_dispatch_row_pair_i8mm::<USE_PANELS, A>(
                TOKENS,
                row_pair,
                tokens,
                panels,
                rp * 2,
                &mut out_buf,
                &mut umax_scales,
            )?;
        }
        if vmaxv_u16(umax_scales) >= 0x7c00 {
            return None;
        }
    } else {
        let odd_tok = TOKENS - 1;
        for (rp, row_pair) in row_chunks.as_chunks::<2>().0.iter().enumerate() {
            ptq1_pinned_pair_half_row_pair_i8mm::<0, 2, false, USE_PANELS, true, A>(
                row_pair,
                tokens,
                panels,
                rp * 2,
                odd_tok,
                &mut out_buf,
                &mut umax_scales,
            )?;
        }
        if vmaxv_u16(umax_scales) >= 0x7c00 {
            return None;
        }
        for (rp, row_pair) in row_chunks.as_chunks::<2>().0.iter().enumerate() {
            ptq1_pinned_dispatch_row_pair_i8mm::<USE_PANELS, A>(
                TOKENS,
                row_pair,
                tokens,
                panels,
                rp * 2,
                &mut out_buf,
                &mut umax_scales,
            )?;
        }
    }

    *out = out_buf;
    Some(())
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn ptq1_scaled_8x_tokens_pinned_panels_i8mm<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: &[&[super::Ptq1PinnedI8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        2 => ptq1_scaled_8x_pairs_pinned_i8mm::<2, true, A>(rows, tokens, panels, out),
        3 => ptq1_scaled_8x_pairs_pinned_i8mm::<3, true, A>(rows, tokens, panels, out),
        4 => ptq1_scaled_8x_pairs_pinned_i8mm::<4, true, A>(rows, tokens, panels, out),
        5 => ptq1_scaled_8x_pairs_pinned_i8mm::<5, true, A>(rows, tokens, panels, out),
        6 => ptq1_scaled_8x_pairs_pinned_i8mm::<6, true, A>(rows, tokens, panels, out),
        7 => ptq1_scaled_8x_pairs_pinned_i8mm::<7, true, A>(rows, tokens, panels, out),
        8 => ptq1_scaled_8x_pairs_pinned_i8mm::<8, true, A>(rows, tokens, panels, out),
        _ => None,
    }
}

#[target_feature(enable = "neon,i8mm,dotprod")]
fn ptq1_scaled_8x_tokens_i8mm<const PINNED: bool, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if tokens.len() == 1 {
        *out = singleton_columns(ptq1_scaled_rows_dotprod::<8, PINNED, A>(rows, tokens[0])?);
        return Some(());
    }
    if PINNED {
        return match tokens.len() {
            2 => ptq1_scaled_8x_pairs_pinned_i8mm::<2, false, A>(rows, tokens, &[], out),
            3 => ptq1_scaled_8x_pairs_pinned_i8mm::<3, false, A>(rows, tokens, &[], out),
            4 => ptq1_scaled_8x_pairs_pinned_i8mm::<4, false, A>(rows, tokens, &[], out),
            5 => ptq1_scaled_8x_pairs_pinned_i8mm::<5, false, A>(rows, tokens, &[], out),
            6 => ptq1_scaled_8x_pairs_pinned_i8mm::<6, false, A>(rows, tokens, &[], out),
            7 => ptq1_scaled_8x_pairs_pinned_i8mm::<7, false, A>(rows, tokens, &[], out),
            8 => ptq1_scaled_8x_pairs_pinned_i8mm::<8, false, A>(rows, tokens, &[], out),
            _ => None,
        };
    }
    match tokens.len() {
        2 => ptq1_scaled_8x_pairs_source_i8mm::<1, false, A>(rows, tokens, out),
        3 => ptq1_scaled_8x_pairs_source_i8mm::<1, true, A>(rows, tokens, out),
        4 => ptq1_scaled_8x_pairs_source_i8mm::<2, false, A>(rows, tokens, out),
        5 => ptq1_scaled_8x_pairs_source_i8mm::<2, true, A>(rows, tokens, out),
        6 => ptq1_scaled_8x_pairs_source_i8mm::<3, false, A>(rows, tokens, out),
        7 => ptq1_scaled_8x_pairs_source_i8mm::<3, true, A>(rows, tokens, out),
        8 => ptq1_scaled_8x_pairs_source_i8mm::<4, false, A>(rows, tokens, out),
        _ => None,
    }
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_8x_tokens_dotprod<const PINNED: bool, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if tokens.len() == 1 {
        *out = singleton_columns(ptq1_scaled_rows_dotprod::<8, PINNED, A>(rows, tokens[0])?);
        return Some(());
    }
    if PINNED {
        match tokens.len() {
            2 => ptq1_scaled_8x_2_pinned_dotprod(rows, tokens, out),
            3 => ptq1_scaled_8x_n_pinned_dotprod::<3, A>(rows, tokens, out),
            4 => ptq1_scaled_8x_n_pinned_dotprod::<4, A>(rows, tokens, out),
            5 => ptq1_scaled_8x_n_pinned_dotprod::<5, A>(rows, tokens, out),
            6 => ptq1_scaled_8x_n_pinned_dotprod::<6, A>(rows, tokens, out),
            7 => ptq1_scaled_8x_n_pinned_dotprod::<7, A>(rows, tokens, out),
            8 => ptq1_scaled_8x_n_pinned_dotprod::<8, A>(rows, tokens, out),
            _ => None,
        }
    } else {
        match tokens.len() {
            2 => ptq1_scaled_8x_n_source_dotprod::<2, A>(rows, tokens, out),
            3 => ptq1_scaled_8x_n_source_dotprod::<3, A>(rows, tokens, out),
            4 => ptq1_scaled_8x_n_source_dotprod::<4, A>(rows, tokens, out),
            5 => ptq1_scaled_8x_n_source_dotprod::<5, A>(rows, tokens, out),
            6 => ptq1_scaled_8x_n_source_dotprod::<6, A>(rows, tokens, out),
            7 => ptq1_scaled_8x_n_source_dotprod::<7, A>(rows, tokens, out),
            8 => ptq1_scaled_8x_n_source_dotprod::<8, A>(rows, tokens, out),
            _ => None,
        }
    }
}

#[inline]
pub(super) fn ptq1_detected_dot_scaled_rows<
    const ROWS: usize,
    const PINNED: bool,
    A: super::Q8ActivationView,
>(
    _detected: super::Ptq1Dotprod,
    rows: [&[u8]; ROWS],
    activation: &[A],
) -> Option<[f32; ROWS]> {
    // SAFETY: constructing `Ptq1Dotprod` verified CPU/OS `dotprod` and baseline `neon`;
    // the safe parent checked row extents, group count, and finite activation scales.
    unsafe { ptq1_scaled_rows_dotprod::<ROWS, PINNED, A>(rows, activation) }
}

#[inline]
pub(super) fn ptq1_detected_dot_packed_rows<const ROWS: usize, const PINNED: bool>(
    detected: super::Ptq1Dotprod,
    rows: [&[u8]; ROWS],
    activation: &[super::Ptq1Activation],
) -> Option<[f32; ROWS]> {
    // SAFETY: constructing `Ptq1Dotprod` verified CPU/OS `dotprod` and baseline `neon`;
    // the safe parent checked row extents, block count, and finite activation scales.
    unsafe { ptq1_packed_rows_dotprod::<ROWS, PINNED>(rows, activation, detected.sve) }
}

#[inline]
pub(super) fn ptq1_detected_dot_compact_rows<const ROWS: usize, const PINNED: bool>(
    rows: [&[u8]; ROWS],
    activation: &[super::Ptq1CompactActivation],
) -> Option<[f32; ROWS]> {
    // SAFETY: constructing `Ptq1Dotprod` verified CPU/OS `dotprod` and baseline `neon`;
    // the safe parent checked row extents, block count, and finite activation scales.
    unsafe { ptq1_compact_rows_dotprod::<ROWS, PINNED>(rows, activation) }
}

#[inline]
pub(super) fn ptq1_detected_dot_scaled_8x_tokens<const PINNED: bool, A: super::Q8ActivationView>(
    detected: super::Ptq1Dotprod,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm {
        // SAFETY: `detected.i8mm` was established by `has_dotprod() && has_i8mm()`,
        // and the safe parent checked token/row extents and finite activation scales.
        unsafe { ptq1_scaled_8x_tokens_i8mm::<PINNED, A>(rows, tokens, out) }
    } else {
        // SAFETY: constructing `Ptq1Dotprod` verified CPU/OS `dotprod` and baseline `neon`,
        // and the safe parent checked all slice invariants.
        unsafe { ptq1_scaled_8x_tokens_dotprod::<PINNED, A>(rows, tokens, out) }
    }
}

#[inline]
pub(super) fn ptq1_detected_dot_scaled_8x_tokens_with_pinned_panels<A: super::Q8ActivationView>(
    detected: super::Ptq1Dotprod,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: &[&[super::Ptq1PinnedI8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm && tokens.len() >= 2 {
        // SAFETY: `detected.i8mm` was established by `has_dotprod() && has_i8mm()`,
        // and the safe parent checked token/panel/row extents and finite activation scales.
        unsafe { ptq1_scaled_8x_tokens_pinned_panels_i8mm(rows, tokens, panels, out) }
    } else {
        ptq1_detected_dot_scaled_8x_tokens::<true, A>(detected, rows, tokens, out)
    }
}

#[inline]
fn prefetch_q8_quad_window<A: super::Q8ActivationView>(tok_quad: [&[A]; 4], act_idx: usize) {
    if act_idx < tok_quad[0].len() {
        for tok in tok_quad {
            prefetch_l1(tok[act_idx].values().as_ptr().cast::<u8>());
        }
    }
    if act_idx + 2 < tok_quad[0].len() {
        for tok in tok_quad {
            prefetch_l1(tok[act_idx + 2].values().as_ptr().cast::<u8>());
        }
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn ptq1_pinned_quad_block<A: super::Q8ActivationView>(
    block_trits: &[[int8x16_t; 8]; 4],
    rs: &[f32; 4],
    tok_quad: [&[A]; 4],
    act_base: usize,
    acc: &mut [[core::arch::aarch64::float32x4_t; 4]; 4],
) {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vfmaq_laneq_f32, vmulq_f32};

    for group in 0..4 {
        let act_idx = act_base + group;
        let a_scales = load_f32x4_neon(&[
            tok_quad[0][act_idx].scale(),
            tok_quad[1][act_idx].scale(),
            tok_quad[2][act_idx].scale(),
            tok_quad[3][act_idx].scale(),
        ]);
        let a_pairs: [(int8x16_t, int8x16_t); 4] = std::array::from_fn(|t| {
            let ah = tok_quad[t][act_idx].values().as_chunks::<16>().0;
            (load_s8x16(&ah[0]), load_s8x16(&ah[1]))
        });
        for (acc_row, (&row_rs, row_trits)) in acc.iter_mut().zip(rs.iter().zip(block_trits.iter()))
        {
            let rs_a = vmulq_f32(a_scales, vdupq_n_f32(row_rs));
            let w0 = row_trits[group * 2];
            let w1 = row_trits[group * 2 + 1];
            let s0 = sdot32_vec(w0, w1, a_pairs[0].0, a_pairs[0].1);
            let s1 = sdot32_vec(w0, w1, a_pairs[1].0, a_pairs[1].1);
            let s2 = sdot32_vec(w0, w1, a_pairs[2].0, a_pairs[2].1);
            let s3 = sdot32_vec(w0, w1, a_pairs[3].0, a_pairs[3].1);
            acc_row[0] = vfmaq_laneq_f32::<0>(acc_row[0], vcvtq_f32_s32(s0), rs_a);
            acc_row[1] = vfmaq_laneq_f32::<1>(acc_row[1], vcvtq_f32_s32(s1), rs_a);
            acc_row[2] = vfmaq_laneq_f32::<2>(acc_row[2], vcvtq_f32_s32(s2), rs_a);
            acc_row[3] = vfmaq_laneq_f32::<3>(acc_row[3], vcvtq_f32_s32(s3), rs_a);
        }
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn ptq1_pinned_quad_k_tile<A: super::Q8ActivationView>(
    half_trits: &[[[int8x16_t; 8]; 4]],
    half_scales: &[[f32; 4]],
    tok_quad: [&[A]; 4],
    k_base: usize,
    mut acc: [[core::arch::aarch64::float32x4_t; 4]; 4],
) -> [[core::arch::aarch64::float32x4_t; 4]; 4] {
    prefetch_q8_quad_window(tok_quad, k_base * 4);
    let (trit_pairs, trit_rem) = half_trits.as_chunks::<2>();
    let (scale_pairs, scale_rem) = half_scales.as_chunks::<2>();

    for (pair_idx, (trit_pair, scale_pair)) in trit_pairs.iter().zip(scale_pairs).enumerate() {
        let act_base = (k_base + pair_idx * 2) * 4;
        prefetch_q8_quad_window(tok_quad, act_base + 4);
        prefetch_q8_quad_window(tok_quad, act_base + 8);
        ptq1_pinned_quad_block(&trit_pair[0], &scale_pair[0], tok_quad, act_base, &mut acc);
        ptq1_pinned_quad_block(
            &trit_pair[1],
            &scale_pair[1],
            tok_quad,
            act_base + 4,
            &mut acc,
        );
    }

    let rem_base = (k_base + trit_pairs.len() * 2) * 4;
    for (rem_off, (block_trits, rs)) in trit_rem.iter().zip(scale_rem).enumerate() {
        let act_base = rem_base + rem_off * 4;
        prefetch_q8_quad_window(tok_quad, act_base + 4);
        ptq1_pinned_quad_block(block_trits, rs, tok_quad, act_base, &mut acc);
    }
    acc
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_8x8_chunks_pinned_dotprod<const CHUNKS: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vdupq_n_f32, vdupq_n_s8};

    const K_TILE: usize = 8;
    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut lanes = [[[[0.0_f32; 4]; 8]; 8]; CHUNKS];
    let mut out_buf = [[[0.0_f32; 8]; 8]; CHUNKS];

    for k_base in (0..block_count).step_by(K_TILE) {
        let tile_len = (block_count - k_base).min(K_TILE);
        let is_first = k_base == 0;
        let is_last = k_base + tile_len == block_count;

        let mut scales_lo = [[0.0_f32; 4]; K_TILE];
        let mut scales_hi = [[0.0_f32; 4]; K_TILE];
        for k_off in 0..tile_len {
            let block_idx = k_base + k_off;
            prefetch_row_blocks(&row_chunks, block_idx, block_count);
            let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
            let row_scales = ptq1_validate_row_scales(&blocks)?;
            scales_lo[k_off] = [row_scales[0], row_scales[1], row_scales[2], row_scales[3]];
            scales_hi[k_off] = [row_scales[4], row_scales[5], row_scales[6], row_scales[7]];
        }

        for row_half in 0..2 {
            let rbase = row_half * 4;
            let half_scales = if row_half == 0 {
                &scales_lo[..tile_len]
            } else {
                &scales_hi[..tile_len]
            };
            let mut half_trits = [[[vdupq_n_s8(0); 8]; 4]; K_TILE];
            for (k_off, dst_block) in half_trits.iter_mut().take(tile_len).enumerate() {
                let block_idx = k_base + k_off;
                for (r, dst_row) in dst_block.iter_mut().enumerate() {
                    *dst_row = unpack_ptq1_vectors(&row_chunks[rbase + r][block_idx]);
                }
            }

            for (chunk_idx, chunk) in chunks.iter().take(CHUNKS).enumerate() {
                for tok_half in 0..2 {
                    let tbase = tok_half * 4;
                    let tok_quad = [
                        chunk[tbase],
                        chunk[tbase + 1],
                        chunk[tbase + 2],
                        chunk[tbase + 3],
                    ];
                    let acc_init = if is_first {
                        [[vdupq_n_f32(0.0); 4]; 4]
                    } else {
                        std::array::from_fn(|r| {
                            std::array::from_fn(|t| {
                                load_f32x4_neon(&lanes[chunk_idx][rbase + r][tbase + t])
                            })
                        })
                    };
                    let acc = ptq1_pinned_quad_k_tile(
                        &half_trits[..tile_len],
                        half_scales,
                        tok_quad,
                        k_base,
                        acc_init,
                    );
                    if is_last {
                        for r in 0..4 {
                            for t in 0..4 {
                                let mut l = [0.0_f32; 4];
                                store_f32x4_neon(acc[r][t], &mut l);
                                let val = (l[0] + l[1]) + (l[2] + l[3]);
                                if !val.is_finite() {
                                    return None;
                                }
                                out_buf[chunk_idx][rbase + r][tbase + t] = val;
                            }
                        }
                    } else {
                        for r in 0..4 {
                            for t in 0..4 {
                                store_f32x4_neon(
                                    acc[r][t],
                                    &mut lanes[chunk_idx][rbase + r][tbase + t],
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    for (dst, src) in outputs.iter_mut().zip(out_buf.iter()) {
        *dst = *src;
    }
    Some(())
}

#[target_feature(enable = "neon,i8mm")]
fn ptq1_scaled_8x8_chunks_source_i8mm<const CHUNKS: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vaddq_f32, vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut sums_pair = [[[[0.0_f32; 4]; 4]; CHUNKS]; 4];
    let zero_s32 = vdupq_n_s32(0);

    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        let act_base = block_idx * 4;
        for ((&[block0, block1], &[rs0, rs1]), chunk_sums) in blocks
            .as_chunks::<2>()
            .0
            .iter()
            .zip(row_scales.as_chunks::<2>().0)
            .zip(sums_pair.iter_mut())
        {
            let t_r0 = unpack_ptq1_vectors(block0);
            let t_r1 = unpack_ptq1_vectors(block1);
            let w_groups: [(int8x16_t, int8x16_t, int8x16_t, int8x16_t); 4] =
                std::array::from_fn(|group| {
                    let (w_h0_lo, w_h0_hi) = pair_s8_lo_hi(t_r0[group * 2], t_r1[group * 2]);
                    let (w_h1_lo, w_h1_hi) =
                        pair_s8_lo_hi(t_r0[group * 2 + 1], t_r1[group * 2 + 1]);
                    (w_h0_lo, w_h0_hi, w_h1_lo, w_h1_hi)
                });
            let rs_01 = load_f32x4_neon(&[rs0, rs0, rs1, rs1]);
            for (chunk, pair_sums) in chunks.iter().take(CHUNKS).zip(chunk_sums.iter_mut()) {
                let mut dot_sum_pairs = [vdupq_n_f32(0.0); 4];
                for (group, &(w_h0_lo, w_h0_hi, w_h1_lo, w_h1_hi)) in w_groups.iter().enumerate() {
                    let act_idx = act_base + group;
                    for (p, dot_sum) in dot_sum_pairs.iter_mut().enumerate() {
                        let act0 = &chunk[2 * p][act_idx];
                        let act1 = &chunk[2 * p + 1][act_idx];
                        let a0_h = act0.values().as_chunks::<16>().0;
                        let a1_h = act1.values().as_chunks::<16>().0;
                        let (a_h0_lo, a_h0_hi) =
                            pair_s8_lo_hi(load_s8x16(&a0_h[0]), load_s8x16(&a1_h[0]));
                        let (a_h1_lo, a_h1_hi) =
                            pair_s8_lo_hi(load_s8x16(&a0_h[1]), load_s8x16(&a1_h[1]));
                        let mut acc = smmla_s32(zero_s32, w_h0_lo, a_h0_lo);
                        acc = smmla_s32(acc, w_h0_hi, a_h0_hi);
                        acc = smmla_s32(acc, w_h1_lo, a_h1_lo);
                        acc = smmla_s32(acc, w_h1_hi, a_h1_hi);
                        let as_vec = load_f32x4_neon(&[
                            act0.scale(),
                            act1.scale(),
                            act0.scale(),
                            act1.scale(),
                        ]);
                        *dot_sum = vaddq_f32(*dot_sum, vmulq_f32(vcvtq_f32_s32(acc), as_vec));
                    }
                }
                for (&dot_sum, slot) in dot_sum_pairs.iter().zip(pair_sums.iter_mut()) {
                    let cur = load_f32x4_neon(slot);
                    let next = vaddq_f32(cur, vmulq_f32(rs_01, dot_sum));
                    store_f32x4_neon(next, slot);
                }
            }
        }
    }

    let mut out_buf = [[[0.0_f32; 8]; 8]; CHUNKS];
    for (row_pair, pair_chunks) in sums_pair.iter().enumerate() {
        let r0 = row_pair * 2;
        let r1 = r0 + 1;
        for (chunk_arr, chunk_out) in pair_chunks.iter().zip(out_buf.iter_mut()) {
            for (p, vals) in chunk_arr.iter().enumerate() {
                chunk_out[r0][2 * p] = vals[0];
                chunk_out[r0][2 * p + 1] = vals[1];
                chunk_out[r1][2 * p] = vals[2];
                chunk_out[r1][2 * p + 1] = vals[3];
            }
        }
    }
    if !out_buf.iter().flatten().flatten().all(|v| v.is_finite()) {
        return None;
    }
    for (dst, src) in outputs.iter_mut().zip(out_buf.iter()) {
        *dst = *src;
    }
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
fn ptq1_scaled_8x8_chunks_source_dotprod<const CHUNKS: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vaddq_f32, vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut sums = [[[0.0_f32; 8]; 8]; CHUNKS];

    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        let act_base = block_idx * 4;
        for (r, (&block, &rs)) in blocks.iter().zip(row_scales.iter()).enumerate() {
            let [t0, t1, t2, t3, t4, t5, t6, t7] = unpack_ptq1_vectors(block);
            let pairs = [(t0, t1), (t2, t3), (t4, t5), (t6, t7)];
            let rs_vec = vdupq_n_f32(rs);
            for (c, chunk) in chunks.iter().take(CHUNKS).enumerate() {
                let mut dot_sum_lo = vdupq_n_f32(0.0);
                let mut dot_sum_hi = vdupq_n_f32(0.0);
                for (group, &(w0, w1)) in pairs.iter().enumerate() {
                    let act_idx = act_base + group;
                    let acts: [&A; 8] = std::array::from_fn(|t| &chunk[t][act_idx]);
                    let as_lo = load_f32x4_neon(&[
                        acts[0].scale(),
                        acts[1].scale(),
                        acts[2].scale(),
                        acts[3].scale(),
                    ]);
                    let as_hi = load_f32x4_neon(&[
                        acts[4].scale(),
                        acts[5].scale(),
                        acts[6].scale(),
                        acts[7].scale(),
                    ]);
                    let a_pairs: [(int8x16_t, int8x16_t); 8] = std::array::from_fn(|t| {
                        let ah = acts[t].values().as_chunks::<16>().0;
                        (load_s8x16(&ah[0]), load_s8x16(&ah[1]))
                    });
                    let l0 = sdot32_vec(w0, w1, a_pairs[0].0, a_pairs[0].1);
                    let l1 = sdot32_vec(w0, w1, a_pairs[1].0, a_pairs[1].1);
                    let l2 = sdot32_vec(w0, w1, a_pairs[2].0, a_pairs[2].1);
                    let l3 = sdot32_vec(w0, w1, a_pairs[3].0, a_pairs[3].1);
                    let d_lo = vcvtq_f32_s32(reduce4_s32x4_addp(l0, l1, l2, l3));
                    dot_sum_lo = vaddq_f32(dot_sum_lo, vmulq_f32(d_lo, as_lo));

                    let l4 = sdot32_vec(w0, w1, a_pairs[4].0, a_pairs[4].1);
                    let l5 = sdot32_vec(w0, w1, a_pairs[5].0, a_pairs[5].1);
                    let l6 = sdot32_vec(w0, w1, a_pairs[6].0, a_pairs[6].1);
                    let l7 = sdot32_vec(w0, w1, a_pairs[7].0, a_pairs[7].1);
                    let d_hi = vcvtq_f32_s32(reduce4_s32x4_addp(l4, l5, l6, l7));
                    dot_sum_hi = vaddq_f32(dot_sum_hi, vmulq_f32(d_hi, as_hi));
                }
                let quads = sums[c][r].as_chunks_mut::<4>().0;
                let cur_lo = load_f32x4_neon(&quads[0]);
                let next_lo = vaddq_f32(cur_lo, vmulq_f32(rs_vec, dot_sum_lo));
                store_f32x4_neon(next_lo, &mut quads[0]);
                let cur_hi = load_f32x4_neon(&quads[1]);
                let next_hi = vaddq_f32(cur_hi, vmulq_f32(rs_vec, dot_sum_hi));
                store_f32x4_neon(next_hi, &mut quads[1]);
            }
        }
    }

    if !sums.iter().flatten().flatten().all(|v| v.is_finite()) {
        return None;
    }
    for (dst, src) in outputs.iter_mut().zip(sums.iter()) {
        *dst = *src;
    }
    Some(())
}

#[inline]
#[target_feature(enable = "neon")]
fn pack_pinned_lane_pair(
    lo0: int8x16_t,
    hi0: int8x16_t,
    lo1: int8x16_t,
    hi1: int8x16_t,
) -> [int8x16_t; 4] {
    use core::arch::aarch64::{
        vreinterpretq_s8_s64, vreinterpretq_s32_s8, vreinterpretq_s64_s32, vzip1q_s32, vzip1q_s64,
        vzip2q_s32, vzip2q_s64,
    };
    let l0 = vreinterpretq_s32_s8(lo0);
    let h0 = vreinterpretq_s32_s8(hi0);
    let l1 = vreinterpretq_s32_s8(lo1);
    let h1 = vreinterpretq_s32_s8(hi1);
    let p0_01 = vreinterpretq_s64_s32(vzip1q_s32(l0, h0));
    let p0_23 = vreinterpretq_s64_s32(vzip2q_s32(l0, h0));
    let p1_01 = vreinterpretq_s64_s32(vzip1q_s32(l1, h1));
    let p1_23 = vreinterpretq_s64_s32(vzip2q_s32(l1, h1));
    [
        vreinterpretq_s8_s64(vzip1q_s64(p0_01, p1_01)),
        vreinterpretq_s8_s64(vzip2q_s64(p0_01, p1_01)),
        vreinterpretq_s8_s64(vzip1q_s64(p0_23, p1_23)),
        vreinterpretq_s8_s64(vzip2q_s64(p0_23, p1_23)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn transpose_4x4_s32(d0: int32x4_t, d1: int32x4_t, d2: int32x4_t, d3: int32x4_t) -> [int32x4_t; 4] {
    use core::arch::aarch64::{
        vreinterpretq_s32_s64, vreinterpretq_s64_s32, vtrn1q_s32, vtrn1q_s64, vtrn2q_s32,
        vtrn2q_s64,
    };
    let t01_lo = vreinterpretq_s64_s32(vtrn1q_s32(d0, d1));
    let t01_hi = vreinterpretq_s64_s32(vtrn2q_s32(d0, d1));
    let t23_lo = vreinterpretq_s64_s32(vtrn1q_s32(d2, d3));
    let t23_hi = vreinterpretq_s64_s32(vtrn2q_s32(d2, d3));
    [
        vreinterpretq_s32_s64(vtrn1q_s64(t01_lo, t23_lo)),
        vreinterpretq_s32_s64(vtrn1q_s64(t01_hi, t23_hi)),
        vreinterpretq_s32_s64(vtrn2q_s64(t01_lo, t23_lo)),
        vreinterpretq_s32_s64(vtrn2q_s64(t01_hi, t23_hi)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn pack_ptq1_pinned_i8mm_pair_block<A: super::Q8ActivationView>(
    b0: &A,
    b1: &A,
) -> super::Ptq1PinnedI8mmPairBlock {
    let h0 = b0.values().as_chunks::<16>().0;
    let h1 = b1.values().as_chunks::<16>().0;
    let packed = pack_pinned_lane_pair(
        load_s8x16(&h0[0]),
        load_s8x16(&h0[1]),
        load_s8x16(&h1[0]),
        load_s8x16(&h1[1]),
    );
    let mut planes = [[0_i8; 16]; 4];
    for (vec, dst) in packed.into_iter().zip(&mut planes) {
        store_s8x16(vec, dst);
    }
    super::Ptq1PinnedI8mmPairBlock {
        planes,
        scales: [b0.scale(), b1.scale()],
    }
}

#[inline]
pub(super) fn ptq1_append_pinned_i8mm_pair_blocks<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut Vec<super::Ptq1PinnedI8mmPairBlock>,
) {
    // SAFETY: Baseline NEON is mandatory on `aarch64` targets and caller verified matching extents.
    unsafe { append_ptq1_pinned_i8mm_pair_blocks(t0, t1, out) };
}

#[inline]
pub(super) fn ptq1_pack_pinned_i8mm_pair_blocks_into<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut [super::Ptq1PinnedI8mmPairBlock],
) {
    // SAFETY: Baseline NEON is mandatory on `aarch64` targets and caller verified matching extents.
    unsafe { pack_ptq1_pinned_i8mm_pair_blocks_into_neon(t0, t1, out) };
}

#[target_feature(enable = "neon")]
fn append_ptq1_pinned_i8mm_pair_blocks<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut Vec<super::Ptq1PinnedI8mmPairBlock>,
) {
    out.reserve(t0.len());
    for (b0, b1) in t0.iter().zip(t1.iter()) {
        out.push(pack_ptq1_pinned_i8mm_pair_block(b0, b1));
    }
}

#[target_feature(enable = "neon")]
fn pack_ptq1_pinned_i8mm_pair_blocks_into_neon<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut [super::Ptq1PinnedI8mmPairBlock],
) {
    for (dst, (b0, b1)) in out.iter_mut().zip(t0.iter().zip(t1.iter())) {
        *dst = pack_ptq1_pinned_i8mm_pair_block(b0, b1);
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn ptq1_pinned_smmla_planes(
    w: [int8x16_t; 4],
    planes: [int8x16_t; 4],
    as_vec: core::arch::aarch64::float32x4_t,
    rs: core::arch::aarch64::float32x4_t,
    zero_s32: int32x4_t,
    acc: &mut [core::arch::aarch64::float32x4_t; 4],
) {
    use core::arch::aarch64::{vcvtq_f32_s32, vfmaq_laneq_f32, vmulq_f32};
    let d0 = smmla_s32(zero_s32, w[0], planes[0]);
    let d1 = smmla_s32(zero_s32, w[1], planes[1]);
    let d2 = smmla_s32(zero_s32, w[2], planes[2]);
    let d3 = smmla_s32(zero_s32, w[3], planes[3]);
    let [r0t0, r0t1, r1t0, r1t1] = transpose_4x4_s32(d0, d1, d2, d3);
    let d = vmulq_f32(rs, as_vec);
    acc[0] = vfmaq_laneq_f32::<0>(acc[0], vcvtq_f32_s32(r0t0), d);
    acc[1] = vfmaq_laneq_f32::<1>(acc[1], vcvtq_f32_s32(r0t1), d);
    acc[2] = vfmaq_laneq_f32::<2>(acc[2], vcvtq_f32_s32(r1t0), d);
    acc[3] = vfmaq_laneq_f32::<3>(acc[3], vcvtq_f32_s32(r1t1), d);
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn ptq1_pinned_smmla_step(
    w: [int8x16_t; 4],
    panel: &super::Ptq1PinnedI8mmPairBlock,
    rs: core::arch::aarch64::float32x4_t,
    zero_s32: int32x4_t,
    acc: &mut [core::arch::aarch64::float32x4_t; 4],
) {
    let planes = [
        load_s8x16(&panel.planes[0]),
        load_s8x16(&panel.planes[1]),
        load_s8x16(&panel.planes[2]),
        load_s8x16(&panel.planes[3]),
    ];
    ptq1_pinned_smmla_planes(
        w,
        planes,
        load_f32x2_dup_neon(&panel.scales),
        rs,
        zero_s32,
        acc,
    );
}

#[inline]
#[target_feature(enable = "neon")]
fn ptq1_pinned_reduce_pair_acc(
    pair_acc: &[core::arch::aarch64::float32x4_t; 4],
    r0: usize,
    pair_idx: usize,
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    for (cell, &lane_vec) in pair_acc.iter().enumerate() {
        let r = r0 + cell / 2;
        let t = 2 * pair_idx + (cell % 2);
        let mut l = [0.0_f32; 4];
        store_f32x4_neon(lane_vec, &mut l);
        let val = (l[0] + l[1]) + (l[2] + l[3]);
        if !val.is_finite() {
            return None;
        }
        out[r][t] = val;
    }
    Some(())
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn ptq1_pinned_smmla_planes_dual(
    w_pair: &[[int8x16_t; 4]; 2],
    panel: &super::Ptq1PinnedI8mmPairBlock,
    rs_pair: [core::arch::aarch64::float32x4_t; 2],
    zero_s32: int32x4_t,
    acc0: &mut [core::arch::aarch64::float32x4_t; 4],
    acc1: &mut [core::arch::aarch64::float32x4_t; 4],
) {
    let planes = [
        load_s8x16(&panel.planes[0]),
        load_s8x16(&panel.planes[1]),
        load_s8x16(&panel.planes[2]),
        load_s8x16(&panel.planes[3]),
    ];
    let as_vec = load_f32x2_dup_neon(&panel.scales);
    ptq1_pinned_smmla_planes(w_pair[0], planes, as_vec, rs_pair[0], zero_s32, acc0);
    ptq1_pinned_smmla_planes(w_pair[1], planes, as_vec, rs_pair[1], zero_s32, acc1);
}

#[inline]
#[target_feature(enable = "neon")]
fn load_ptq1_lanes_half_pair(
    chunk_lanes: &[[[f32; 4]; 8]; 8],
    r0: usize,
    p_base: usize,
) -> [[core::arch::aarch64::float32x4_t; 4]; 2] {
    std::array::from_fn(|dp| {
        let p = p_base + dp;
        [
            load_f32x4_neon(&chunk_lanes[r0][2 * p]),
            load_f32x4_neon(&chunk_lanes[r0][2 * p + 1]),
            load_f32x4_neon(&chunk_lanes[r0 + 1][2 * p]),
            load_f32x4_neon(&chunk_lanes[r0 + 1][2 * p + 1]),
        ]
    })
}

#[inline]
#[target_feature(enable = "neon")]
fn store_ptq1_lanes_half_pair(
    acc: &[[core::arch::aarch64::float32x4_t; 4]; 2],
    chunk_lanes: &mut [[[f32; 4]; 8]; 8],
    r0: usize,
    p_base: usize,
) {
    for (dp, pair_acc) in acc.iter().enumerate() {
        let p = p_base + dp;
        store_f32x4_neon(pair_acc[0], &mut chunk_lanes[r0][2 * p]);
        store_f32x4_neon(pair_acc[1], &mut chunk_lanes[r0][2 * p + 1]);
        store_f32x4_neon(pair_acc[2], &mut chunk_lanes[r0 + 1][2 * p]);
        store_f32x4_neon(pair_acc[3], &mut chunk_lanes[r0 + 1][2 * p + 1]);
    }
}

#[target_feature(enable = "neon,i8mm")]
fn ptq1_scaled_8x8_chunk1_pinned_panels_i8mm(
    rows: [&[u8]; 8],
    chunk_panels: &[&[super::Ptq1PinnedI8mmPairBlock]; 4],
    output: &mut [[f32; 8]; 8],
) -> Option<()> {
    let mut out_buf = [[[0.0_f32; 8]; 8]; 1];
    ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<1, 8>(rows, &[*chunk_panels], &mut out_buf)?;
    *output = out_buf[0];
    Some(())
}

#[expect(
    clippy::too_many_lines,
    reason = "K-tiled 4x4 register-blocked PTQ1 pinned I8MM kernel keeps 16 FP32 accumulators (31/32 regs) and unpacks 4 rows once per K_TILE."
)]
#[target_feature(enable = "neon,i8mm")]
fn ptq1_scaled_8x8_chunks_pinned_panels_i8mm<const CHUNKS: usize, const K_TILE: usize>(
    rows: [&[u8]; 8],
    panels: &[[&[super::Ptq1PinnedI8mmPairBlock]; 4]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{
        vandq_u16, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vdupq_n_s8, vdupq_n_u16,
        vget_low_f16, vld1q_u16, vmaxq_u16, vmaxvq_u16, vreinterpretq_f16_u16, vzip1q_f32,
        vzip2q_f32,
    };

    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let block_count = row_chunks[0].len();
    let mut lanes_buf;
    let lanes: &mut [[[[f32; 4]; 8]; 8]] = if block_count > K_TILE {
        lanes_buf = [[[[0.0_f32; 4]; 8]; 8]; CHUNKS];
        &mut lanes_buf[..]
    } else {
        &mut []
    };
    let zero_s32 = vdupq_n_s32(0);
    let mask_7fff = vdupq_n_u16(0x7fff);
    let mut umax_scales = vdupq_n_u16(0);

    for k_base in (0..block_count).step_by(K_TILE) {
        let tile_len = (block_count - k_base).min(K_TILE);
        let is_first = k_base == 0;
        let is_last = k_base + tile_len == block_count;

        let mut tile_rs = [[vdupq_n_f32(0.0); 4]; K_TILE];
        for (k_off, rs_slot) in tile_rs.iter_mut().enumerate().take(tile_len) {
            let block_idx = k_base + k_off;
            prefetch_row_blocks(&row_chunks, block_idx, block_count);
            let bits: [u16; 8] = std::array::from_fn(|r| ptq1_scale_u16(&row_chunks[r][block_idx]));
            // SAFETY: `bits` is an initialized eight-element `u16` array.
            let raw = unsafe { vld1q_u16(bits.as_ptr()) };
            umax_scales = vmaxq_u16(umax_scales, vandq_u16(raw, mask_7fff));
            let half = vreinterpretq_f16_u16(raw);
            let f_lo = vcvt_f32_f16(vget_low_f16(half));
            let f_hi = vcvt_high_f32_f16(half);
            *rs_slot = [
                vzip1q_f32(f_lo, f_lo),
                vzip2q_f32(f_lo, f_lo),
                vzip1q_f32(f_hi, f_hi),
                vzip2q_f32(f_hi, f_hi),
            ];
        }
        if is_last && vmaxvq_u16(umax_scales) >= 0x7c00 {
            return None;
        }

        for row_half in 0..2 {
            let rp_base = row_half * 2;
            let r0 = row_half * 4;
            let mut tile_w = [[[[vdupq_n_s8(0); 4]; 2]; 4]; K_TILE];
            for (k_off, w_groups) in tile_w.iter_mut().enumerate().take(tile_len) {
                let block_idx = k_base + k_off;
                for rp_local in 0..2 {
                    let r = r0 + rp_local * 2;
                    let t_r0 = unpack_ptq1_vectors(&row_chunks[r][block_idx]);
                    let t_r1 = unpack_ptq1_vectors(&row_chunks[r + 1][block_idx]);
                    for (group, group_pair) in w_groups.iter_mut().enumerate() {
                        group_pair[rp_local] = pack_pinned_lane_pair(
                            t_r0[group * 2],
                            t_r0[group * 2 + 1],
                            t_r1[group * 2],
                            t_r1[group * 2 + 1],
                        );
                    }
                }
            }

            for (c, chunk_panels) in panels.iter().take(CHUNKS).enumerate() {
                for p_half in 0..2 {
                    let p_base = p_half * 2;
                    let (mut acc0, mut acc1) = if !is_first && let Some(chunk_lanes) = lanes.get(c)
                    {
                        (
                            load_ptq1_lanes_half_pair(chunk_lanes, r0, p_base),
                            load_ptq1_lanes_half_pair(chunk_lanes, r0 + 2, p_base),
                        )
                    } else {
                        ([[vdupq_n_f32(0.0); 4]; 2], [[vdupq_n_f32(0.0); 4]; 2])
                    };

                    for (k_off, (rs_quad, w_groups)) in
                        tile_rs.iter().zip(tile_w.iter()).enumerate().take(tile_len)
                    {
                        let act_base = (k_base + k_off) * 4;
                        let rs_pair = [rs_quad[rp_base], rs_quad[rp_base + 1]];
                        for (dp, pair_slice) in chunk_panels[p_base..p_base + 2].iter().enumerate()
                        {
                            if k_off + 1 < tile_len {
                                let next_ptr =
                                    pair_slice[act_base + 4].planes.as_ptr().cast::<u8>();
                                prefetch_l1(next_ptr);
                                prefetch_l1(next_ptr.wrapping_add(64));
                                prefetch_l1(next_ptr.wrapping_add(128));
                                prefetch_l1(next_ptr.wrapping_add(192));
                                prefetch_l1(next_ptr.wrapping_add(256));
                            }
                            for (group, w_pair) in w_groups.iter().enumerate() {
                                ptq1_pinned_smmla_planes_dual(
                                    w_pair,
                                    &pair_slice[act_base + group],
                                    rs_pair,
                                    zero_s32,
                                    &mut acc0[dp],
                                    &mut acc1[dp],
                                );
                            }
                        }
                    }

                    if is_last {
                        for dp in 0..2 {
                            ptq1_pinned_reduce_pair_acc(
                                &acc0[dp],
                                r0,
                                p_base + dp,
                                &mut outputs[c],
                            )?;
                            ptq1_pinned_reduce_pair_acc(
                                &acc1[dp],
                                r0 + 2,
                                p_base + dp,
                                &mut outputs[c],
                            )?;
                        }
                    } else if let Some(chunk_lanes) = lanes.get_mut(c) {
                        store_ptq1_lanes_half_pair(&acc0, chunk_lanes, r0, p_base);
                        store_ptq1_lanes_half_pair(&acc1, chunk_lanes, r0 + 2, p_base);
                    }
                }
            }
        }
    }

    Some(())
}

#[inline]
pub(super) fn ptq1_detected_dot_scaled_8x8_chunks_with_pinned_panels(
    detected: super::Ptq1Dotprod,
    rows: [&[u8]; 8],
    panels: &[[&[super::Ptq1PinnedI8mmPairBlock]; 4]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    if !detected.i8mm {
        return None;
    }
    match panels.len() {
        // SAFETY: `detected.i8mm` was established by `has_dotprod() && has_i8mm()`,
        // and the safe parent checked chunk/panel/row extents and finite activation scales.
        1 => unsafe {
            ptq1_scaled_8x8_chunk1_pinned_panels_i8mm(rows, &panels[0], &mut outputs[0])
        },
        // SAFETY: see arm `1` above.
        2 => unsafe { ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<2, 8>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        3 => unsafe { ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<3, 8>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        4 => unsafe { ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<4, 8>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        5 => unsafe { ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<5, 8>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        6 => unsafe { ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<6, 8>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        7 => unsafe { ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<7, 8>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        8 => unsafe { ptq1_scaled_8x8_chunks_pinned_panels_i8mm::<8, 8>(rows, panels, outputs) },
        _ => None,
    }
}

#[inline]
pub(super) fn ptq1_detected_dot_scaled_8x8_chunks<
    const PINNED: bool,
    A: super::Q8ActivationView,
>(
    detected: super::Ptq1Dotprod,
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    if PINNED {
        if detected.i8mm && (1..=8).contains(&chunks.len()) {
            let q8_len = chunks[0][0].len();
            let mut packed = Vec::with_capacity(chunks.len() * 4 * q8_len);
            for chunk in chunks {
                for p in 0..4 {
                    ptq1_append_pinned_i8mm_pair_blocks(
                        chunk[2 * p],
                        chunk[2 * p + 1],
                        &mut packed,
                    );
                }
            }
            let mut panel_chunks: [[&[super::Ptq1PinnedI8mmPairBlock]; 4]; 8] = [[&[]; 4]; 8];
            for (c, panel_chunk) in panel_chunks[..chunks.len()].iter_mut().enumerate() {
                for (p, slot) in panel_chunk.iter_mut().enumerate() {
                    let start = (c * 4 + p) * q8_len;
                    *slot = &packed[start..start + q8_len];
                }
            }
            return ptq1_detected_dot_scaled_8x8_chunks_with_pinned_panels(
                detected,
                rows,
                &panel_chunks[..chunks.len()],
                outputs,
            );
        }
        match chunks.len() {
            // SAFETY: constructing `Ptq1Dotprod` verified CPU/OS `dotprod` and baseline `neon`,
            // and the safe parent checked chunk/row extents and finite activation scales.
            1 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<1, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            2 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<2, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            3 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<3, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            4 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<4, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            5 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<5, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            6 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<6, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            7 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<7, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            8 => unsafe { ptq1_scaled_8x8_chunks_pinned_dotprod::<8, A>(rows, chunks, outputs) },
            _ => None,
        }
    } else if detected.i8mm {
        match chunks.len() {
            // SAFETY: `detected.i8mm` was established by `has_dotprod() && has_i8mm()`,
            // and the safe parent checked chunk/row extents and finite activation scales.
            1 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<1, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            2 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<2, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            3 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<3, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            4 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<4, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            5 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<5, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            6 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<6, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            7 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<7, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            8 => unsafe { ptq1_scaled_8x8_chunks_source_i8mm::<8, A>(rows, chunks, outputs) },
            _ => None,
        }
    } else {
        match chunks.len() {
            // SAFETY: constructing `Ptq1Dotprod` verified CPU/OS `dotprod` and baseline `neon`,
            // and the safe parent checked chunk/row extents and finite activation scales.
            1 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<1, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            2 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<2, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            3 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<3, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            4 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<4, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            5 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<5, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            6 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<6, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            7 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<7, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            8 => unsafe { ptq1_scaled_8x8_chunks_source_dotprod::<8, A>(rows, chunks, outputs) },
            _ => None,
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn pack_q8_i8mm_pair_block<A: super::Q8ActivationView>(b0: &A, b1: &A) -> super::Q8I8mmPairBlock {
    let h0 = b0.values().as_chunks::<16>().0;
    let h1 = b1.values().as_chunks::<16>().0;
    let (a_h0_lo, a_h0_hi) = pair_s8_lo_hi(load_s8x16(&h0[0]), load_s8x16(&h1[0]));
    let (a_h1_lo, a_h1_hi) = pair_s8_lo_hi(load_s8x16(&h0[1]), load_s8x16(&h1[1]));
    let mut planes = [[0_i8; 16]; 4];
    store_s8x16(a_h0_lo, &mut planes[0]);
    store_s8x16(a_h0_hi, &mut planes[1]);
    store_s8x16(a_h1_lo, &mut planes[2]);
    store_s8x16(a_h1_hi, &mut planes[3]);
    super::Q8I8mmPairBlock {
        planes,
        scales: [b0.scale(), b1.scale()],
    }
}

#[inline]
pub(super) fn q8_append_i8mm_pair_blocks<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut Vec<super::Q8I8mmPairBlock>,
) {
    // SAFETY: Baseline NEON is mandatory on `aarch64` targets and caller verified matching extents.
    unsafe { append_q8_i8mm_pair_blocks_neon(t0, t1, out) };
}

#[inline]
pub(super) fn q8_pack_i8mm_pair_blocks_into<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut [super::Q8I8mmPairBlock],
) {
    // SAFETY: Baseline NEON is mandatory on `aarch64` targets and caller verified matching extents.
    unsafe { pack_q8_i8mm_pair_blocks_into_neon(t0, t1, out) };
}

#[target_feature(enable = "neon")]
fn append_q8_i8mm_pair_blocks_neon<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut Vec<super::Q8I8mmPairBlock>,
) {
    out.reserve(t0.len());
    for (b0, b1) in t0.iter().zip(t1.iter()) {
        out.push(pack_q8_i8mm_pair_block(b0, b1));
    }
}

#[target_feature(enable = "neon")]
fn pack_q8_i8mm_pair_blocks_into_neon<A: super::Q8ActivationView>(
    t0: &[A],
    t1: &[A],
    out: &mut [super::Q8I8mmPairBlock],
) {
    for (dst, (b0, b1)) in out.iter_mut().zip(t0.iter().zip(t1.iter())) {
        *dst = pack_q8_i8mm_pair_block(b0, b1);
    }
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn load_q8_0_row_pair_packed(b0: &[u8; 34], b1: &[u8; 34]) -> [int8x16_t; 4] {
    let h0 = b0[2..34].as_chunks::<16>().0;
    let h1 = b1[2..34].as_chunks::<16>().0;
    let (w_h0_lo, w_h0_hi) = pair_s8_lo_hi(
        vreinterpretq_s8_u8(load_u8x16(&h0[0])),
        vreinterpretq_s8_u8(load_u8x16(&h1[0])),
    );
    let (w_h1_lo, w_h1_hi) = pair_s8_lo_hi(
        vreinterpretq_s8_u8(load_u8x16(&h0[1])),
        vreinterpretq_s8_u8(load_u8x16(&h1[1])),
    );
    [w_h0_lo, w_h0_hi, w_h1_lo, w_h1_hi]
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn q8_0_pair_smmla_step(
    w_packed: [int8x16_t; 4],
    a_planes: [int8x16_t; 4],
    as_vec: core::arch::aarch64::float32x4_t,
    rs: core::arch::aarch64::float32x4_t,
    zero_s32: int32x4_t,
    acc: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{vcvtq_f32_s32, vmulq_f32};
    let mut int_dot = smmla_s32(zero_s32, w_packed[0], a_planes[0]);
    int_dot = smmla_s32(int_dot, w_packed[1], a_planes[1]);
    int_dot = smmla_s32(int_dot, w_packed[2], a_planes[2]);
    int_dot = smmla_s32(int_dot, w_packed[3], a_planes[3]);
    let d = vmulq_f32(rs, as_vec);
    f32x4_scale_step::<false>(acc, d, vcvtq_f32_s32(int_dot))
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn q8_0_pair_load_token_planes<A: super::Q8ActivationView>(
    act0: &A,
    act1: &A,
) -> ([int8x16_t; 4], core::arch::aarch64::float32x4_t) {
    let a0_halves = act0.values().as_chunks::<16>().0;
    let a1_halves = act1.values().as_chunks::<16>().0;
    let (a_h0_lo, a_h0_hi) = pair_s8_lo_hi(load_s8x16(&a0_halves[0]), load_s8x16(&a1_halves[0]));
    let (a_h1_lo, a_h1_hi) = pair_s8_lo_hi(load_s8x16(&a0_halves[1]), load_s8x16(&a1_halves[1]));
    (
        [a_h0_lo, a_h0_hi, a_h1_lo, a_h1_hi],
        load_f32x2_dup_neon(&[act0.scale(), act1.scale()]),
    )
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn q8_0_pair_load_panel_planes(
    panel: &super::Q8I8mmPairBlock,
) -> ([int8x16_t; 4], core::arch::aarch64::float32x4_t) {
    (
        [
            load_s8x16(&panel.planes[0]),
            load_s8x16(&panel.planes[1]),
            load_s8x16(&panel.planes[2]),
            load_s8x16(&panel.planes[3]),
        ],
        load_f32x2_dup_neon(&panel.scales),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn store_q8_0_pair_outputs<const PAIRS: usize, const HAS_ODD: bool>(
    row_base: usize,
    acc_pairs: [core::arch::aarch64::float32x4_t; PAIRS],
    acc_odd: core::arch::aarch64::float32x4_t,
    out: &mut [[f32; 8]; 8],
) {
    for (p, acc) in acc_pairs.into_iter().enumerate() {
        let mut vals = [0.0_f32; 4];
        store_f32x4_neon(acc, &mut vals);
        out[row_base][2 * p] = vals[0];
        out[row_base][2 * p + 1] = vals[1];
        out[row_base + 1][2 * p] = vals[2];
        out[row_base + 1][2 * p + 1] = vals[3];
    }
    if HAS_ODD {
        let mut vals = [0.0_f32; 4];
        store_f32x4_neon(acc_odd, &mut vals);
        out[row_base][PAIRS * 2] = vals[0];
        out[row_base + 1][PAIRS * 2] = vals[2];
    }
}

#[target_feature(enable = "neon,i8mm")]
fn q8_0_scaled_8x_pairs_impl_i8mm<
    const PAIRS: usize,
    const HAS_ODD: bool,
    const USE_PANELS: bool,
    A: super::Q8ActivationView,
>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: &[&[super::Q8I8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vdupq_n_f32, vdupq_n_s8, vmax_u16, vmaxv_u16,
        vreinterpret_f16_u16, vzip1q_f32, vzip2q_f32,
    };
    let block_count = tokens[0].len();
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut tmp = [[0.0_f32; 8]; 8];
    let zero_s32 = vdupq_n_s32(0);
    let zero_s8 = vdupq_n_s8(0);
    let mask_7fff = vdup_n_u16(0x7fff);
    let mut umax_scales = vdup_n_u16(0);

    for row_half in 0..2 {
        let rbase = row_half * 4;
        let half_chunks: [&[[u8; 34]]; 4] = [
            row_chunks[rbase],
            row_chunks[rbase + 1],
            row_chunks[rbase + 2],
            row_chunks[rbase + 3],
        ];
        let mut acc0 = [vdupq_n_f32(0.0); PAIRS];
        let mut acc1 = [vdupq_n_f32(0.0); PAIRS];
        let mut odd0 = vdupq_n_f32(0.0);
        let mut odd1 = vdupq_n_f32(0.0);

        for block_idx in 0..block_count {
            prefetch_row_blocks(&half_chunks, block_idx, block_count);
            let blocks = [
                &half_chunks[0][block_idx],
                &half_chunks[1][block_idx],
                &half_chunks[2][block_idx],
                &half_chunks[3][block_idx],
            ];
            let scale_u16 = load_f16_scales_x4_pq2(blocks);
            umax_scales = vmax_u16(umax_scales, vand_u16(scale_u16, mask_7fff));
            let row_scales = vcvt_f32_f16(vreinterpret_f16_u16(scale_u16));
            let rs01 = vzip1q_f32(row_scales, row_scales);
            let rs23 = vzip2q_f32(row_scales, row_scales);
            let w0 = load_q8_0_row_pair_packed(blocks[0], blocks[1]);
            let w1 = load_q8_0_row_pair_packed(blocks[2], blocks[3]);

            for p in 0..PAIRS {
                let (a_planes, as_vec) = if USE_PANELS {
                    if block_idx + 2 < block_count {
                        let ptr = panels[p][block_idx + 2].planes.as_ptr().cast::<u8>();
                        prefetch_l1(ptr);
                        prefetch_l1(ptr.wrapping_add(64));
                    }
                    q8_0_pair_load_panel_planes(&panels[p][block_idx])
                } else {
                    if block_idx + 2 < block_count {
                        prefetch_l1(tokens[2 * p][block_idx + 2].values().as_ptr().cast::<u8>());
                        prefetch_l1(
                            tokens[2 * p + 1][block_idx + 2]
                                .values()
                                .as_ptr()
                                .cast::<u8>(),
                        );
                    }
                    q8_0_pair_load_token_planes(
                        &tokens[2 * p][block_idx],
                        &tokens[2 * p + 1][block_idx],
                    )
                };
                acc0[p] = q8_0_pair_smmla_step(w0, a_planes, as_vec, rs01, zero_s32, acc0[p]);
                acc1[p] = q8_0_pair_smmla_step(w1, a_planes, as_vec, rs23, zero_s32, acc1[p]);
            }
            if HAS_ODD {
                let odd_act = &tokens[PAIRS * 2][block_idx];
                if block_idx + 2 < block_count {
                    prefetch_l1(
                        tokens[PAIRS * 2][block_idx + 2]
                            .values()
                            .as_ptr()
                            .cast::<u8>(),
                    );
                }
                let a_halves = odd_act.values().as_chunks::<16>().0;
                let (a_h0_lo, a_h0_hi) = pair_s8_lo_hi(load_s8x16(&a_halves[0]), zero_s8);
                let (a_h1_lo, a_h1_hi) = pair_s8_lo_hi(load_s8x16(&a_halves[1]), zero_s8);
                let a_planes = [a_h0_lo, a_h0_hi, a_h1_lo, a_h1_hi];
                let as_odd = odd_act.scale();
                let as_vec = load_f32x4_neon(&[as_odd, 0.0, as_odd, 0.0]);
                odd0 = q8_0_pair_smmla_step(w0, a_planes, as_vec, rs01, zero_s32, odd0);
                odd1 = q8_0_pair_smmla_step(w1, a_planes, as_vec, rs23, zero_s32, odd1);
            }
        }
        store_q8_0_pair_outputs::<PAIRS, HAS_ODD>(rbase, acc0, odd0, &mut tmp);
        store_q8_0_pair_outputs::<PAIRS, HAS_ODD>(rbase + 2, acc1, odd1, &mut tmp);
    }

    if vmaxv_u16(umax_scales) >= 0x7c00 || !tmp.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    *out = tmp;
    Some(())
}

#[target_feature(enable = "neon,i8mm")]
fn q8_0_scaled_8x_pairs_i8mm<
    const PAIRS: usize,
    const HAS_ODD: bool,
    A: super::Q8ActivationView,
>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    q8_0_scaled_8x_pairs_impl_i8mm::<PAIRS, HAS_ODD, false, A>(rows, tokens, &[], out)
}

#[target_feature(enable = "neon,i8mm")]
fn q8_0_scaled_8x_tokens_panels_i8mm<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: &[&[super::Q8I8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => q8_0_scaled_8x_pairs_impl_i8mm::<0, true, false, A>(rows, tokens, panels, out),
        2 => q8_0_scaled_8x_pairs_impl_i8mm::<1, false, true, A>(rows, tokens, panels, out),
        3 => q8_0_scaled_8x_pairs_impl_i8mm::<1, true, true, A>(rows, tokens, panels, out),
        4 => q8_0_scaled_8x_pairs_impl_i8mm::<2, false, true, A>(rows, tokens, panels, out),
        5 => q8_0_scaled_8x_pairs_impl_i8mm::<2, true, true, A>(rows, tokens, panels, out),
        6 => q8_0_scaled_8x_pairs_impl_i8mm::<3, false, true, A>(rows, tokens, panels, out),
        7 => q8_0_scaled_8x_pairs_impl_i8mm::<3, true, true, A>(rows, tokens, panels, out),
        8 => q8_0_scaled_8x_pairs_impl_i8mm::<4, false, true, A>(rows, tokens, panels, out),
        _ => None,
    }
}

#[target_feature(enable = "neon,i8mm")]
fn q8_0_scaled_8x_tokens_i8mm<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => q8_0_scaled_8x_pairs_i8mm::<0, true, A>(rows, tokens, out),
        2 => q8_0_scaled_8x_pairs_i8mm::<1, false, A>(rows, tokens, out),
        3 => q8_0_scaled_8x_pairs_i8mm::<1, true, A>(rows, tokens, out),
        4 => q8_0_scaled_8x_pairs_i8mm::<2, false, A>(rows, tokens, out),
        5 => q8_0_scaled_8x_pairs_i8mm::<2, true, A>(rows, tokens, out),
        6 => q8_0_scaled_8x_pairs_i8mm::<3, false, A>(rows, tokens, out),
        7 => q8_0_scaled_8x_pairs_i8mm::<3, true, A>(rows, tokens, out),
        8 => q8_0_scaled_8x_pairs_i8mm::<4, false, A>(rows, tokens, out),
        _ => None,
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q8_0_4rows_sdot<const TOKENS: usize, A: super::Q8ActivationView>(
    blocks: [&[u8; 34]; 4],
    row_scales: [f32; 4],
    tokens: &[&[A]],
    block_idx: usize,
    mut acc: [core::arch::aarch64::float32x4_t; TOKENS],
) -> [core::arch::aarch64::float32x4_t; TOKENS] {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};
    let rs_vec = load_f32x4_neon(&row_scales);
    let (w0_0, w0_1) = {
        let h = blocks[0][2..34].as_chunks::<16>().0;
        (
            vreinterpretq_s8_u8(load_u8x16(&h[0])),
            vreinterpretq_s8_u8(load_u8x16(&h[1])),
        )
    };
    let (w1_0, w1_1) = {
        let h = blocks[1][2..34].as_chunks::<16>().0;
        (
            vreinterpretq_s8_u8(load_u8x16(&h[0])),
            vreinterpretq_s8_u8(load_u8x16(&h[1])),
        )
    };
    let (w2_0, w2_1) = {
        let h = blocks[2][2..34].as_chunks::<16>().0;
        (
            vreinterpretq_s8_u8(load_u8x16(&h[0])),
            vreinterpretq_s8_u8(load_u8x16(&h[1])),
        )
    };
    let (w3_0, w3_1) = {
        let h = blocks[3][2..34].as_chunks::<16>().0;
        (
            vreinterpretq_s8_u8(load_u8x16(&h[0])),
            vreinterpretq_s8_u8(load_u8x16(&h[1])),
        )
    };
    for (t, tok) in tokens.iter().enumerate() {
        let act = &tok[block_idx];
        let a_halves = act.values().as_chunks::<16>().0;
        let a0 = load_s8x16(&a_halves[0]);
        let a1 = load_s8x16(&a_halves[1]);
        let d0 = sdot32_vec(w0_0, w0_1, a0, a1);
        let d1 = sdot32_vec(w1_0, w1_1, a0, a1);
        let d2 = sdot32_vec(w2_0, w2_1, a0, a1);
        let d3 = sdot32_vec(w3_0, w3_1, a0, a1);
        let dots = vcvtq_f32_s32(reduce4_s32x4_addp(d0, d1, d2, d3));
        let d = vmulq_f32(rs_vec, vdupq_n_f32(act.scale()));
        acc[t] = f32x4_scale_step::<false>(acc[t], d, dots);
    }
    acc
}

#[target_feature(enable = "neon,dotprod")]
fn q8_0_scaled_8x_n_dotprod<const TOKENS: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::vdupq_n_f32;
    let block_count = tokens[0].len();
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut acc_lo = [vdupq_n_f32(0.0); TOKENS];
    let mut acc_hi = [vdupq_n_f32(0.0); TOKENS];
    for (block_idx, _) in row_chunks[0].iter().enumerate().take(block_count) {
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let [rs_lo, rs_hi] = widen_row_scales_f16(&blocks)?;
        acc_lo = q8_0_4rows_sdot::<TOKENS, A>(
            [blocks[0], blocks[1], blocks[2], blocks[3]],
            rs_lo,
            tokens,
            block_idx,
            acc_lo,
        );
        acc_hi = q8_0_4rows_sdot::<TOKENS, A>(
            [blocks[4], blocks[5], blocks[6], blocks[7]],
            rs_hi,
            tokens,
            block_idx,
            acc_hi,
        );
    }
    let mut tmp = [[0.0_f32; 8]; 8];
    for t in 0..TOKENS {
        let mut lo = [0.0_f32; 4];
        let mut hi = [0.0_f32; 4];
        store_f32x4_neon(acc_lo[t], &mut lo);
        store_f32x4_neon(acc_hi[t], &mut hi);
        for r in 0..4 {
            tmp[r][t] = lo[r];
            tmp[4 + r][t] = hi[r];
        }
    }
    if !tmp.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    *out = tmp;
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
fn q8_0_scaled_8x_tokens_dotprod<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => {
            *out = singleton_columns(q8_0_octets_sdot(rows, tokens[0])?);
            Some(())
        }
        2 => q8_0_scaled_8x_n_dotprod::<2, A>(rows, tokens, out),
        3 => q8_0_scaled_8x_n_dotprod::<3, A>(rows, tokens, out),
        4 => q8_0_scaled_8x_n_dotprod::<4, A>(rows, tokens, out),
        5 => q8_0_scaled_8x_n_dotprod::<5, A>(rows, tokens, out),
        6 => q8_0_scaled_8x_n_dotprod::<6, A>(rows, tokens, out),
        7 => q8_0_scaled_8x_n_dotprod::<7, A>(rows, tokens, out),
        8 => q8_0_scaled_8x_n_dotprod::<8, A>(rows, tokens, out),
        _ => None,
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn load_f16_scales_x4(blocks: [&[u8; 34]; 4]) -> core::arch::aarch64::uint16x4_t {
    use core::arch::aarch64::{vdup_n_u16, vset_lane_u16};
    let v = vdup_n_u16(u16::from_le_bytes([blocks[0][0], blocks[0][1]]));
    let v = vset_lane_u16::<1>(u16::from_le_bytes([blocks[1][0], blocks[1][1]]), v);
    let v = vset_lane_u16::<2>(u16::from_le_bytes([blocks[2][0], blocks[2][1]]), v);
    vset_lane_u16::<3>(u16::from_le_bytes([blocks[3][0], blocks[3][1]]), v)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn widen_f16_one_finite(bits: u16) -> Option<f32> {
    use core::arch::aarch64::{vcvt_f32_f16, vdup_n_u16, vgetq_lane_f32, vreinterpret_f16_u16};
    if (bits & 0x7fff) >= 0x7c00 {
        return None;
    }
    let v = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits)));
    Some(vgetq_lane_f32::<0>(v))
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q8_0_block_sdot<A: super::Q8ActivationView>(block: &[u8; 34], act: &A) -> int32x4_t {
    let wh = block[2..34].as_chunks::<16>().0;
    let ah = act.values().as_chunks::<16>().0;
    sdot32_vec(
        vreinterpretq_s8_u8(load_u8x16(&wh[0])),
        vreinterpretq_s8_u8(load_u8x16(&wh[1])),
        load_s8x16(&ah[0]),
        load_s8x16(&ah[1]),
    )
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q8_0_quad_sdot_step(
    blocks: [&[u8; 34]; 4],
    a0: int8x16_t,
    a1: int8x16_t,
    rs_vec: core::arch::aarch64::float32x4_t,
    act_scale_vec: core::arch::aarch64::float32x4_t,
    sum: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{vcvtq_f32_s32, vmulq_f32};
    let w0 = blocks[0][2..34].as_chunks::<16>().0;
    let w1 = blocks[1][2..34].as_chunks::<16>().0;
    let w2 = blocks[2][2..34].as_chunks::<16>().0;
    let w3 = blocks[3][2..34].as_chunks::<16>().0;
    let mut d0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(load_u8x16(&w0[0])), a0);
    let mut d1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(load_u8x16(&w1[0])), a0);
    let mut d2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(load_u8x16(&w2[0])), a0);
    let mut d3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(load_u8x16(&w3[0])), a0);
    d0 = vdotq_s32(d0, vreinterpretq_s8_u8(load_u8x16(&w0[1])), a1);
    d1 = vdotq_s32(d1, vreinterpretq_s8_u8(load_u8x16(&w1[1])), a1);
    d2 = vdotq_s32(d2, vreinterpretq_s8_u8(load_u8x16(&w2[1])), a1);
    d3 = vdotq_s32(d3, vreinterpretq_s8_u8(load_u8x16(&w3[1])), a1);
    let dots = vcvtq_f32_s32(reduce4_s32x4_addp(d0, d1, d2, d3));
    let d = vmulq_f32(rs_vec, act_scale_vec);
    f32x4_scale_step::<false>(sum, d, dots)
}

#[target_feature(enable = "neon,dotprod")]
fn q8_0_1row_sdot<A: super::Q8ActivationView>(row: &[u8], activation: &[A]) -> Option<[f32; 1]> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vcvtq_f32_s32, vdup_n_u16, vgetq_lane_f32, vmaxv_u16, vmulq_f32,
        vreinterpret_f16_u16,
    };
    let row_chunks = row.as_chunks::<34>().0;
    let block_count = activation.len();
    if block_count == 0 || row_chunks.len() != block_count {
        return None;
    }
    let (row_quads, row_tail) = row_chunks.as_chunks::<4>();
    let (act_quads, act_tail) = activation.as_chunks::<4>();
    let mask_7fff = vdup_n_u16(0x7fff);
    let mut sum = 0.0_f32;
    for (w_quad, a_quad) in row_quads.iter().zip(act_quads.iter()) {
        let s = load_f16_scales_x4([&w_quad[0], &w_quad[1], &w_quad[2], &w_quad[3]]);
        if vmaxv_u16(vand_u16(s, mask_7fff)) >= 0x7c00 {
            return None;
        }
        let rs = vcvt_f32_f16(vreinterpret_f16_u16(s));
        let as_vec = load_f32x4_neon(&[
            a_quad[0].scale(),
            a_quad[1].scale(),
            a_quad[2].scale(),
            a_quad[3].scale(),
        ]);
        let d_vec = vmulq_f32(rs, as_vec);
        let d0 = q8_0_block_sdot(&w_quad[0], &a_quad[0]);
        let d1 = q8_0_block_sdot(&w_quad[1], &a_quad[1]);
        let d2 = q8_0_block_sdot(&w_quad[2], &a_quad[2]);
        let d3 = q8_0_block_sdot(&w_quad[3], &a_quad[3]);
        let dots = vcvtq_f32_s32(reduce4_s32x4_addp(d0, d1, d2, d3));
        let prods = vmulq_f32(d_vec, dots);
        sum = (((sum + vgetq_lane_f32::<0>(prods)) + vgetq_lane_f32::<1>(prods))
            + vgetq_lane_f32::<2>(prods))
            + vgetq_lane_f32::<3>(prods);
    }
    for (wb, ab) in row_tail.iter().zip(act_tail.iter()) {
        let bits = u16::from_le_bytes([wb[0], wb[1]]);
        let rs = widen_f16_one_finite(bits)?;
        let dot = vaddvq_s32(q8_0_block_sdot(wb, ab));
        #[expect(
            clippy::cast_precision_loss,
            clippy::as_conversions,
            clippy::suboptimal_flops,
            reason = "32-element i8 dot fits exactly in f32 and non-FMA order matches dot_legacy."
        )]
        {
            sum += (rs * ab.scale()) * (dot as f32);
        }
    }
    sum.is_finite().then_some([sum])
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q8_0_4rows_pair_step<A: super::Q8ActivationView>(
    b0: [&[u8; 34]; 4],
    b1: [&[u8; 34]; 4],
    act0: &A,
    act1: &A,
    mask_7fff: core::arch::aarch64::uint16x8_t,
    mut sum0: core::arch::aarch64::float32x4_t,
) -> Option<core::arch::aarch64::float32x4_t> {
    use core::arch::aarch64::{
        vandq_u16, vcombine_u16, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vget_low_u16,
        vmaxvq_u16, vreinterpret_f16_u16, vreinterpretq_f16_u16,
    };
    let s_pair = vcombine_u16(load_f16_scales_x4(b0), load_f16_scales_x4(b1));
    if vmaxvq_u16(vandq_u16(s_pair, mask_7fff)) >= 0x7c00 {
        return None;
    }
    let rs0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(s_pair)));
    let rs1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(s_pair));

    let a0_h = act0.values().as_chunks::<16>().0;
    let a1_h = act1.values().as_chunks::<16>().0;
    let a00 = load_s8x16(&a0_h[0]);
    let a01 = load_s8x16(&a0_h[1]);
    let a10 = load_s8x16(&a1_h[0]);
    let a11 = load_s8x16(&a1_h[1]);

    sum0 = q8_0_quad_sdot_step(b0, a00, a01, rs0, vdupq_n_f32(act0.scale()), sum0);
    sum0 = q8_0_quad_sdot_step(b1, a10, a11, rs1, vdupq_n_f32(act1.scale()), sum0);
    Some(sum0)
}

#[target_feature(enable = "neon,dotprod")]
fn q8_0_4rows_sdot_full<A: super::Q8ActivationView>(
    rows: [&[u8]; 4],
    activation: &[A],
) -> Option<[f32; 4]> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vdupq_n_f32, vdupq_n_u16, vmaxv_u16,
        vreinterpret_f16_u16,
    };
    let block_count = activation.len();
    let row_chunks: [&[[u8; 34]]; 4] = rows.map(|row| row.as_chunks::<34>().0);
    if block_count == 0 || row_chunks.iter().any(|c| c.len() != block_count) {
        return None;
    }
    let (act_pairs, act_tail) = activation.as_chunks::<2>();
    let r0 = row_chunks[0].as_chunks::<2>();
    let r1 = row_chunks[1].as_chunks::<2>();
    let r2 = row_chunks[2].as_chunks::<2>();
    let r3 = row_chunks[3].as_chunks::<2>();
    let mut sum0 = vdupq_n_f32(0.0);
    let mask_7fff = vdupq_n_u16(0x7fff);
    for ((((p0, p1), p2), p3), act_pair) in r0.0.iter().zip(r1.0).zip(r2.0).zip(r3.0).zip(act_pairs)
    {
        sum0 = q8_0_4rows_pair_step(
            [&p0[0], &p1[0], &p2[0], &p3[0]],
            [&p0[1], &p1[1], &p2[1], &p3[1]],
            &act_pair[0],
            &act_pair[1],
            mask_7fff,
            sum0,
        )?;
    }
    if let (Some(b0), Some(b1), Some(b2), Some(b3), Some(act0)) = (
        r0.1.first(),
        r1.1.first(),
        r2.1.first(),
        r3.1.first(),
        act_tail.first(),
    ) {
        let blocks = [b0, b1, b2, b3];
        let s = load_f16_scales_x4(blocks);
        if vmaxv_u16(vand_u16(s, vdup_n_u16(0x7fff))) >= 0x7c00 {
            return None;
        }
        let rs0 = vcvt_f32_f16(vreinterpret_f16_u16(s));
        let a0_h = act0.values().as_chunks::<16>().0;
        sum0 = q8_0_quad_sdot_step(
            blocks,
            load_s8x16(&a0_h[0]),
            load_s8x16(&a0_h[1]),
            rs0,
            vdupq_n_f32(act0.scale()),
            sum0,
        );
    }
    let mut out = [0.0_f32; 4];
    store_f32x4_neon(sum0, &mut out);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

macro_rules! q8_0_row_sdot_asm {
    ($p:literal, $acc:literal) => {
        concat!(
            "ldp q28, q29, [{",
            $p,
            "}], #32\n",
            "movi ",
            $acc,
            ".2d, #0\n",
            "sdot ",
            $acc,
            ".4s, v28.16b, v4.16b\n",
            "sdot ",
            $acc,
            ".4s, v29.16b, v5.16b\n",
        )
    };
}

macro_rules! q8_0_8rows_block_asm {
    () => {
        concat!(
            load_scale_octet_asm!("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"),
            "umax v2.8h, v2.8h, v31.8h\n",
            "fcvtl v16.4s, v30.4h\n",
            "fcvtl2 v17.4s, v30.8h\n",
            "fmul v16.4s, v16.4s, v3.s[0]\n",
            "fmul v17.4s, v17.4s, v3.s[0]\n",
            q8_0_row_sdot_asm!("p0", "v20"),
            q8_0_row_sdot_asm!("p1", "v21"),
            q8_0_row_sdot_asm!("p2", "v22"),
            q8_0_row_sdot_asm!("p3", "v23"),
            q8_0_row_sdot_asm!("p4", "v24"),
            q8_0_row_sdot_asm!("p5", "v25"),
            q8_0_row_sdot_asm!("p6", "v26"),
            q8_0_row_sdot_asm!("p7", "v27"),
            "addp v20.4s, v20.4s, v21.4s\n",
            "addp v22.4s, v22.4s, v23.4s\n",
            "addp v20.4s, v20.4s, v22.4s\n",
            "scvtf v20.4s, v20.4s\n",
            "fmul v20.4s, v16.4s, v20.4s\n",
            "fadd {sum0:v}.4s, {sum0:v}.4s, v20.4s\n",
            "addp v24.4s, v24.4s, v25.4s\n",
            "addp v26.4s, v26.4s, v27.4s\n",
            "addp v24.4s, v24.4s, v26.4s\n",
            "scvtf v24.4s, v24.4s\n",
            "fmul v24.4s, v17.4s, v24.4s\n",
            "fadd {sum1:v}.4s, {sum1:v}.4s, v24.4s\n",
        )
    };
}

// Decode one activation block once for both octets. The view may supply
// different field locations on each call, so only the fixed-size weight rows
// use advancing assembly pointers. Activation values enter as typed registers.
#[target_feature(enable = "neon,dotprod")]
fn q8_0_octets_sdot<const ROWS: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; ROWS],
    activation: &[A],
) -> Option<[f32; ROWS]> {
    use core::arch::aarch64::{vdupq_n_f32, vdupq_n_u16, vmaxvq_u16};
    let expected = activation.len().checked_mul(34)?;
    if !matches!(ROWS, 8 | 16) || expected == 0 || rows.iter().any(|r| r.len() != expected) {
        return None;
    }
    let mut ptrs = rows.map(<[u8]>::as_ptr);
    let mut sums = [[vdupq_n_f32(0.0); 2]; 2];
    let mut max_scale = vdupq_n_u16(0);
    for (index, act) in activation.iter().enumerate() {
        if index.is_multiple_of(2) && index + 4 < activation.len() {
            for ptr in &ptrs {
                prefetch_l1(ptr.wrapping_add(136));
            }
        }
        let planes = act.values().as_chunks::<16>().0;
        let lo = load_s8x16(&planes[0]);
        let hi = load_s8x16(&planes[1]);
        let scale = act.scale();
        for ([p0, p1, p2, p3, p4, p5, p6, p7], [sum0, sum1]) in
            ptrs.as_chunks_mut::<8>().0.iter_mut().zip(&mut sums)
        {
            // SAFETY: Every pointer starts at a checked row of exactly
            // activation.len() * 34 bytes. Each iteration reads and advances
            // 2 + 32 bytes once per row. No activation address enters asm.
            unsafe {
                core::arch::asm!(
                    q8_0_8rows_block_asm!(),
                    p0 = inout(reg) *p0,
                    p1 = inout(reg) *p1,
                    p2 = inout(reg) *p2,
                    p3 = inout(reg) *p3,
                    p4 = inout(reg) *p4,
                    p5 = inout(reg) *p5,
                    p6 = inout(reg) *p6,
                    p7 = inout(reg) *p7,
                    sum0 = inout(vreg) *sum0,
                    sum1 = inout(vreg) *sum1,
                    inout("v2") max_scale,
                    in("v3") scale,
                    in("v4") lo,
                    in("v5") hi,
                    out("v16") _,
                    out("v17") _,
                    out("v20") _,
                    out("v21") _,
                    out("v22") _,
                    out("v23") _,
                    out("v24") _,
                    out("v25") _,
                    out("v26") _,
                    out("v27") _,
                    out("v28") _,
                    out("v29") _,
                    out("v30") _,
                    out("v31") _,
                    options(nostack, readonly, preserves_flags),
                );
            }
        }
    }
    if vmaxvq_u16(max_scale) >= 0xf800 {
        return None;
    }
    finish_sdot_rows(&sums.as_flattened()[..ROWS / 4])
}

#[inline]
pub(super) fn q8_0_detected_dot_scaled_rows<const ROWS: usize, A: super::Q8ActivationView>(
    detected: super::Q8Dotprod,
    rows: [&[u8]; ROWS],
    activation: &[A],
) -> Option<[f32; ROWS]> {
    if !detected.dotprod {
        return super::scaled::portable_q8_0_rows_validated::<ROWS, A>(rows, activation);
    }
    match ROWS {
        1 => {
            let r1: [&[u8]; 1] = rows.as_slice().try_into().ok()?;
            // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon`
            // on AArch64; the safe caller validated row/activation extents and finite scales.
            let res = unsafe { q8_0_1row_sdot::<A>(r1[0], activation)? };
            res.as_slice().try_into().ok()
        }
        4 => {
            let r4: [&[u8]; 4] = rows.as_slice().try_into().ok()?;
            // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon`
            // on AArch64; the safe caller validated row/activation extents and finite scales.
            let res = unsafe { q8_0_4rows_sdot_full::<A>(r4, activation)? };
            res.as_slice().try_into().ok()
        }
        8 | 16 => {
            // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon`
            // on AArch64; the safe caller validated row/activation extents and finite scales.
            unsafe { q8_0_octets_sdot(rows, activation) }
        }
        _ => None,
    }
}

#[inline]
pub(super) fn q8_0_detected_dot_scaled_8x_tokens<A: super::Q8ActivationView>(
    detected: super::Q8Dotprod,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm && (tokens.len() >= 2 || !detected.dotprod) {
        // SAFETY: `detected.i8mm` was established by `has_i8mm()` and baseline `neon` on AArch64;
        // the safe caller validated row/token extents, token count `1..=8`, and finite scales.
        unsafe { q8_0_scaled_8x_tokens_i8mm::<A>(rows, tokens, out) }
    } else if detected.dotprod {
        // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon` on
        // AArch64; the safe caller validated row/token extents, token count `1..=8`, and finite scales.
        unsafe { q8_0_scaled_8x_tokens_dotprod::<A>(rows, tokens, out) }
    } else {
        None
    }
}

#[inline]
pub(super) fn q8_0_detected_dot_scaled_8x_tokens_with_panels<A: super::Q8ActivationView>(
    detected: super::Q8Dotprod,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: &[&[super::Q8I8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm && tokens.len() >= 2 {
        // SAFETY: `detected.i8mm` was established by `has_i8mm()` and baseline `neon` on AArch64;
        // the safe caller validated row/token/panel extents and finite scales.
        unsafe { q8_0_scaled_8x_tokens_panels_i8mm::<A>(rows, tokens, panels, out) }
    } else {
        q8_0_detected_dot_scaled_8x_tokens(detected, rows, tokens, out)
    }
}

#[target_feature(enable = "neon,i8mm")]
fn q8_0_scaled_8x8_chunk1_panels_i8mm(
    rows: [&[u8]; 8],
    chunk_panels: &[&[super::Q8I8mmPairBlock]; 4],
    output: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vdupq_n_f32, vmax_u16, vmaxv_u16, vreinterpret_f16_u16,
        vzip1q_f32, vzip2q_f32,
    };

    let block_count = chunk_panels[0].len();
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut out_buf = [[0.0_f32; 8]; 8];
    let zero_s32 = vdupq_n_s32(0);
    let mask_7fff = vdup_n_u16(0x7fff);
    let mut umax_scales = vdup_n_u16(0);

    for row_half in 0..2 {
        let rbase = row_half * 4;
        let half_chunks: [&[[u8; 34]]; 4] = [
            row_chunks[rbase],
            row_chunks[rbase + 1],
            row_chunks[rbase + 2],
            row_chunks[rbase + 3],
        ];
        let mut acc0 = [vdupq_n_f32(0.0); 4];
        let mut acc1 = [vdupq_n_f32(0.0); 4];

        if block_count > 0 {
            for pair_slice in chunk_panels {
                let p0 = pair_slice[0].planes.as_ptr().cast::<u8>();
                prefetch_l1(p0);
                prefetch_l1(p0.wrapping_add(64));
                if block_count > 1 {
                    let p1 = pair_slice[1].planes.as_ptr().cast::<u8>();
                    prefetch_l1(p1);
                    prefetch_l1(p1.wrapping_add(64));
                }
            }
        }

        for block_idx in 0..block_count {
            prefetch_row_blocks(&half_chunks, block_idx, block_count);
            let blocks = [
                &half_chunks[0][block_idx],
                &half_chunks[1][block_idx],
                &half_chunks[2][block_idx],
                &half_chunks[3][block_idx],
            ];
            let scale_u16 = load_f16_scales_x4_pq2(blocks);
            umax_scales = vmax_u16(umax_scales, vand_u16(scale_u16, mask_7fff));
            let row_scales = vcvt_f32_f16(vreinterpret_f16_u16(scale_u16));
            let rs01 = vzip1q_f32(row_scales, row_scales);
            let rs23 = vzip2q_f32(row_scales, row_scales);
            let w0 = load_q8_0_row_pair_packed(blocks[0], blocks[1]);
            let w1 = load_q8_0_row_pair_packed(blocks[2], blocks[3]);

            for (p, pair_slice) in chunk_panels.iter().enumerate() {
                if block_idx + 2 < block_count {
                    let ptr = pair_slice[block_idx + 2].planes.as_ptr().cast::<u8>();
                    prefetch_l1(ptr);
                    prefetch_l1(ptr.wrapping_add(64));
                }
                let (a_planes, as_vec) = q8_0_pair_load_panel_planes(&pair_slice[block_idx]);
                acc0[p] = q8_0_pair_smmla_step(w0, a_planes, as_vec, rs01, zero_s32, acc0[p]);
                acc1[p] = q8_0_pair_smmla_step(w1, a_planes, as_vec, rs23, zero_s32, acc1[p]);
            }
        }
        store_q8_0_pair_outputs::<4, false>(rbase, acc0, vdupq_n_f32(0.0), &mut out_buf);
        store_q8_0_pair_outputs::<4, false>(rbase + 2, acc1, vdupq_n_f32(0.0), &mut out_buf);
    }

    if vmaxv_u16(umax_scales) >= 0x7c00 || !out_buf.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    *output = out_buf;
    Some(())
}

#[expect(
    clippy::too_many_lines,
    reason = "K-tiled Q8_0 8x8 I8MM panel kernel processes two 4-row halves (8 FP32 accumulators) with deferred umax scale check."
)]
#[target_feature(enable = "neon,i8mm")]
fn q8_0_scaled_8x8_chunks_panels_i8mm<const CHUNKS: usize>(
    rows: [&[u8]; 8],
    panels: &[[&[super::Q8I8mmPairBlock]; 4]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vdupq_n_f32, vdupq_n_s8, vmax_u16, vmaxv_u16,
        vreinterpret_f16_u16, vzip1q_f32, vzip2q_f32,
    };

    const K_TILE: usize = 8;
    let block_count = panels[0][0].len();
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut acc_buf = [[[[0.0_f32; 4]; 4]; 4]; CHUNKS];
    let mut out_buf = [[[0.0_f32; 8]; 8]; CHUNKS];
    let zero_s32 = vdupq_n_s32(0);
    let mask_7fff = vdup_n_u16(0x7fff);
    let mut umax_scales = vdup_n_u16(0);

    for k_base in (0..block_count).step_by(K_TILE) {
        let tile_len = (block_count - k_base).min(K_TILE);
        let is_first = k_base == 0;
        let is_last = k_base + tile_len == block_count;

        for row_half in 0..2 {
            let rbase = row_half * 4;
            let half_chunks: [&[[u8; 34]]; 4] = [
                row_chunks[rbase],
                row_chunks[rbase + 1],
                row_chunks[rbase + 2],
                row_chunks[rbase + 3],
            ];
            let mut wp_tile = [[[vdupq_n_s8(0); 4]; 2]; K_TILE];
            let mut rs_tile = [[vdupq_n_f32(0.0); 2]; K_TILE];

            for k_off in 0..tile_len {
                let block_idx = k_base + k_off;
                prefetch_row_blocks(&half_chunks, block_idx, block_count);
                let blocks = [
                    &half_chunks[0][block_idx],
                    &half_chunks[1][block_idx],
                    &half_chunks[2][block_idx],
                    &half_chunks[3][block_idx],
                ];
                let scale_u16 = load_f16_scales_x4_pq2(blocks);
                umax_scales = vmax_u16(umax_scales, vand_u16(scale_u16, mask_7fff));
                let row_scales = vcvt_f32_f16(vreinterpret_f16_u16(scale_u16));
                rs_tile[k_off] = [
                    vzip1q_f32(row_scales, row_scales),
                    vzip2q_f32(row_scales, row_scales),
                ];
                wp_tile[k_off] = [
                    load_q8_0_row_pair_packed(blocks[0], blocks[1]),
                    load_q8_0_row_pair_packed(blocks[2], blocks[3]),
                ];
            }

            let rp0 = row_half * 2;
            let rp1 = rp0 + 1;
            for (c, chunk_panels) in panels.iter().take(CHUNKS).enumerate() {
                let mut acc0: [core::arch::aarch64::float32x4_t; 4] = if is_first {
                    [vdupq_n_f32(0.0); 4]
                } else {
                    std::array::from_fn(|p| load_f32x4_neon(&acc_buf[c][p][rp0]))
                };
                let mut acc1: [core::arch::aarch64::float32x4_t; 4] = if is_first {
                    [vdupq_n_f32(0.0); 4]
                } else {
                    std::array::from_fn(|p| load_f32x4_neon(&acc_buf[c][p][rp1]))
                };

                for k_off in 0..tile_len {
                    let block_idx = k_base + k_off;
                    let [w0, w1] = wp_tile[k_off];
                    let [rs01, rs23] = rs_tile[k_off];
                    for (p, pair_slice) in chunk_panels.iter().enumerate() {
                        if k_off + 2 < tile_len {
                            let ptr = pair_slice[block_idx + 2].planes.as_ptr().cast::<u8>();
                            prefetch_l1(ptr);
                            prefetch_l1(ptr.wrapping_add(64));
                        }
                        let (a_planes, as_vec) =
                            q8_0_pair_load_panel_planes(&pair_slice[block_idx]);
                        acc0[p] =
                            q8_0_pair_smmla_step(w0, a_planes, as_vec, rs01, zero_s32, acc0[p]);
                        acc1[p] =
                            q8_0_pair_smmla_step(w1, a_planes, as_vec, rs23, zero_s32, acc1[p]);
                    }
                }

                if is_last {
                    store_q8_0_pair_outputs::<4, false>(
                        rbase,
                        acc0,
                        vdupq_n_f32(0.0),
                        &mut out_buf[c],
                    );
                    store_q8_0_pair_outputs::<4, false>(
                        rbase + 2,
                        acc1,
                        vdupq_n_f32(0.0),
                        &mut out_buf[c],
                    );
                } else {
                    for p in 0..4 {
                        store_f32x4_neon(acc0[p], &mut acc_buf[c][p][rp0]);
                        store_f32x4_neon(acc1[p], &mut acc_buf[c][p][rp1]);
                    }
                }
            }
        }
    }

    if vmaxv_u16(umax_scales) >= 0x7c00
        || !out_buf.iter().flatten().flatten().all(|v| v.is_finite())
    {
        return None;
    }
    for (dst, src) in outputs.iter_mut().zip(out_buf.iter()) {
        *dst = *src;
    }
    Some(())
}

#[inline]
pub(super) fn q8_0_detected_dot_scaled_8x8_chunks_with_panels(
    detected: super::Q8Dotprod,
    rows: [&[u8]; 8],
    panels: &[[&[super::Q8I8mmPairBlock]; 4]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    if !detected.i8mm {
        return None;
    }
    match panels.len() {
        // SAFETY: `detected.i8mm` was established by `has_i8mm()` and baseline `neon` on AArch64;
        // the safe caller validated row/panel extents and finite activation scales.
        1 => unsafe { q8_0_scaled_8x8_chunk1_panels_i8mm(rows, &panels[0], &mut outputs[0]) },
        // SAFETY: see arm `1` above.
        2 => unsafe { q8_0_scaled_8x8_chunks_panels_i8mm::<2>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        3 => unsafe { q8_0_scaled_8x8_chunks_panels_i8mm::<3>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        4 => unsafe { q8_0_scaled_8x8_chunks_panels_i8mm::<4>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        5 => unsafe { q8_0_scaled_8x8_chunks_panels_i8mm::<5>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        6 => unsafe { q8_0_scaled_8x8_chunks_panels_i8mm::<6>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        7 => unsafe { q8_0_scaled_8x8_chunks_panels_i8mm::<7>(rows, panels, outputs) },
        // SAFETY: see arm `1` above.
        8 => unsafe { q8_0_scaled_8x8_chunks_panels_i8mm::<8>(rows, panels, outputs) },
        _ => None,
    }
}

#[target_feature(enable = "neon,i8mm")]
fn q8_0_scaled_8x8_chunks_i8mm<const CHUNKS: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s8, vmulq_f32};

    const K_TILE: usize = 8;
    let block_count = chunks[0][0].len();
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut acc_buf = [[[[0.0_f32; 4]; 4]; 4]; CHUNKS];
    let mut out_buf = [[[0.0_f32; 8]; 8]; CHUNKS];
    let zero_s32 = vdupq_n_s32(0);

    for k_base in (0..block_count).step_by(K_TILE) {
        let tile_len = (block_count - k_base).min(K_TILE);
        let is_first = k_base == 0;
        let is_last = k_base + tile_len == block_count;
        let mut wp_tile = [[[vdupq_n_s8(0); 4]; 4]; K_TILE];
        let mut rs_tile = [[vdupq_n_f32(0.0); 4]; K_TILE];
        for k_off in 0..tile_len {
            let block_idx = k_base + k_off;
            prefetch_row_blocks(&row_chunks, block_idx, block_count);
            let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
            let [rs_lo, rs_hi] = widen_row_scales_f16(&blocks)?;
            wp_tile[k_off] = [
                load_q8_0_row_pair_packed(blocks[0], blocks[1]),
                load_q8_0_row_pair_packed(blocks[2], blocks[3]),
                load_q8_0_row_pair_packed(blocks[4], blocks[5]),
                load_q8_0_row_pair_packed(blocks[6], blocks[7]),
            ];
            rs_tile[k_off] = [
                load_f32x4_neon(&[rs_lo[0], rs_lo[0], rs_lo[1], rs_lo[1]]),
                load_f32x4_neon(&[rs_lo[2], rs_lo[2], rs_lo[3], rs_lo[3]]),
                load_f32x4_neon(&[rs_hi[0], rs_hi[0], rs_hi[1], rs_hi[1]]),
                load_f32x4_neon(&[rs_hi[2], rs_hi[2], rs_hi[3], rs_hi[3]]),
            ];
        }
        for (c, chunk) in chunks.iter().take(CHUNKS).enumerate() {
            for p in 0..4 {
                let mut acc = if is_first {
                    [vdupq_n_f32(0.0); 4]
                } else {
                    std::array::from_fn(|rp| load_f32x4_neon(&acc_buf[c][p][rp]))
                };
                for k_off in 0..tile_len {
                    let block_idx = k_base + k_off;
                    if k_off + 2 < tile_len {
                        prefetch_l1(chunk[2 * p][block_idx + 2].values().as_ptr().cast::<u8>());
                        prefetch_l1(
                            chunk[2 * p + 1][block_idx + 2]
                                .values()
                                .as_ptr()
                                .cast::<u8>(),
                        );
                    }
                    let act0 = &chunk[2 * p][block_idx];
                    let act1 = &chunk[2 * p + 1][block_idx];
                    let a0_halves = act0.values().as_chunks::<16>().0;
                    let a1_halves = act1.values().as_chunks::<16>().0;
                    let (a_h0_lo, a_h0_hi) =
                        pair_s8_lo_hi(load_s8x16(&a0_halves[0]), load_s8x16(&a1_halves[0]));
                    let (a_h1_lo, a_h1_hi) =
                        pair_s8_lo_hi(load_s8x16(&a0_halves[1]), load_s8x16(&a1_halves[1]));
                    let as_vec =
                        load_f32x4_neon(&[act0.scale(), act1.scale(), act0.scale(), act1.scale()]);
                    for ((&w_packed, &rs), acc_reg) in wp_tile[k_off]
                        .iter()
                        .zip(rs_tile[k_off].iter())
                        .zip(acc.iter_mut())
                    {
                        let mut int_dot = smmla_s32(zero_s32, w_packed[0], a_h0_lo);
                        int_dot = smmla_s32(int_dot, w_packed[1], a_h0_hi);
                        int_dot = smmla_s32(int_dot, w_packed[2], a_h1_lo);
                        int_dot = smmla_s32(int_dot, w_packed[3], a_h1_hi);
                        let d = vmulq_f32(rs, as_vec);
                        *acc_reg = f32x4_scale_step::<false>(*acc_reg, d, vcvtq_f32_s32(int_dot));
                    }
                }
                if is_last {
                    for (rp, &acc_reg) in acc.iter().enumerate() {
                        let mut vals = [0.0_f32; 4];
                        store_f32x4_neon(acc_reg, &mut vals);
                        let r0 = rp * 2;
                        let r1 = r0 + 1;
                        out_buf[c][r0][2 * p] = vals[0];
                        out_buf[c][r0][2 * p + 1] = vals[1];
                        out_buf[c][r1][2 * p] = vals[2];
                        out_buf[c][r1][2 * p + 1] = vals[3];
                    }
                } else {
                    for (rp, &acc_reg) in acc.iter().enumerate() {
                        store_f32x4_neon(acc_reg, &mut acc_buf[c][p][rp]);
                    }
                }
            }
        }
    }

    if !out_buf.iter().flatten().flatten().all(|v| v.is_finite()) {
        return None;
    }
    for (dst, src) in outputs.iter_mut().zip(out_buf.iter()) {
        *dst = *src;
    }
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
fn q8_0_scaled_8x8_chunks_dotprod<const CHUNKS: usize, A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vmulq_f32};

    let block_count = chunks[0][0].len();
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut acc_buf = [[[[0.0_f32; 4]; 8]; 2]; CHUNKS];

    for block_idx in 0..block_count {
        prefetch_row_blocks(&row_chunks, block_idx, block_count);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let [rs_lo, rs_hi] = widen_row_scales_f16(&blocks)?;
        let halves = [
            ([blocks[0], blocks[1], blocks[2], blocks[3]], rs_lo),
            ([blocks[4], blocks[5], blocks[6], blocks[7]], rs_hi),
        ];
        for (row_half, (row_blocks, row_scales)) in halves.into_iter().enumerate() {
            let rs_vec = load_f32x4_neon(&row_scales);
            let w_pairs: [(int8x16_t, int8x16_t); 4] = row_blocks.map(|block| {
                let h = block[2..34].as_chunks::<16>().0;
                (
                    vreinterpretq_s8_u8(load_u8x16(&h[0])),
                    vreinterpretq_s8_u8(load_u8x16(&h[1])),
                )
            });
            for (c, chunk) in chunks.iter().take(CHUNKS).enumerate() {
                for (t, tok) in chunk.iter().enumerate() {
                    let act = &tok[block_idx];
                    let a_halves = act.values().as_chunks::<16>().0;
                    let a0 = load_s8x16(&a_halves[0]);
                    let a1 = load_s8x16(&a_halves[1]);
                    let d0 = sdot32_vec(w_pairs[0].0, w_pairs[0].1, a0, a1);
                    let d1 = sdot32_vec(w_pairs[1].0, w_pairs[1].1, a0, a1);
                    let d2 = sdot32_vec(w_pairs[2].0, w_pairs[2].1, a0, a1);
                    let d3 = sdot32_vec(w_pairs[3].0, w_pairs[3].1, a0, a1);
                    let dots = vcvtq_f32_s32(reduce4_s32x4_addp(d0, d1, d2, d3));
                    let d = vmulq_f32(rs_vec, vdupq_n_f32(act.scale()));
                    let cur = load_f32x4_neon(&acc_buf[c][row_half][t]);
                    let next = f32x4_scale_step::<false>(cur, d, dots);
                    store_f32x4_neon(next, &mut acc_buf[c][row_half][t]);
                }
            }
        }
    }

    let mut out_buf = [[[0.0_f32; 8]; 8]; CHUNKS];
    for (chunk_acc, chunk_out) in acc_buf.iter().zip(out_buf.iter_mut()) {
        for (row_half, half_acc) in chunk_acc.iter().enumerate() {
            let rbase = row_half * 4;
            for (t, vals) in half_acc.iter().enumerate() {
                for r in 0..4 {
                    chunk_out[rbase + r][t] = vals[r];
                }
            }
        }
    }
    if !out_buf.iter().flatten().flatten().all(|v| v.is_finite()) {
        return None;
    }
    for (dst, src) in outputs.iter_mut().zip(out_buf.iter()) {
        *dst = *src;
    }
    Some(())
}

#[inline]
pub(super) fn q8_0_detected_dot_scaled_8x8_chunks<A: super::Q8ActivationView>(
    detected: super::Q8Dotprod,
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    if detected.i8mm {
        match chunks.len() {
            // SAFETY: `detected.i8mm` was established by `has_i8mm()` and baseline `neon` on AArch64;
            // the safe caller validated row/chunk extents and finite activation scales.
            1 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<1, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            2 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<2, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            3 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<3, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            4 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<4, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            5 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<5, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            6 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<6, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            7 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<7, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            8 => unsafe { q8_0_scaled_8x8_chunks_i8mm::<8, A>(rows, chunks, outputs) },
            _ => None,
        }
    } else if detected.dotprod {
        match chunks.len() {
            // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon` on AArch64;
            // the safe caller validated row/chunk extents and finite activation scales.
            1 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<1, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            2 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<2, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            3 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<3, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            4 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<4, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            5 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<5, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            6 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<6, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            7 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<7, A>(rows, chunks, outputs) },
            // SAFETY: see arm `1` above.
            8 => unsafe { q8_0_scaled_8x8_chunks_dotprod::<8, A>(rows, chunks, outputs) },
            _ => None,
        }
    } else {
        None
    }
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn load_f32x4(values: &[f32; 4]) -> core::arch::aarch64::float32x4_t {
    // SAFETY: `values` is a valid 4-element `f32` array reference and `vld1q_f32` requires no alignment.
    unsafe { core::arch::aarch64::vld1q_f32(values.as_ptr()) }
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn store_u16x4(vec: core::arch::aarch64::uint16x4_t, out: &mut [u16; 4]) {
    // SAFETY: `out` is a valid mutable 4-element `u16` array reference and `vst1_u16` requires no alignment.
    unsafe { core::arch::aarch64::vst1_u16(out.as_mut_ptr(), vec) };
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn store_u16x8(vec: core::arch::aarch64::uint16x8_t, out: &mut [u16; 8]) {
    // SAFETY: `out` is a valid mutable 8-element `u16` array reference and `vst1q_u16` requires no alignment.
    unsafe { core::arch::aarch64::vst1q_u16(out.as_mut_ptr(), vec) };
}

#[cfg(target_feature = "neon")]
#[inline]
pub(super) fn narrow_f32_four(values: [f32; 4]) -> [u16; 4] {
    // SAFETY: compiled only with baseline AArch64 NEON; fixed-array extents cover all accesses.
    unsafe { narrow_f32_four_neon(values) }
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn narrow_f32_four_neon(values: [f32; 4]) -> [u16; 4] {
    use core::arch::aarch64::{
        vandq_u32, vcvt_f16_f32, vdupq_n_u32, vmaxvq_u32, vreinterpret_u16_f16,
        vreinterpretq_u32_f32,
    };
    let raw = load_f32x4(&values);
    let abs_bits = vandq_u32(vreinterpretq_u32_f32(raw), vdupq_n_u32(0x7fff_ffff));
    if vmaxvq_u32(abs_bits) > 0x7f80_0000 {
        return values.map(bonsai_ternary::float_to_half);
    }
    let mut out = [0_u16; 4];
    store_u16x4(vreinterpret_u16_f16(vcvt_f16_f32(raw)), &mut out);
    out
}

#[cfg(target_feature = "neon")]
#[inline]
pub(super) fn narrow_f32_eight(values: &[f32; 8]) -> [u16; 8] {
    // SAFETY: compiled only with baseline AArch64 NEON; fixed-array extents cover all accesses.
    unsafe { narrow_f32_eight_neon(values) }
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn narrow_f32_eight_neon(values: &[f32; 8]) -> [u16; 8] {
    use core::arch::aarch64::{
        vandq_u32, vcvt_f16_f32, vcvt_high_f16_f32, vdupq_n_u32, vmaxq_u32, vmaxvq_u32,
        vreinterpretq_u16_f16, vreinterpretq_u32_f32,
    };
    let (halves, _) = values.as_chunks::<4>();
    let lo = load_f32x4(&halves[0]);
    let hi = load_f32x4(&halves[1]);
    let mask = vdupq_n_u32(0x7fff_ffff);
    let abs_lo = vandq_u32(vreinterpretq_u32_f32(lo), mask);
    let abs_hi = vandq_u32(vreinterpretq_u32_f32(hi), mask);
    if vmaxvq_u32(vmaxq_u32(abs_lo, abs_hi)) > 0x7f80_0000 {
        return values.map(bonsai_ternary::float_to_half);
    }
    let half_lo = vcvt_f16_f32(lo);
    let half = vcvt_high_f16_f32(half_lo, hi);
    let mut out = [0_u16; 8];
    store_u16x8(vreinterpretq_u16_f16(half), &mut out);
    out
}

#[cfg(target_feature = "neon")]
#[inline]
pub(super) fn narrow_f32_slice_checked(src: &[f32], dst: &mut [u16]) -> bool {
    // SAFETY: compiled only with baseline AArch64 NEON; `as_chunks` bounds all array accesses.
    unsafe { narrow_f32_slice_checked_neon(src, dst) }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
fn narrow_f32_slice_checked_neon(src: &[f32], dst: &mut [u16]) -> bool {
    use core::arch::aarch64::{
        vandq_u32, vcvt_f16_f32, vcvt_high_f16_f32, vdupq_n_u32, vmaxq_u32, vmaxvq_u32,
        vreinterpret_u16_f16, vreinterpretq_u16_f16, vreinterpretq_u32_f32,
    };
    const OVERFLOW_BOUND: u32 = 0x477f_f000;
    if src.len() != dst.len() {
        return false;
    }
    let abs_mask = vdupq_n_u32(0x7fff_ffff);
    let (src_chunks, src_tail) = src.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
    for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let (halves, _) = s.as_chunks::<4>();
        let lo = load_f32x4(&halves[0]);
        let hi = load_f32x4(&halves[1]);
        let abs_lo = vandq_u32(vreinterpretq_u32_f32(lo), abs_mask);
        let abs_hi = vandq_u32(vreinterpretq_u32_f32(hi), abs_mask);
        if vmaxvq_u32(vmaxq_u32(abs_lo, abs_hi)) >= OVERFLOW_BOUND {
            return false;
        }
        let half = vcvt_high_f16_f32(vcvt_f16_f32(lo), hi);
        store_u16x8(vreinterpretq_u16_f16(half), d);
    }
    let (src_four, src_rem) = src_tail.as_chunks::<4>();
    let (dst_four, dst_rem) = dst_tail.as_chunks_mut::<4>();
    if let (Some(s), Some(d)) = (src_four.first(), dst_four.first_mut()) {
        let v = load_f32x4(s);
        let abs = vandq_u32(vreinterpretq_u32_f32(v), abs_mask);
        if vmaxvq_u32(abs) >= OVERFLOW_BOUND {
            return false;
        }
        store_u16x4(vreinterpret_u16_f16(vcvt_f16_f32(v)), d);
    }
    for (&value, slot) in src_rem.iter().zip(dst_rem.iter_mut()) {
        let Some(bits) = bonsai_ternary::checked_float_to_half(value) else {
            return false;
        };
        *slot = bits;
    }
    true
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn accum_8lanes_16(
    acc_lo: &mut int32x4_t,
    acc_hi: &mut int32x4_t,
    w_vec: int8x16_t,
    a_vec: int8x16_t,
    scale_i16: i16,
) {
    use core::arch::aarch64::{
        vdupq_n_s16, vget_high_s16, vget_low_s16, vmlal_high_s8, vmlal_s16, vmull_s8,
    };
    let prod0 = vmull_s8(vget_low_s8(w_vec), vget_low_s8(a_vec));
    let sum16 = vmlal_high_s8(prod0, w_vec, a_vec);
    let scale_vec = vdupq_n_s16(scale_i16);
    *acc_lo = vmlal_s16(*acc_lo, vget_low_s16(sum16), vget_low_s16(scale_vec));
    *acc_hi = vmlal_s16(*acc_hi, vget_high_s16(sum16), vget_low_s16(scale_vec));
}

#[cfg(target_feature = "neon")]
#[inline]
pub(super) fn dot_kquant_8lanes_q4_k(
    block: &[u8; 144],
    values: &[i8; 256],
    sums: &[i16; 16],
) -> ([i32; 8], i32) {
    // SAFETY: compiled only with baseline AArch64 NEON; fixed-size array extents guarantee valid bounds.
    unsafe { dot_kquant_8lanes_q4_k_neon(block, values, sums) }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
fn dot_kquant_8lanes_q4_k_neon(
    block: &[u8; 144],
    values: &[i8; 256],
    sums: &[i16; 16],
) -> ([i32; 8], i32) {
    use core::arch::aarch64::{
        vaddq_s16, vdupq_n_s16, vget_high_s16, vget_low_s16, vmlal_high_s8, vmlal_s16, vmull_s8,
    };
    let mut acc_lo = vdupq_n_s32(0);
    let mut acc_hi = vdupq_n_s32(0);
    let mut min_sum = 0_i32;
    let Ok(scales) = <&[u8; 12]>::try_from(&block[4..16]) else {
        return ([0; 8], 0);
    };
    let a_groups = values.as_chunks::<16>().0;
    let mask_0f = vdupq_n_u8(0x0f);
    for chunk in 0..4 {
        let group_lo = chunk * 2;
        let group_hi = group_lo + 1;
        let (sc_lo, min_lo) = super::kquants::unpack_q4_k_scale_min(group_lo, scales);
        let (sc_hi, min_hi) = super::kquants::unpack_q4_k_scale_min(group_hi, scales);
        min_sum +=
            i32::from(min_lo) * (i32::from(sums[2 * group_lo]) + i32::from(sums[2 * group_lo + 1]));
        min_sum +=
            i32::from(min_hi) * (i32::from(sums[2 * group_hi]) + i32::from(sums[2 * group_hi + 1]));

        let qs_off = 16 + chunk * 32;
        let raw0 = load_u8x16(&block[qs_off..qs_off + 16].as_chunks::<16>().0[0]);
        let raw1 = load_u8x16(&block[qs_off + 16..qs_off + 32].as_chunks::<16>().0[0]);

        let lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
        let lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
        let a_lo0 = load_s8x16(&a_groups[chunk * 4]);
        let a_lo1 = load_s8x16(&a_groups[chunk * 4 + 1]);
        let sum_lo0 = vmlal_high_s8(vmull_s8(vget_low_s8(lo0), vget_low_s8(a_lo0)), lo0, a_lo0);
        let sum_lo1 = vmlal_high_s8(vmull_s8(vget_low_s8(lo1), vget_low_s8(a_lo1)), lo1, a_lo1);
        let sum_lo = vaddq_s16(sum_lo0, sum_lo1);
        let sc_lo_vec = vdupq_n_s16(i16::from(sc_lo));
        acc_lo = vmlal_s16(acc_lo, vget_low_s16(sum_lo), vget_low_s16(sc_lo_vec));
        acc_hi = vmlal_s16(acc_hi, vget_high_s16(sum_lo), vget_low_s16(sc_lo_vec));

        let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
        let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
        let a_hi0 = load_s8x16(&a_groups[chunk * 4 + 2]);
        let a_hi1 = load_s8x16(&a_groups[chunk * 4 + 3]);
        let sum_hi0 = vmlal_high_s8(vmull_s8(vget_low_s8(hi0), vget_low_s8(a_hi0)), hi0, a_hi0);
        let sum_hi1 = vmlal_high_s8(vmull_s8(vget_low_s8(hi1), vget_low_s8(a_hi1)), hi1, a_hi1);
        let sum_hi = vaddq_s16(sum_hi0, sum_hi1);
        let sc_hi_vec = vdupq_n_s16(i16::from(sc_hi));
        acc_lo = vmlal_s16(acc_lo, vget_low_s16(sum_hi), vget_low_s16(sc_hi_vec));
        acc_hi = vmlal_s16(acc_hi, vget_high_s16(sum_hi), vget_low_s16(sc_hi_vec));
    }
    let mut lo_out = [0_i32; 4];
    let mut hi_out = [0_i32; 4];
    store_s32x4(acc_lo, &mut lo_out);
    store_s32x4(acc_hi, &mut hi_out);
    (
        [
            lo_out[0], lo_out[1], lo_out[2], lo_out[3], hi_out[0], hi_out[1], hi_out[2], hi_out[3],
        ],
        min_sum,
    )
}

#[cfg(target_feature = "neon")]
#[inline]
pub(super) fn dot_kquant_8lanes_q6_k(block: &[u8; 210], values: &[i8; 256]) -> [i32; 8] {
    // SAFETY: compiled only with baseline AArch64 NEON; fixed-size array extents guarantee valid bounds.
    unsafe { dot_kquant_8lanes_q6_k_neon(block, values) }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
fn dot_kquant_8lanes_q6_k_neon(block: &[u8; 210], values: &[i8; 256]) -> [i32; 8] {
    let mut acc_lo = vdupq_n_s32(0);
    let mut acc_hi = vdupq_n_s32(0);
    let a_groups = values.as_chunks::<16>().0;
    for half_idx in 0..2 {
        for quarter in 0..4 {
            let g_base = half_idx * 8 + quarter * 2;
            let (w0, w1, s0, s1) = unpack_q6_k_32(block, half_idx, quarter);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::as_conversions,
                reason = "s0 originates from a signed i8 Q6_K sub-scale in -128..=127."
            )]
            accum_8lanes_16(
                &mut acc_lo,
                &mut acc_hi,
                w0,
                load_s8x16(&a_groups[g_base]),
                s0 as i16,
            );
            #[expect(
                clippy::cast_possible_truncation,
                clippy::as_conversions,
                reason = "s1 originates from a signed i8 Q6_K sub-scale in -128..=127."
            )]
            accum_8lanes_16(
                &mut acc_lo,
                &mut acc_hi,
                w1,
                load_s8x16(&a_groups[g_base + 1]),
                s1 as i16,
            );
        }
    }
    let mut lo_out = [0_i32; 4];
    let mut hi_out = [0_i32; 4];
    store_s32x4(acc_lo, &mut lo_out);
    store_s32x4(acc_hi, &mut hi_out);
    [
        lo_out[0], lo_out[1], lo_out[2], lo_out[3], hi_out[0], hi_out[1], hi_out[2], hi_out[3],
    ]
}

#[cfg(target_feature = "neon")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_q6_k_32(
    block: &[u8; 210],
    half_idx: usize,
    quarter: usize,
) -> (int8x16_t, int8x16_t, i32, i32) {
    use core::arch::aarch64::{vdupq_n_s8, vorrq_u8, vshlq_n_u8};
    let low_off = half_idx * 64 + (quarter % 2) * 32;
    let high_off = 128 + half_idx * 32;
    let ql0 = load_u8x16(&block[low_off..low_off + 16].as_chunks::<16>().0[0]);
    let ql1 = load_u8x16(&block[low_off + 16..low_off + 32].as_chunks::<16>().0[0]);
    let low0 = if quarter < 2 {
        vandq_u8(ql0, vdupq_n_u8(0x0f))
    } else {
        vshrq_n_u8(ql0, 4)
    };
    let low1 = if quarter < 2 {
        vandq_u8(ql1, vdupq_n_u8(0x0f))
    } else {
        vshrq_n_u8(ql1, 4)
    };
    let qh0 = load_u8x16(&block[high_off..high_off + 16].as_chunks::<16>().0[0]);
    let qh1 = load_u8x16(&block[high_off + 16..high_off + 32].as_chunks::<16>().0[0]);
    let mask_03 = vdupq_n_u8(0x03);
    let hi0 = match quarter {
        0 => vandq_u8(qh0, mask_03),
        1 => vandq_u8(vshrq_n_u8(qh0, 2), mask_03),
        2 => vandq_u8(vshrq_n_u8(qh0, 4), mask_03),
        _ => vandq_u8(vshrq_n_u8(qh0, 6), mask_03),
    };
    let hi1 = match quarter {
        0 => vandq_u8(qh1, mask_03),
        1 => vandq_u8(vshrq_n_u8(qh1, 2), mask_03),
        2 => vandq_u8(vshrq_n_u8(qh1, 4), mask_03),
        _ => vandq_u8(vshrq_n_u8(qh1, 6), mask_03),
    };
    let bias = vdupq_n_s8(32);
    let w0 = vsubq_s8(
        vreinterpretq_s8_u8(vorrq_u8(low0, vshlq_n_u8(hi0, 4))),
        bias,
    );
    let w1 = vsubq_s8(
        vreinterpretq_s8_u8(vorrq_u8(low1, vshlq_n_u8(hi1, 4))),
        bias,
    );
    let s_base = 192 + half_idx * 8 + quarter * 2;
    let s0 = i32::from(block[s_base].cast_signed());
    let s1 = i32::from(block[s_base + 1].cast_signed());
    (w0, w1, s0, s1)
}

#[cfg(target_feature = "neon")]
pub(super) fn quantize_row_q8_0(input: &[f32], out: &mut [super::kquants::Q8_0ActBlock]) {
    // SAFETY: compiled only with baseline AArch64 NEON.
    unsafe { quantize_row_q8_0_neon(input, out) }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
fn quantize_row_q8_0_neon(input: &[f32], out: &mut [super::kquants::Q8_0ActBlock]) {
    use core::arch::aarch64::{
        vabsq_f32, vcombine_s16, vcvtnq_s32_f32, vdupq_n_f32, vdupq_n_s8, vmaxq_f32, vmaxq_s8,
        vmaxvq_f32, vmulq_f32, vqmovn_s16, vqmovn_s32,
    };
    let (chunks, _) = input.as_chunks::<32>();
    for (src, block) in chunks.iter().zip(out.iter_mut()) {
        let quads = src.as_chunks::<4>().0;
        let max_v0 = vmaxq_f32(
            vmaxq_f32(
                vabsq_f32(load_f32x4(&quads[0])),
                vabsq_f32(load_f32x4(&quads[1])),
            ),
            vmaxq_f32(
                vabsq_f32(load_f32x4(&quads[2])),
                vabsq_f32(load_f32x4(&quads[3])),
            ),
        );
        let max_v1 = vmaxq_f32(
            vmaxq_f32(
                vabsq_f32(load_f32x4(&quads[4])),
                vabsq_f32(load_f32x4(&quads[5])),
            ),
            vmaxq_f32(
                vabsq_f32(load_f32x4(&quads[6])),
                vabsq_f32(load_f32x4(&quads[7])),
            ),
        );
        let amax = vmaxvq_f32(vmaxq_f32(max_v0, max_v1));
        if amax == 0.0 || !amax.is_finite() {
            block.d = 0.0;
            block.qs = [0; 32];
            continue;
        }
        let d_val = amax / 127.0_f32;
        let id_v = vdupq_n_f32(127.0_f32 / amax);
        let min_q = vdupq_n_s8(-127);
        let (out_halves, _) = block.qs.as_chunks_mut::<16>();
        for (half_idx, out_half) in out_halves.iter_mut().enumerate() {
            let base = half_idx * 4;
            let q0 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base]), id_v));
            let q1 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base + 1]), id_v));
            let q2 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base + 2]), id_v));
            let q3 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base + 3]), id_v));
            let i16_01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let i16_23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let packed = vmaxq_s8(vcombine_s8(vqmovn_s16(i16_01), vqmovn_s16(i16_23)), min_q);
            store_s8x16(packed, out_half);
        }
        block.d = d_val;
    }
}

#[cfg(target_feature = "neon")]
pub(super) fn quantize_row_q8_k(input: &[f32], out: &mut [super::kquants::Q8_KActBlock]) {
    // SAFETY: compiled only with baseline AArch64 NEON.
    unsafe { quantize_row_q8_k_neon(input, out) }
}

#[cfg(target_feature = "neon")]
#[target_feature(enable = "neon")]
fn quantize_row_q8_k_neon(input: &[f32], out: &mut [super::kquants::Q8_KActBlock]) {
    use core::arch::aarch64::{
        vabsq_f32, vaddvq_s16, vcombine_s16, vcvtnq_s32_f32, vdupq_n_f32, vdupq_n_s8, vmaxq_f32,
        vmaxq_s8, vmaxvq_f32, vmulq_f32, vqmovn_s16, vqmovn_s32,
    };
    let (chunks, _) = input.as_chunks::<256>();
    for (src, block) in chunks.iter().zip(out.iter_mut()) {
        let quads = src.as_chunks::<4>().0;
        let mut max_v0 = vdupq_n_f32(0.0);
        let mut max_v1 = vdupq_n_f32(0.0);
        for pair in quads.as_chunks::<2>().0 {
            max_v0 = vmaxq_f32(max_v0, vabsq_f32(load_f32x4(&pair[0])));
            max_v1 = vmaxq_f32(max_v1, vabsq_f32(load_f32x4(&pair[1])));
        }
        let amax = vmaxvq_f32(vmaxq_f32(max_v0, max_v1));
        if amax == 0.0 || !amax.is_finite() {
            block.d = 0.0;
            block.qs = [0; 256];
            block.bsums = [0; 16];
            continue;
        }
        let d_val = amax / 127.0_f32;
        let id_v = vdupq_n_f32(127.0_f32 / amax);
        let min_q = vdupq_n_s8(-127);
        let qs_groups = block.qs.as_chunks_mut::<16>().0;
        for (group_idx, (q_out, bsum_slot)) in
            qs_groups.iter_mut().zip(block.bsums.iter_mut()).enumerate()
        {
            let base = group_idx * 4;
            let q0 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base]), id_v));
            let q1 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base + 1]), id_v));
            let q2 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base + 2]), id_v));
            let q3 = vcvtnq_s32_f32(vmulq_f32(load_f32x4(&quads[base + 3]), id_v));
            let i16_01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let i16_23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let packed = vmaxq_s8(vcombine_s8(vqmovn_s16(i16_01), vqmovn_s16(i16_23)), min_q);
            store_s8x16(packed, q_out);
            *bsum_slot = vaddvq_s16(vpaddlq_s8(packed));
        }
        block.d = d_val;
    }
}

pub(super) fn quant_dot_q8_0_row(
    w_row: &[u8],
    act: &[super::kquants::Q8_0ActBlock],
) -> Option<f32> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { quant_dot_q8_0_row_dotprod(w_row, act) })
}

#[target_feature(enable = "neon,dotprod")]
fn quant_dot_q8_0_row_dotprod(w_row: &[u8], act: &[super::kquants::Q8_0ActBlock]) -> f32 {
    let mut sum = 0.0_f32;
    for (wb, ab) in w_row.as_chunks::<34>().0.iter().zip(act.iter()) {
        let w_d = super::kquants::f16_bits_to_f32([wb[0], wb[1]]);
        let a_halves = ab.qs.as_chunks::<16>().0;
        let q0 = vreinterpretq_s8_u8(load_u8x16(&wb[2..18].as_chunks::<16>().0[0]));
        let q1 = vreinterpretq_s8_u8(load_u8x16(&wb[18..34].as_chunks::<16>().0[0]));
        let dot = vaddvq_s32(sdot32_vec(
            q0,
            q1,
            load_s8x16(&a_halves[0]),
            load_s8x16(&a_halves[1]),
        ));
        #[expect(
            clippy::suboptimal_flops,
            reason = "Matches non-FMA Q8_0 accumulation semantics."
        )]
        {
            sum += w_d * (ab.d * super::kquants::i32_to_f32(dot));
        }
    }
    sum
}

pub(super) fn quant_dot_q8_0_4rows(
    rows: [&[u8]; 4],
    act: &[super::kquants::Q8_0ActBlock],
) -> Option<[f32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { quant_dot_q8_0_4rows_dotprod(rows, act) })
}

#[target_feature(enable = "neon,dotprod")]
fn quant_dot_q8_0_4rows_dotprod(
    rows: [&[u8]; 4],
    act: &[super::kquants::Q8_0ActBlock],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let r0 = rows[0].as_chunks::<34>().0;
    let r1 = rows[1].as_chunks::<34>().0;
    let r2 = rows[2].as_chunks::<34>().0;
    let r3 = rows[3].as_chunks::<34>().0;
    for (idx, ab) in act.iter().enumerate() {
        let a_halves = ab.qs.as_chunks::<16>().0;
        let a0 = load_s8x16(&a_halves[0]);
        let a1 = load_s8x16(&a_halves[1]);
        let blocks = [&r0[idx], &r1[idx], &r2[idx], &r3[idx]];
        let d_bits: [u16; 4] = blocks.map(|b| u16::from_le_bytes([b[0], b[1]]));
        let d_vals = super::widen_f16_four(&d_bits);
        for row_idx in 0..4 {
            let blk = blocks[row_idx];
            let q0 = vreinterpretq_s8_u8(load_u8x16(&blk[2..18].as_chunks::<16>().0[0]));
            let q1 = vreinterpretq_s8_u8(load_u8x16(&blk[18..34].as_chunks::<16>().0[0]));
            let dot = vaddvq_s32(sdot32_vec(q0, q1, a0, a1));
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA Q8_0 accumulation semantics."
            )]
            {
                acc[row_idx] += d_vals[row_idx] * (ab.d * super::kquants::i32_to_f32(dot));
            }
        }
    }
    acc
}

pub(super) fn quant_gemm_q8_0_4x2(
    rows: [&[u8]; 4],
    act0: &[super::kquants::Q8_0ActBlock],
    act1: &[super::kquants::Q8_0ActBlock],
) -> Option<[[f32; 2]; 4]> {
    if !has_i8mm() {
        return None;
    }
    // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm`, `dotprod`, and baseline `neon`.
    Some(unsafe { quant_gemm_q8_0_4x2_i8mm(rows, act0, act1) })
}

#[target_feature(enable = "neon,i8mm")]
fn quant_gemm_q8_0_4x2_i8mm(
    rows: [&[u8]; 4],
    act0: &[super::kquants::Q8_0ActBlock],
    act1: &[super::kquants::Q8_0ActBlock],
) -> [[f32; 2]; 4] {
    let mut acc = [[0.0_f32; 2]; 4];
    let r0 = rows[0].as_chunks::<34>().0;
    let r1 = rows[1].as_chunks::<34>().0;
    let r2 = rows[2].as_chunks::<34>().0;
    let r3 = rows[3].as_chunks::<34>().0;
    for (idx, (ab0, ab1)) in act0.iter().zip(act1.iter()).enumerate() {
        let blocks = [&r0[idx], &r1[idx], &r2[idx], &r3[idx]];
        let w_quants = blocks.map(|b| &b[2..34].as_chunks::<32>().0[0]);
        let tile = smmla_q8_0_4x2_i8mm(w_quants, [&ab0.qs, &ab1.qs]);
        let d_bits: [u16; 4] = blocks.map(|b| u16::from_le_bytes([b[0], b[1]]));
        let d_vals = super::widen_f16_four(&d_bits);
        for row_idx in 0..4 {
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA Q8_0 accumulation semantics."
            )]
            {
                acc[row_idx][0] +=
                    d_vals[row_idx] * (ab0.d * super::kquants::i32_to_f32(tile[row_idx][0]));
                acc[row_idx][1] +=
                    d_vals[row_idx] * (ab1.d * super::kquants::i32_to_f32(tile[row_idx][1]));
            }
        }
    }
    acc
}

pub(super) fn quant_dot_q4_k_row(
    w_row: &[u8],
    act: &[super::kquants::Q8_KActBlock],
) -> Option<f32> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { quant_dot_q4_k_row_dotprod(w_row, act) })
}

#[target_feature(enable = "neon,dotprod")]
fn quant_dot_q4_k_row_dotprod(w_row: &[u8], act: &[super::kquants::Q8_KActBlock]) -> f32 {
    let mut acc = 0.0_f64;
    let mask_0f = vdupq_n_u8(0x0f);
    for (block, ab) in w_row.as_chunks::<144>().0.iter().zip(act.iter()) {
        let scales = &block[4..16];
        let a_groups = ab.qs.as_chunks::<16>().0;
        let mut mint = 0_i32;
        let mut sumi = 0_i32;
        let d_act = f64::from(ab.d);
        let [d_w_f, dmin_w_f, _, _] = super::widen_f16_four(&[
            u16::from_le_bytes([block[0], block[1]]),
            u16::from_le_bytes([block[2], block[3]]),
            0,
            0,
        ]);
        let d_w = f64::from(d_w_f);
        let dmin_w = f64::from(dmin_w_f);
        let mut sc_arr = [0_i32; 8];
        for (group, sc_slot) in sc_arr.iter_mut().enumerate() {
            let (sc_val, min_val) = super::kquants::unpack_q4_k_scale_min(group, scales);
            *sc_slot = i32::from(sc_val);
            let b_pair = i32::from(ab.bsums[2 * group]) + i32::from(ab.bsums[2 * group + 1]);
            mint += i32::from(min_val) * b_pair;
        }
        for chunk in 0..4 {
            let qs_off = 16 + chunk * 32;
            let raw0 = load_u8x16(&block[qs_off..qs_off + 16].as_chunks::<16>().0[0]);
            let raw1 = load_u8x16(&block[qs_off + 16..qs_off + 32].as_chunks::<16>().0[0]);
            let lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
            let d_lo = vaddvq_s32(sdot32_vec(
                lo0,
                lo1,
                load_s8x16(&a_groups[chunk * 4]),
                load_s8x16(&a_groups[chunk * 4 + 1]),
            ));
            let d_hi = vaddvq_s32(sdot32_vec(
                hi0,
                hi1,
                load_s8x16(&a_groups[chunk * 4 + 2]),
                load_s8x16(&a_groups[chunk * 4 + 3]),
            ));
            sumi += d_lo * sc_arr[chunk * 2] + d_hi * sc_arr[chunk * 2 + 1];
        }
        #[expect(
            clippy::suboptimal_flops,
            reason = "Matches non-FMA Q4_K block accumulation order."
        )]
        {
            acc += (d_w * d_act) * f64::from(sumi) - (dmin_w * d_act) * f64::from(mint);
        }
    }
    super::kquants::f64_to_f32(acc)
}

pub(super) fn quant_dot_q4_k_4rows(
    rows: [&[u8]; 4],
    act: &[super::kquants::Q8_KActBlock],
) -> Option<[f32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { quant_dot_q4_k_4rows_dotprod(rows, act) })
}

#[target_feature(enable = "neon,dotprod")]
fn quant_dot_q4_k_4rows_dotprod(
    rows: [&[u8]; 4],
    act: &[super::kquants::Q8_KActBlock],
) -> [f32; 4] {
    let mut acc = [0.0_f64; 4];
    let r0 = rows[0].as_chunks::<144>().0;
    let r1 = rows[1].as_chunks::<144>().0;
    let r2 = rows[2].as_chunks::<144>().0;
    let r3 = rows[3].as_chunks::<144>().0;
    let mask_0f = vdupq_n_u8(0x0f);
    for (idx, ab) in act.iter().enumerate() {
        let blocks = [&r0[idx], &r1[idx], &r2[idx], &r3[idx]];
        let a_groups = ab.qs.as_chunks::<16>().0;
        let bsum_pairs: [i32; 8] =
            std::array::from_fn(|g| i32::from(ab.bsums[2 * g]) + i32::from(ab.bsums[2 * g + 1]));
        let d_act = f64::from(ab.d);
        let d_f16: [u16; 8] = [
            u16::from_le_bytes([blocks[0][0], blocks[0][1]]),
            u16::from_le_bytes([blocks[1][0], blocks[1][1]]),
            u16::from_le_bytes([blocks[2][0], blocks[2][1]]),
            u16::from_le_bytes([blocks[3][0], blocks[3][1]]),
            u16::from_le_bytes([blocks[0][2], blocks[0][3]]),
            u16::from_le_bytes([blocks[1][2], blocks[1][3]]),
            u16::from_le_bytes([blocks[2][2], blocks[2][3]]),
            u16::from_le_bytes([blocks[3][2], blocks[3][3]]),
        ];
        let [d_weights, dmin_weights] = super::widen_f16_eight(&d_f16);
        let scales = blocks.map(|b| {
            let mut sc_arr = [0_i32; 8];
            let mut min_arr = [0_i32; 8];
            let raw_sc = &b[4..16];
            for g in 0..8 {
                let (sc_v, m_v) = super::kquants::unpack_q4_k_scale_min(g, raw_sc);
                sc_arr[g] = i32::from(sc_v);
                min_arr[g] = i32::from(m_v);
            }
            (sc_arr, min_arr)
        });
        let mut mint = [0_i32; 4];
        for r in 0..4 {
            let mut m_sum = 0_i32;
            for g in 0..8 {
                m_sum += scales[r].1[g] * bsum_pairs[g];
            }
            mint[r] = m_sum;
        }
        let mut sumi = [0_i32; 4];
        for chunk in 0..4 {
            let a_lo0 = load_s8x16(&a_groups[chunk * 4]);
            let a_lo1 = load_s8x16(&a_groups[chunk * 4 + 1]);
            let a_hi0 = load_s8x16(&a_groups[chunk * 4 + 2]);
            let a_hi1 = load_s8x16(&a_groups[chunk * 4 + 3]);
            let qs_off = 16 + chunk * 32;
            for r in 0..4 {
                let raw0 = load_u8x16(&blocks[r][qs_off..qs_off + 16].as_chunks::<16>().0[0]);
                let raw1 = load_u8x16(&blocks[r][qs_off + 16..qs_off + 32].as_chunks::<16>().0[0]);
                let lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                let dot_lo = vaddvq_s32(sdot32_vec(lo0, lo1, a_lo0, a_lo1));
                let dot_hi = vaddvq_s32(sdot32_vec(hi0, hi1, a_hi0, a_hi1));
                sumi[r] += dot_lo * scales[r].0[chunk * 2] + dot_hi * scales[r].0[chunk * 2 + 1];
            }
        }
        for r in 0..4 {
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA Q4_K block accumulation order."
            )]
            {
                acc[r] += (f64::from(d_weights[r]) * d_act) * f64::from(sumi[r])
                    - (f64::from(dmin_weights[r]) * d_act) * f64::from(mint[r]);
            }
        }
    }
    acc.map(super::kquants::f64_to_f32)
}

pub(super) fn quant_gemm_q4_k_4x2(
    rows: [&[u8]; 4],
    act0: &[super::kquants::Q8_KActBlock],
    act1: &[super::kquants::Q8_KActBlock],
) -> Option<[[f32; 2]; 4]> {
    if !has_i8mm() {
        return None;
    }
    // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm`, `dotprod`, and baseline `neon`.
    Some(unsafe { quant_gemm_q4_k_4x2_i8mm(rows, act0, act1) })
}

#[expect(
    clippy::too_many_lines,
    reason = "Unrolls two-token SMMLA accumulators for four Q4_K weight rows in registers."
)]
#[target_feature(enable = "neon,i8mm")]
fn quant_gemm_q4_k_4x2_i8mm(
    rows: [&[u8]; 4],
    act0: &[super::kquants::Q8_KActBlock],
    act1: &[super::kquants::Q8_KActBlock],
) -> [[f32; 2]; 4] {
    use core::arch::aarch64::vmulq_s32;
    let mut acc = [[0.0_f64; 2]; 4];
    let r0 = rows[0].as_chunks::<144>().0;
    let r1 = rows[1].as_chunks::<144>().0;
    let r2 = rows[2].as_chunks::<144>().0;
    let r3 = rows[3].as_chunks::<144>().0;
    let mask_0f = vdupq_n_u8(0x0f);
    for (idx, (ab0, ab1)) in act0.iter().zip(act1.iter()).enumerate() {
        let blocks = [&r0[idx], &r1[idx], &r2[idx], &r3[idx]];
        let a0_g = ab0.qs.as_chunks::<16>().0;
        let a1_g = ab1.qs.as_chunks::<16>().0;
        let bsum0: [i32; 8] =
            std::array::from_fn(|g| i32::from(ab0.bsums[2 * g]) + i32::from(ab0.bsums[2 * g + 1]));
        let bsum1: [i32; 8] =
            std::array::from_fn(|g| i32::from(ab1.bsums[2 * g]) + i32::from(ab1.bsums[2 * g + 1]));
        let d_act0 = f64::from(ab0.d);
        let d_act1 = f64::from(ab1.d);
        let d_f16: [u16; 8] = [
            u16::from_le_bytes([blocks[0][0], blocks[0][1]]),
            u16::from_le_bytes([blocks[1][0], blocks[1][1]]),
            u16::from_le_bytes([blocks[2][0], blocks[2][1]]),
            u16::from_le_bytes([blocks[3][0], blocks[3][1]]),
            u16::from_le_bytes([blocks[0][2], blocks[0][3]]),
            u16::from_le_bytes([blocks[1][2], blocks[1][3]]),
            u16::from_le_bytes([blocks[2][2], blocks[2][3]]),
            u16::from_le_bytes([blocks[3][2], blocks[3][3]]),
        ];
        let [d_weights, dmin_weights] = super::widen_f16_eight(&d_f16);
        let scales = blocks.map(|b| {
            let mut sc_arr = [0_i32; 8];
            let mut min_arr = [0_i32; 8];
            let raw_sc = &b[4..16];
            for g in 0..8 {
                let (sc_v, m_v) = super::kquants::unpack_q4_k_scale_min(g, raw_sc);
                sc_arr[g] = i32::from(sc_v);
                min_arr[g] = i32::from(m_v);
            }
            (sc_arr, min_arr)
        });
        let mut mint = [[0_i32; 2]; 4];
        for r in 0..4 {
            let mut m0 = 0_i32;
            let mut m1 = 0_i32;
            for g in 0..8 {
                m0 += scales[r].1[g] * bsum0[g];
                m1 += scales[r].1[g] * bsum1[g];
            }
            mint[r] = [m0, m1];
        }
        let mut sum01 = vdupq_n_s32(0);
        let mut sum23 = vdupq_n_s32(0);
        for chunk in 0..4 {
            let qs_off = 16 + chunk * 32;
            let mut lo01 = vdupq_n_s32(0);
            let mut lo23 = vdupq_n_s32(0);
            let mut hi01 = vdupq_n_s32(0);
            let mut hi23 = vdupq_n_s32(0);
            for sub in 0..2 {
                let a0_lo = load_s8x16(&a0_g[chunk * 4 + sub]);
                let a1_lo = load_s8x16(&a1_g[chunk * 4 + sub]);
                let a_lo_0 = vcombine_s8(vget_low_s8(a0_lo), vget_low_s8(a1_lo));
                let a_lo_1 = vcombine_s8(vget_high_s8(a0_lo), vget_high_s8(a1_lo));

                let a0_hi = load_s8x16(&a0_g[chunk * 4 + 2 + sub]);
                let a1_hi = load_s8x16(&a1_g[chunk * 4 + 2 + sub]);
                let a_hi_0 = vcombine_s8(vget_low_s8(a0_hi), vget_low_s8(a1_hi));
                let a_hi_1 = vcombine_s8(vget_high_s8(a0_hi), vget_high_s8(a1_hi));

                let off = qs_off + sub * 16;
                let r0_raw = load_u8x16(&blocks[0][off..off + 16].as_chunks::<16>().0[0]);
                let r1_raw = load_u8x16(&blocks[1][off..off + 16].as_chunks::<16>().0[0]);
                let r2_raw = load_u8x16(&blocks[2][off..off + 16].as_chunks::<16>().0[0]);
                let r3_raw = load_u8x16(&blocks[3][off..off + 16].as_chunks::<16>().0[0]);

                let l0 = vreinterpretq_s8_u8(vandq_u8(r0_raw, mask_0f));
                let l1 = vreinterpretq_s8_u8(vandq_u8(r1_raw, mask_0f));
                let l2 = vreinterpretq_s8_u8(vandq_u8(r2_raw, mask_0f));
                let l3 = vreinterpretq_s8_u8(vandq_u8(r3_raw, mask_0f));
                lo01 = smmla_s32(lo01, vcombine_s8(vget_low_s8(l0), vget_low_s8(l1)), a_lo_0);
                lo01 = smmla_s32(
                    lo01,
                    vcombine_s8(vget_high_s8(l0), vget_high_s8(l1)),
                    a_lo_1,
                );
                lo23 = smmla_s32(lo23, vcombine_s8(vget_low_s8(l2), vget_low_s8(l3)), a_lo_0);
                lo23 = smmla_s32(
                    lo23,
                    vcombine_s8(vget_high_s8(l2), vget_high_s8(l3)),
                    a_lo_1,
                );

                let h0 = vreinterpretq_s8_u8(vshrq_n_u8(r0_raw, 4));
                let h1 = vreinterpretq_s8_u8(vshrq_n_u8(r1_raw, 4));
                let h2 = vreinterpretq_s8_u8(vshrq_n_u8(r2_raw, 4));
                let h3 = vreinterpretq_s8_u8(vshrq_n_u8(r3_raw, 4));
                hi01 = smmla_s32(hi01, vcombine_s8(vget_low_s8(h0), vget_low_s8(h1)), a_hi_0);
                hi01 = smmla_s32(
                    hi01,
                    vcombine_s8(vget_high_s8(h0), vget_high_s8(h1)),
                    a_hi_1,
                );
                hi23 = smmla_s32(hi23, vcombine_s8(vget_low_s8(h2), vget_low_s8(h3)), a_hi_0);
                hi23 = smmla_s32(
                    hi23,
                    vcombine_s8(vget_high_s8(h2), vget_high_s8(h3)),
                    a_hi_1,
                );
            }
            let g_lo = chunk * 2;
            let g_hi = chunk * 2 + 1;
            let sc_lo01 = load_s32x4(&[
                scales[0].0[g_lo],
                scales[0].0[g_lo],
                scales[1].0[g_lo],
                scales[1].0[g_lo],
            ]);
            let sc_hi01 = load_s32x4(&[
                scales[0].0[g_hi],
                scales[0].0[g_hi],
                scales[1].0[g_hi],
                scales[1].0[g_hi],
            ]);
            let sc_lo23 = load_s32x4(&[
                scales[2].0[g_lo],
                scales[2].0[g_lo],
                scales[3].0[g_lo],
                scales[3].0[g_lo],
            ]);
            let sc_hi23 = load_s32x4(&[
                scales[2].0[g_hi],
                scales[2].0[g_hi],
                scales[3].0[g_hi],
                scales[3].0[g_hi],
            ]);
            sum01 = vaddq_s32(sum01, vmulq_s32(lo01, sc_lo01));
            sum01 = vaddq_s32(sum01, vmulq_s32(hi01, sc_hi01));
            sum23 = vaddq_s32(sum23, vmulq_s32(lo23, sc_lo23));
            sum23 = vaddq_s32(sum23, vmulq_s32(hi23, sc_hi23));
        }
        let mut f01 = [0_i32; 4];
        let mut f23 = [0_i32; 4];
        store_s32x4(sum01, &mut f01);
        store_s32x4(sum23, &mut f23);
        let sums = [
            [f01[0], f01[1]],
            [f01[2], f01[3]],
            [f23[0], f23[1]],
            [f23[2], f23[3]],
        ];
        for r in 0..4 {
            let dw = f64::from(d_weights[r]);
            let dm = f64::from(dmin_weights[r]);
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA Q4_K block accumulation order."
            )]
            {
                acc[r][0] +=
                    (dw * d_act0) * f64::from(sums[r][0]) - (dm * d_act0) * f64::from(mint[r][0]);
                acc[r][1] +=
                    (dw * d_act1) * f64::from(sums[r][1]) - (dm * d_act1) * f64::from(mint[r][1]);
            }
        }
    }
    acc.map(|pair| pair.map(super::kquants::f64_to_f32))
}

pub(super) fn quant_dot_q4_k_repacked8(
    strip: &[u8],
    act: &[super::kquants::Q8_KActBlock],
) -> Option<[f32; 8]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { quant_dot_q4_k_repacked8_dotprod(strip, act) })
}

#[target_feature(enable = "neon,dotprod")]
fn quant_dot_q4_k_repacked8_dotprod(
    strip: &[u8],
    act: &[super::kquants::Q8_KActBlock],
) -> [f32; 8] {
    let mut acc = [0.0_f64; 8];
    let mask_0f = vdupq_n_u8(0x0f);
    for (block, ab) in strip.as_chunks::<1184>().0.iter().zip(act.iter()) {
        let a_groups = ab.qs.as_chunks::<16>().0;
        let bsum_pairs: [i32; 8] =
            std::array::from_fn(|g| i32::from(ab.bsums[2 * g]) + i32::from(ab.bsums[2 * g + 1]));
        let d_act = f64::from(ab.d);
        let d_f16: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[r * 2], block[r * 2 + 1]]));
        let dmin_f16: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[16 + r * 2], block[16 + r * 2 + 1]]));
        let sc_bytes = &block[32..96];
        let m_bytes = &block[96..160];
        let mut mint = [0_i32; 8];
        for g in 0..8 {
            let b_pair = bsum_pairs[g];
            let m_row = &m_bytes[g * 8..(g + 1) * 8];
            for r in 0..8 {
                mint[r] += i32::from(m_row[r]) * b_pair;
            }
        }
        let mut sumi = [0_i32; 8];
        for chunk in 0..4 {
            let a_lo0 = load_s8x16(&a_groups[chunk * 4]);
            let a_lo1 = load_s8x16(&a_groups[chunk * 4 + 1]);
            let a_hi0 = load_s8x16(&a_groups[chunk * 4 + 2]);
            let a_hi1 = load_s8x16(&a_groups[chunk * 4 + 3]);
            let qs_base = 160 + chunk * 256;
            let sc_lo = &sc_bytes[(chunk * 2) * 8..(chunk * 2 + 1) * 8];
            let sc_hi = &sc_bytes[(chunk * 2 + 1) * 8..(chunk * 2 + 2) * 8];
            for r in 0..8 {
                let row_qs = qs_base + r * 32;
                let raw0 = load_u8x16(&block[row_qs..row_qs + 16].as_chunks::<16>().0[0]);
                let raw1 = load_u8x16(&block[row_qs + 16..row_qs + 32].as_chunks::<16>().0[0]);
                let lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                let d_lo = vaddvq_s32(sdot32_vec(lo0, lo1, a_lo0, a_lo1));
                let d_hi = vaddvq_s32(sdot32_vec(hi0, hi1, a_hi0, a_hi1));
                sumi[r] += d_lo * i32::from(sc_lo[r]) + d_hi * i32::from(sc_hi[r]);
            }
        }
        let d_w = super::widen_f16_eight(&d_f16);
        let dmin_w = super::widen_f16_eight(&dmin_f16);
        for r in 0..8 {
            let dw = f64::from(d_w[r / 4][r % 4]) * d_act;
            let dm = f64::from(dmin_w[r / 4][r % 4]) * d_act;
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA repacked Q4_K block accumulation order."
            )]
            {
                acc[r] += dw * f64::from(sumi[r]) - dm * f64::from(mint[r]);
            }
        }
    }
    acc.map(super::kquants::f64_to_f32)
}

pub(super) fn quant_gemm_q4_k_repacked8_8x2(
    strip: &[u8],
    act0: &[super::kquants::Q8_KActBlock],
    act1: &[super::kquants::Q8_KActBlock],
) -> Option<[[f32; 2]; 8]> {
    if !has_i8mm() {
        return None;
    }
    // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm`, `dotprod`, and baseline `neon`.
    Some(unsafe { quant_gemm_q4_k_repacked8_8x2_i8mm(strip, act0, act1) })
}

#[expect(
    clippy::too_many_lines,
    reason = "Unrolls two-token SMMLA accumulators for an 8-row repacked strip in registers."
)]
#[target_feature(enable = "neon,i8mm")]
fn quant_gemm_q4_k_repacked8_8x2_i8mm(
    strip: &[u8],
    act0: &[super::kquants::Q8_KActBlock],
    act1: &[super::kquants::Q8_KActBlock],
) -> [[f32; 2]; 8] {
    use core::arch::aarch64::vmulq_s32;
    let mut acc = [[0.0_f64; 2]; 8];
    let mask_0f = vdupq_n_u8(0x0f);
    for (block, (ab0, ab1)) in strip
        .as_chunks::<1184>()
        .0
        .iter()
        .zip(act0.iter().zip(act1.iter()))
    {
        let a0_g = ab0.qs.as_chunks::<16>().0;
        let a1_g = ab1.qs.as_chunks::<16>().0;
        let bsum0: [i32; 8] =
            std::array::from_fn(|g| i32::from(ab0.bsums[2 * g]) + i32::from(ab0.bsums[2 * g + 1]));
        let bsum1: [i32; 8] =
            std::array::from_fn(|g| i32::from(ab1.bsums[2 * g]) + i32::from(ab1.bsums[2 * g + 1]));
        let d_act0 = f64::from(ab0.d);
        let d_act1 = f64::from(ab1.d);
        let d_f16: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[r * 2], block[r * 2 + 1]]));
        let dmin_f16: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[16 + r * 2], block[16 + r * 2 + 1]]));
        let sc_bytes = &block[32..96];
        let m_bytes = &block[96..160];
        let mut mint = [[0_i32; 2]; 8];
        for g in 0..8 {
            let b0 = bsum0[g];
            let b1 = bsum1[g];
            let m_row = &m_bytes[g * 8..(g + 1) * 8];
            for r in 0..8 {
                let m_val = i32::from(m_row[r]);
                mint[r][0] += m_val * b0;
                mint[r][1] += m_val * b1;
            }
        }
        let mut sum_pairs = [vdupq_n_s32(0); 4];
        for chunk in 0..4 {
            let mut lo_acc = [vdupq_n_s32(0); 4];
            let mut hi_acc = [vdupq_n_s32(0); 4];
            let qs_base = 160 + chunk * 256;
            for sub in 0..2 {
                let a0_lo = load_s8x16(&a0_g[chunk * 4 + sub]);
                let a1_lo = load_s8x16(&a1_g[chunk * 4 + sub]);
                let a_lo_0 = vcombine_s8(vget_low_s8(a0_lo), vget_low_s8(a1_lo));
                let a_lo_1 = vcombine_s8(vget_high_s8(a0_lo), vget_high_s8(a1_lo));

                let a0_hi = load_s8x16(&a0_g[chunk * 4 + 2 + sub]);
                let a1_hi = load_s8x16(&a1_g[chunk * 4 + 2 + sub]);
                let a_hi_0 = vcombine_s8(vget_low_s8(a0_hi), vget_low_s8(a1_hi));
                let a_hi_1 = vcombine_s8(vget_high_s8(a0_hi), vget_high_s8(a1_hi));

                for pair in 0..4 {
                    let o0 = qs_base + (pair * 2) * 32 + sub * 16;
                    let o1 = qs_base + (pair * 2 + 1) * 32 + sub * 16;
                    let raw0 = load_u8x16(&block[o0..o0 + 16].as_chunks::<16>().0[0]);
                    let raw1 = load_u8x16(&block[o1..o1 + 16].as_chunks::<16>().0[0]);
                    let l0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
                    let l1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
                    lo_acc[pair] = smmla_s32(
                        lo_acc[pair],
                        vcombine_s8(vget_low_s8(l0), vget_low_s8(l1)),
                        a_lo_0,
                    );
                    lo_acc[pair] = smmla_s32(
                        lo_acc[pair],
                        vcombine_s8(vget_high_s8(l0), vget_high_s8(l1)),
                        a_lo_1,
                    );

                    let h0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                    let h1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                    hi_acc[pair] = smmla_s32(
                        hi_acc[pair],
                        vcombine_s8(vget_low_s8(h0), vget_low_s8(h1)),
                        a_hi_0,
                    );
                    hi_acc[pair] = smmla_s32(
                        hi_acc[pair],
                        vcombine_s8(vget_high_s8(h0), vget_high_s8(h1)),
                        a_hi_1,
                    );
                }
            }
            let sc_lo = &sc_bytes[(chunk * 2) * 8..(chunk * 2 + 1) * 8];
            let sc_hi = &sc_bytes[(chunk * 2 + 1) * 8..(chunk * 2 + 2) * 8];
            for pair in 0..4 {
                let s0 = i32::from(sc_lo[pair * 2]);
                let s1 = i32::from(sc_lo[pair * 2 + 1]);
                let h0 = i32::from(sc_hi[pair * 2]);
                let h1 = i32::from(sc_hi[pair * 2 + 1]);
                let vec_scale_low = load_s32x4(&[s0, s0, s1, s1]);
                let vec_scale_high = load_s32x4(&[h0, h0, h1, h1]);
                sum_pairs[pair] =
                    vaddq_s32(sum_pairs[pair], vmulq_s32(lo_acc[pair], vec_scale_low));
                sum_pairs[pair] =
                    vaddq_s32(sum_pairs[pair], vmulq_s32(hi_acc[pair], vec_scale_high));
            }
        }
        let d_w = super::widen_f16_eight(&d_f16);
        let dmin_w = super::widen_f16_eight(&dmin_f16);
        for (pair, &pair_vec) in sum_pairs.iter().enumerate() {
            let mut vals = [0_i32; 4];
            store_s32x4(pair_vec, &mut vals);
            let r0 = pair * 2;
            let r1 = pair * 2 + 1;
            let dw0 = f64::from(d_w[r0 / 4][r0 % 4]);
            let dm0 = f64::from(dmin_w[r0 / 4][r0 % 4]);
            let dw1 = f64::from(d_w[r1 / 4][r1 % 4]);
            let dm1 = f64::from(dmin_w[r1 / 4][r1 % 4]);
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA repacked Q4_K block accumulation order."
            )]
            {
                acc[r0][0] +=
                    (dw0 * d_act0) * f64::from(vals[0]) - (dm0 * d_act0) * f64::from(mint[r0][0]);
                acc[r0][1] +=
                    (dw0 * d_act1) * f64::from(vals[1]) - (dm0 * d_act1) * f64::from(mint[r0][1]);
                acc[r1][0] +=
                    (dw1 * d_act0) * f64::from(vals[2]) - (dm1 * d_act0) * f64::from(mint[r1][0]);
                acc[r1][1] +=
                    (dw1 * d_act1) * f64::from(vals[3]) - (dm1 * d_act1) * f64::from(mint[r1][1]);
            }
        }
    }
    acc.map(|pair| pair.map(super::kquants::f64_to_f32))
}

pub(super) fn quant_dot_q6_k_row(
    w_row: &[u8],
    act: &[super::kquants::Q8_KActBlock],
) -> Option<f32> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { quant_dot_q6_k_row_dotprod(w_row, act) })
}

#[target_feature(enable = "neon,dotprod")]
fn quant_dot_q6_k_row_dotprod(w_row: &[u8], act: &[super::kquants::Q8_KActBlock]) -> f32 {
    let mut acc = 0.0_f64;
    let zero = vdupq_n_s32(0);
    for (block, ab) in w_row.as_chunks::<210>().0.iter().zip(act.iter()) {
        let a_groups = ab.qs.as_chunks::<16>().0;
        let d_act = f64::from(ab.d);
        let d_w = f64::from(super::kquants::f16_bits_to_f32([block[208], block[209]]));
        let mut sumi = 0_i32;
        for half_idx in 0..2 {
            for quarter in 0..4 {
                let g_base = half_idx * 8 + quarter * 2;
                let a0 = load_s8x16(&a_groups[g_base]);
                let a1 = load_s8x16(&a_groups[g_base + 1]);
                let (w0, w1, s0, s1) = unpack_q6_k_32(block, half_idx, quarter);
                let d0 = vaddvq_s32(vdotq_s32(zero, w0, a0));
                let d1 = vaddvq_s32(vdotq_s32(zero, w1, a1));
                sumi += d0 * s0 + d1 * s1;
            }
        }
        #[expect(
            clippy::suboptimal_flops,
            reason = "Matches non-FMA Q6_K block accumulation order."
        )]
        {
            acc += (d_w * d_act) * f64::from(sumi);
        }
    }
    super::kquants::f64_to_f32(acc)
}

pub(super) fn quant_dot_q6_k_4rows(
    rows: [&[u8]; 4],
    act: &[super::kquants::Q8_KActBlock],
) -> Option<[f32; 4]> {
    if !has_dotprod() {
        return None;
    }
    // SAFETY: `has_dotprod()` verified that the CPU supports `dotprod` and baseline `neon`.
    Some(unsafe { quant_dot_q6_k_4rows_dotprod(rows, act) })
}

#[target_feature(enable = "neon,dotprod")]
fn quant_dot_q6_k_4rows_dotprod(
    rows: [&[u8]; 4],
    act: &[super::kquants::Q8_KActBlock],
) -> [f32; 4] {
    let mut acc = [0.0_f64; 4];
    let r0 = rows[0].as_chunks::<210>().0;
    let r1 = rows[1].as_chunks::<210>().0;
    let r2 = rows[2].as_chunks::<210>().0;
    let r3 = rows[3].as_chunks::<210>().0;
    let zero = vdupq_n_s32(0);
    for (idx, ab) in act.iter().enumerate() {
        let blocks = [&r0[idx], &r1[idx], &r2[idx], &r3[idx]];
        let a_groups = ab.qs.as_chunks::<16>().0;
        let d_act = f64::from(ab.d);
        let d_bits: [u16; 4] = blocks.map(|b| u16::from_le_bytes([b[208], b[209]]));
        let d_weights = super::widen_f16_four(&d_bits);
        let mut sumi = [0_i32; 4];
        for half_idx in 0..2 {
            for quarter in 0..4 {
                let g_base = half_idx * 8 + quarter * 2;
                let a0 = load_s8x16(&a_groups[g_base]);
                let a1 = load_s8x16(&a_groups[g_base + 1]);
                for r in 0..4 {
                    let (w0, w1, s0, s1) = unpack_q6_k_32(blocks[r], half_idx, quarter);
                    let d0 = vaddvq_s32(vdotq_s32(zero, w0, a0));
                    let d1 = vaddvq_s32(vdotq_s32(zero, w1, a1));
                    sumi[r] += d0 * s0 + d1 * s1;
                }
            }
        }
        for r in 0..4 {
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA Q6_K block accumulation order."
            )]
            {
                acc[r] += (f64::from(d_weights[r]) * d_act) * f64::from(sumi[r]);
            }
        }
    }
    acc.map(super::kquants::f64_to_f32)
}

pub(super) fn quant_gemm_q6_k_4x2(
    rows: [&[u8]; 4],
    act0: &[super::kquants::Q8_KActBlock],
    act1: &[super::kquants::Q8_KActBlock],
) -> Option<[[f32; 2]; 4]> {
    if !has_i8mm() {
        return None;
    }
    // SAFETY: `has_i8mm()` verified that the CPU supports `i8mm`, `dotprod`, and baseline `neon`.
    Some(unsafe { quant_gemm_q6_k_4x2_i8mm(rows, act0, act1) })
}

#[expect(
    clippy::too_many_lines,
    reason = "Unrolls two-token SMMLA accumulators for four Q6_K weight rows in registers."
)]
#[target_feature(enable = "neon,i8mm")]
fn quant_gemm_q6_k_4x2_i8mm(
    rows: [&[u8]; 4],
    act0: &[super::kquants::Q8_KActBlock],
    act1: &[super::kquants::Q8_KActBlock],
) -> [[f32; 2]; 4] {
    use core::arch::aarch64::vmulq_s32;
    let mut acc = [[0.0_f64; 2]; 4];
    let r0 = rows[0].as_chunks::<210>().0;
    let r1 = rows[1].as_chunks::<210>().0;
    let r2 = rows[2].as_chunks::<210>().0;
    let r3 = rows[3].as_chunks::<210>().0;
    for (idx, (ab0, ab1)) in act0.iter().zip(act1.iter()).enumerate() {
        let blocks = [&r0[idx], &r1[idx], &r2[idx], &r3[idx]];
        let a0_g = ab0.qs.as_chunks::<16>().0;
        let a1_g = ab1.qs.as_chunks::<16>().0;
        let d_act0 = f64::from(ab0.d);
        let d_act1 = f64::from(ab1.d);
        let d_bits: [u16; 4] = blocks.map(|b| u16::from_le_bytes([b[208], b[209]]));
        let d_weights = super::widen_f16_four(&d_bits);
        let mut sum01 = vdupq_n_s32(0);
        let mut sum23 = vdupq_n_s32(0);
        for half_idx in 0..2 {
            for quarter in 0..4 {
                let g_base = half_idx * 8 + quarter * 2;
                let a0_lo = load_s8x16(&a0_g[g_base]);
                let a1_lo = load_s8x16(&a1_g[g_base]);
                let a_g0_lo = vcombine_s8(vget_low_s8(a0_lo), vget_low_s8(a1_lo));
                let a_g0_hi = vcombine_s8(vget_high_s8(a0_lo), vget_high_s8(a1_lo));

                let a0_hi = load_s8x16(&a0_g[g_base + 1]);
                let a1_hi = load_s8x16(&a1_g[g_base + 1]);
                let a_g1_lo = vcombine_s8(vget_low_s8(a0_hi), vget_low_s8(a1_hi));
                let a_g1_hi = vcombine_s8(vget_high_s8(a0_hi), vget_high_s8(a1_hi));

                let (w0_0, w0_1, s0_0, s0_1) = unpack_q6_k_32(blocks[0], half_idx, quarter);
                let (w1_0, w1_1, s1_0, s1_1) = unpack_q6_k_32(blocks[1], half_idx, quarter);
                let (w2_0, w2_1, s2_0, s2_1) = unpack_q6_k_32(blocks[2], half_idx, quarter);
                let (w3_0, w3_1, s3_0, s3_1) = unpack_q6_k_32(blocks[3], half_idx, quarter);

                let g0_01 = smmla_s32(
                    smmla_s32(
                        vdupq_n_s32(0),
                        vcombine_s8(vget_low_s8(w0_0), vget_low_s8(w1_0)),
                        a_g0_lo,
                    ),
                    vcombine_s8(vget_high_s8(w0_0), vget_high_s8(w1_0)),
                    a_g0_hi,
                );
                let g1_01 = smmla_s32(
                    smmla_s32(
                        vdupq_n_s32(0),
                        vcombine_s8(vget_low_s8(w0_1), vget_low_s8(w1_1)),
                        a_g1_lo,
                    ),
                    vcombine_s8(vget_high_s8(w0_1), vget_high_s8(w1_1)),
                    a_g1_hi,
                );
                sum01 = vaddq_s32(
                    sum01,
                    vmulq_s32(g0_01, load_s32x4(&[s0_0, s0_0, s1_0, s1_0])),
                );
                sum01 = vaddq_s32(
                    sum01,
                    vmulq_s32(g1_01, load_s32x4(&[s0_1, s0_1, s1_1, s1_1])),
                );

                let g0_23 = smmla_s32(
                    smmla_s32(
                        vdupq_n_s32(0),
                        vcombine_s8(vget_low_s8(w2_0), vget_low_s8(w3_0)),
                        a_g0_lo,
                    ),
                    vcombine_s8(vget_high_s8(w2_0), vget_high_s8(w3_0)),
                    a_g0_hi,
                );
                let g1_23 = smmla_s32(
                    smmla_s32(
                        vdupq_n_s32(0),
                        vcombine_s8(vget_low_s8(w2_1), vget_low_s8(w3_1)),
                        a_g1_lo,
                    ),
                    vcombine_s8(vget_high_s8(w2_1), vget_high_s8(w3_1)),
                    a_g1_hi,
                );
                sum23 = vaddq_s32(
                    sum23,
                    vmulq_s32(g0_23, load_s32x4(&[s2_0, s2_0, s3_0, s3_0])),
                );
                sum23 = vaddq_s32(
                    sum23,
                    vmulq_s32(g1_23, load_s32x4(&[s2_1, s2_1, s3_1, s3_1])),
                );
            }
        }
        let mut f01 = [0_i32; 4];
        let mut f23 = [0_i32; 4];
        store_s32x4(sum01, &mut f01);
        store_s32x4(sum23, &mut f23);
        let sums = [
            [f01[0], f01[1]],
            [f01[2], f01[3]],
            [f23[0], f23[1]],
            [f23[2], f23[3]],
        ];
        for r in 0..4 {
            let dw = f64::from(d_weights[r]);
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA Q6_K block accumulation order."
            )]
            {
                acc[r][0] += (dw * d_act0) * f64::from(sums[r][0]);
                acc[r][1] += (dw * d_act1) * f64::from(sums[r][1]);
            }
        }
    }
    acc.map(|pair| pair.map(super::kquants::f64_to_f32))
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u32x4_at(slice: &[u32]) -> core::arch::aarch64::uint32x4_t {
    // SAFETY: Caller supplies a contiguous slice of at least 4 `u32` elements and `vld1q_u32` requires no alignment.
    unsafe { core::arch::aarch64::vld1q_u32(slice.as_ptr()) }
}

#[inline]
fn prefetch_trellis_tile(row_tiles: &[u8], tile_idx: usize, tile_cols: usize, per_tile: usize) {
    if tile_idx + 2 < tile_cols {
        let next_tile = row_tiles[(tile_idx + 2) * per_tile..].as_ptr();
        prefetch_l1(next_tile);
        if per_tile > 64 {
            prefetch_l1(next_tile.wrapping_add(64));
        }
        if per_tile > 128 {
            prefetch_l1(next_tile.wrapping_add(128));
        }
    }
}

struct TrellisConstSched<const BITS: usize, const IDX: usize>;

impl<const BITS: usize, const IDX: usize> TrellisConstSched<BITS, IDX> {
    const SCHED: super::trellis::ColHalfSchedule = super::trellis::SCHEDULES[BITS - 1][IDX];
}

#[inline]
fn scatter_tile_planar_const<const BITS: usize>(tile: &[u8], planar: &mut [[u32; 16]; BITS]) {
    let (words, _) = tile.as_chunks::<4>();
    for q in 0..8 {
        for (rem, plane) in planar.iter_mut().enumerate() {
            let val = u32::from_le_bytes(words[q * BITS + rem]);
            plane[q] = val;
            plane[q + 8] = val;
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_shift0_imm(
    v: core::arch::aarch64::uint32x4_t,
    shift0: i32,
) -> core::arch::aarch64::uint32x4_t {
    use core::arch::aarch64::{vshlq_n_u32, vshrq_n_u32};
    match shift0 {
        1 => vshlq_n_u32::<1>(v),
        2 => vshlq_n_u32::<2>(v),
        3 => vshlq_n_u32::<3>(v),
        4 => vshlq_n_u32::<4>(v),
        5 => vshlq_n_u32::<5>(v),
        6 => vshlq_n_u32::<6>(v),
        7 => vshlq_n_u32::<7>(v),
        8 => vshlq_n_u32::<8>(v),
        9 => vshlq_n_u32::<9>(v),
        10 => vshlq_n_u32::<10>(v),
        11 => vshlq_n_u32::<11>(v),
        12 => vshlq_n_u32::<12>(v),
        13 => vshlq_n_u32::<13>(v),
        14 => vshlq_n_u32::<14>(v),
        15 => vshlq_n_u32::<15>(v),
        -1 => vshrq_n_u32::<1>(v),
        -2 => vshrq_n_u32::<2>(v),
        -3 => vshrq_n_u32::<3>(v),
        -4 => vshrq_n_u32::<4>(v),
        -5 => vshrq_n_u32::<5>(v),
        -6 => vshrq_n_u32::<6>(v),
        -7 => vshrq_n_u32::<7>(v),
        -8 => vshrq_n_u32::<8>(v),
        -9 => vshrq_n_u32::<9>(v),
        -10 => vshrq_n_u32::<10>(v),
        -11 => vshrq_n_u32::<11>(v),
        -12 => vshrq_n_u32::<12>(v),
        -13 => vshrq_n_u32::<13>(v),
        -14 => vshrq_n_u32::<14>(v),
        -15 => vshrq_n_u32::<15>(v),
        -16 => vshrq_n_u32::<16>(v),
        _ => v,
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_shift1_imm(
    v: core::arch::aarch64::uint32x4_t,
    shift1: i32,
) -> core::arch::aarch64::uint32x4_t {
    use core::arch::aarch64::vshrq_n_u32;
    match shift1 {
        -17 => vshrq_n_u32::<17>(v),
        -18 => vshrq_n_u32::<18>(v),
        -19 => vshrq_n_u32::<19>(v),
        -20 => vshrq_n_u32::<20>(v),
        -21 => vshrq_n_u32::<21>(v),
        -22 => vshrq_n_u32::<22>(v),
        -23 => vshrq_n_u32::<23>(v),
        -24 => vshrq_n_u32::<24>(v),
        -25 => vshrq_n_u32::<25>(v),
        -26 => vshrq_n_u32::<26>(v),
        -27 => vshrq_n_u32::<27>(v),
        -28 => vshrq_n_u32::<28>(v),
        -29 => vshrq_n_u32::<29>(v),
        -30 => vshrq_n_u32::<30>(v),
        -31 => vshrq_n_u32::<31>(v),
        _ => v,
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_extract_state_const<const BITS: usize, const IDX: usize>(
    planar: &[[u32; 16]; BITS],
    row_offset: usize,
    low16: core::arch::aarch64::uint32x4_t,
) -> core::arch::aarch64::uint32x4_t {
    use core::arch::aarch64::{vandq_u32, vorrq_u32};
    let sched = TrellisConstSched::<BITS, IDX>::SCHED;
    let w0 = load_u32x4_at(&planar[sched.w0_rem][sched.w0_q + row_offset..]);
    let part0 = trellis_shift0_imm(w0, sched.shift0);
    let combined = if sched.mask1 != 0 {
        let w1 = load_u32x4_at(&planar[sched.w1_rem][sched.w1_q + row_offset..]);
        let part1 = trellis_shift1_imm(w1, sched.shift1);
        vorrq_u32(part0, part1)
    } else {
        part0
    };
    vandq_u32(combined, low16)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn trellis_decode_half_col_const_dotprod<const BITS: usize, const IDX: usize>(
    planar: &[[u32; 16]; BITS],
    low16: core::arch::aarch64::uint32x4_t,
    lcg: core::arch::aarch64::uint32x4_t,
    bias_neg126: int32x4_t,
    ones: int8x16_t,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::{vcvtq_f32_s32, vmulq_u32, vreinterpretq_u8_u32};
    let decode_four = |row_offset: usize| {
        let state = trellis_extract_state_const::<BITS, IDX>(planar, row_offset, low16);
        let x = vmulq_u32(state, lcg);
        let bytes = vreinterpretq_s8_u8(vshrq_n_u8::<2>(vreinterpretq_u8_u32(x)));
        vcvtq_f32_s32(vdotq_s32(bias_neg126, bytes, ones))
    };
    (decode_four(0), decode_four(4))
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_decode_half_col_const_neon<const BITS: usize, const IDX: usize>(
    planar: &[[u32; 16]; BITS],
    low16: core::arch::aarch64::uint32x4_t,
    lcg: core::arch::aarch64::uint32x4_t,
    mask63: core::arch::aarch64::uint32x4_t,
    bias126: int32x4_t,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::{
        vaddq_u32, vandq_u32, vcvtq_f32_s32, vmulq_u32, vreinterpretq_s32_u32, vshrq_n_u32,
    };
    let decode_four = |row_offset: usize| {
        let state = trellis_extract_state_const::<BITS, IDX>(planar, row_offset, low16);
        let x = vmulq_u32(state, lcg);
        let b0 = vandq_u32(vshrq_n_u32::<2>(x), mask63);
        let b1 = vandq_u32(vshrq_n_u32::<10>(x), mask63);
        let b2 = vandq_u32(vshrq_n_u32::<18>(x), mask63);
        let b3 = vandq_u32(vshrq_n_u32::<26>(x), mask63);
        let sum = vaddq_u32(vaddq_u32(b0, b1), vaddq_u32(b2, b3));
        vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(sum), bias126))
    };
    (decode_four(0), decode_four(4))
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn trellis_decode_col_const_dotprod<const BITS: usize, const IDX0: usize, const IDX1: usize>(
    planar: &[[u32; 16]; BITS],
    low16: core::arch::aarch64::uint32x4_t,
    lcg: core::arch::aarch64::uint32x4_t,
    bias_neg126: int32x4_t,
    ones: int8x16_t,
) -> [core::arch::aarch64::float32x4_t; 4] {
    let (w0, w1) =
        trellis_decode_half_col_const_dotprod::<BITS, IDX0>(planar, low16, lcg, bias_neg126, ones);
    let (w2, w3) =
        trellis_decode_half_col_const_dotprod::<BITS, IDX1>(planar, low16, lcg, bias_neg126, ones);
    [w0, w1, w2, w3]
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_decode_col_const_neon<const BITS: usize, const IDX0: usize, const IDX1: usize>(
    planar: &[[u32; 16]; BITS],
    low16: core::arch::aarch64::uint32x4_t,
    lcg: core::arch::aarch64::uint32x4_t,
    mask63: core::arch::aarch64::uint32x4_t,
    bias126: int32x4_t,
) -> [core::arch::aarch64::float32x4_t; 4] {
    let (w0, w1) =
        trellis_decode_half_col_const_neon::<BITS, IDX0>(planar, low16, lcg, mask63, bias126);
    let (w2, w3) =
        trellis_decode_half_col_const_neon::<BITS, IDX1>(planar, low16, lcg, mask63, bias126);
    [w0, w1, w2, w3]
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn trellis_decode_tile_const_dotprod<const BITS: usize>(
    planar: &[[u32; 16]; BITS],
) -> [[core::arch::aarch64::float32x4_t; 4]; 16] {
    use core::arch::aarch64::{vdupq_n_s8, vdupq_n_u32};
    let low16 = vdupq_n_u32(0xffff);
    let lcg = vdupq_n_u32(super::trellis::LCG_MULTIPLIER);
    let bias_neg126 = vdupq_n_s32(-126);
    let ones = vdupq_n_s8(1);
    macro_rules! col {
        ($i0:expr, $i1:expr) => {
            trellis_decode_col_const_dotprod::<BITS, $i0, $i1>(
                planar,
                low16,
                lcg,
                bias_neg126,
                ones,
            )
        };
    }
    [
        col!(0, 1),
        col!(2, 3),
        col!(4, 5),
        col!(6, 7),
        col!(8, 9),
        col!(10, 11),
        col!(12, 13),
        col!(14, 15),
        col!(16, 17),
        col!(18, 19),
        col!(20, 21),
        col!(22, 23),
        col!(24, 25),
        col!(26, 27),
        col!(28, 29),
        col!(30, 31),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_decode_tile_const_neon<const BITS: usize>(
    planar: &[[u32; 16]; BITS],
) -> [[core::arch::aarch64::float32x4_t; 4]; 16] {
    use core::arch::aarch64::vdupq_n_u32;
    let low16 = vdupq_n_u32(0xffff);
    let lcg = vdupq_n_u32(super::trellis::LCG_MULTIPLIER);
    let mask63 = vdupq_n_u32(63);
    let bias126 = vdupq_n_s32(126);
    macro_rules! col {
        ($i0:expr, $i1:expr) => {
            trellis_decode_col_const_neon::<BITS, $i0, $i1>(planar, low16, lcg, mask63, bias126)
        };
    }
    [
        col!(0, 1),
        col!(2, 3),
        col!(4, 5),
        col!(6, 7),
        col!(8, 9),
        col!(10, 11),
        col!(12, 13),
        col!(14, 15),
        col!(16, 17),
        col!(18, 19),
        col!(20, 21),
        col!(22, 23),
        col!(24, 25),
        col!(26, 27),
        col!(28, 29),
        col!(30, 31),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u32x4(values: &[u32; 4]) -> core::arch::aarch64::uint32x4_t {
    // SAFETY: `values` is a valid 4-element `u32` array reference and `vld1q_u32` requires no alignment.
    unsafe { core::arch::aarch64::vld1q_u32(values.as_ptr()) }
}

#[inline]
const fn trellis_quad(planar: &[u32; 16], offset: usize) -> [u32; 4] {
    [
        planar[offset],
        planar[offset + 1],
        planar[offset + 2],
        planar[offset + 3],
    ]
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn trellis_decode_half_column_dotprod(
    planar: &[[u32; 16]; 6],
    sched: &super::trellis::ColHalfSchedule,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::{
        vandq_u32, vcvtq_f32_s32, vdupq_n_s8, vdupq_n_u32, vmulq_u32, vorrq_u32,
        vreinterpretq_u8_u32, vshlq_u32,
    };

    let s0 = vdupq_n_s32(sched.shift0);
    let s1 = vdupq_n_s32(sched.shift1);
    let m1 = vdupq_n_u32(sched.mask1);
    let low16 = vdupq_n_u32(0xffff);
    let lcg = vdupq_n_u32(super::trellis::LCG_MULTIPLIER);
    let bias_neg126 = vdupq_n_s32(-126);
    let ones = vdupq_n_s8(1);

    let decode_four = |row_offset: usize| {
        let w0 = load_u32x4(&trellis_quad(
            &planar[sched.w0_rem],
            sched.w0_q + row_offset,
        ));
        let w1 = load_u32x4(&trellis_quad(
            &planar[sched.w1_rem],
            sched.w1_q + row_offset,
        ));
        let part0 = vshlq_u32(w0, s0);
        let part1 = vandq_u32(vshlq_u32(w1, s1), m1);
        let state = vandq_u32(vorrq_u32(part0, part1), low16);
        let x = vmulq_u32(state, lcg);
        let bytes = vreinterpretq_s8_u8(vshrq_n_u8::<2>(vreinterpretq_u8_u32(x)));
        let signed = vdotq_s32(bias_neg126, bytes, ones);
        vcvtq_f32_s32(signed)
    };

    (decode_four(0), decode_four(4))
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_decode_half_column(
    planar: &[[u32; 16]; 6],
    sched: &super::trellis::ColHalfSchedule,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::{
        vaddq_u32, vandq_u32, vcvtq_f32_s32, vdupq_n_u32, vmulq_u32, vorrq_u32,
        vreinterpretq_s32_u32, vshlq_u32, vshrq_n_u32,
    };

    let s0 = vdupq_n_s32(sched.shift0);
    let s1 = vdupq_n_s32(sched.shift1);
    let m1 = vdupq_n_u32(sched.mask1);
    let low16 = vdupq_n_u32(0xffff);
    let lcg = vdupq_n_u32(super::trellis::LCG_MULTIPLIER);
    let mask63 = vdupq_n_u32(63);
    let bias126 = vdupq_n_s32(126);

    let decode_four = |row_offset: usize| {
        let w0 = load_u32x4(&trellis_quad(
            &planar[sched.w0_rem],
            sched.w0_q + row_offset,
        ));
        let w1 = load_u32x4(&trellis_quad(
            &planar[sched.w1_rem],
            sched.w1_q + row_offset,
        ));
        let part0 = vshlq_u32(w0, s0);
        let part1 = vandq_u32(vshlq_u32(w1, s1), m1);
        let state = vandq_u32(vorrq_u32(part0, part1), low16);
        let x = vmulq_u32(state, lcg);
        let b0 = vandq_u32(vshrq_n_u32::<2>(x), mask63);
        let b1 = vandq_u32(vshrq_n_u32::<10>(x), mask63);
        let b2 = vandq_u32(vshrq_n_u32::<18>(x), mask63);
        let b3 = vandq_u32(vshrq_n_u32::<26>(x), mask63);
        let sum = vaddq_u32(vaddq_u32(b0, b1), vaddq_u32(b2, b3));
        let signed = vsubq_s32(vreinterpretq_s32_u32(sum), bias126);
        vcvtq_f32_s32(signed)
    };

    (decode_four(0), decode_four(4))
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_decode_tile_neon(
    planar: &[[u32; 16]; 6],
    schedule: &[super::trellis::ColHalfSchedule; 32],
) -> [[core::arch::aarch64::float32x4_t; 4]; 16] {
    std::array::from_fn(|c| {
        let (w0, w1) = trellis_decode_half_column(planar, &schedule[c * 2]);
        let (w2, w3) = trellis_decode_half_column(planar, &schedule[c * 2 + 1]);
        [w0, w1, w2, w3]
    })
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn trellis_decode_tile_dotprod(
    planar: &[[u32; 16]; 6],
    schedule: &[super::trellis::ColHalfSchedule; 32],
) -> [[core::arch::aarch64::float32x4_t; 4]; 16] {
    std::array::from_fn(|c| {
        let (w0, w1) = trellis_decode_half_column_dotprod(planar, &schedule[c * 2]);
        let (w2, w3) = trellis_decode_half_column_dotprod(planar, &schedule[c * 2 + 1]);
        [w0, w1, w2, w3]
    })
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_accumulate_tile_8tokens(
    w_cols: &[[core::arch::aarch64::float32x4_t; 4]; 16],
    x_inputs: [&[f32]; 8],
    out_batch: &mut [&mut [f32; 16]],
) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32};

    let [o0, o1, o2, o3, o4, o5, o6, o7] = out_batch else {
        return;
    };
    let q0 = o0.as_chunks_mut::<4>().0;
    let q1 = o1.as_chunks_mut::<4>().0;
    let q2 = o2.as_chunks_mut::<4>().0;
    let q3 = o3.as_chunks_mut::<4>().0;
    let q4 = o4.as_chunks_mut::<4>().0;
    let q5 = o5.as_chunks_mut::<4>().0;
    let q6 = o6.as_chunks_mut::<4>().0;
    let q7 = o7.as_chunks_mut::<4>().0;
    for row_half in 0..2 {
        let qb = row_half * 2;
        let mut a0 = [load_f32x4_neon(&q0[qb]), load_f32x4_neon(&q0[qb + 1])];
        let mut a1 = [load_f32x4_neon(&q1[qb]), load_f32x4_neon(&q1[qb + 1])];
        let mut a2 = [load_f32x4_neon(&q2[qb]), load_f32x4_neon(&q2[qb + 1])];
        let mut a3 = [load_f32x4_neon(&q3[qb]), load_f32x4_neon(&q3[qb + 1])];
        let mut a4 = [load_f32x4_neon(&q4[qb]), load_f32x4_neon(&q4[qb + 1])];
        let mut a5 = [load_f32x4_neon(&q5[qb]), load_f32x4_neon(&q5[qb + 1])];
        let mut a6 = [load_f32x4_neon(&q6[qb]), load_f32x4_neon(&q6[qb + 1])];
        let mut a7 = [load_f32x4_neon(&q7[qb]), load_f32x4_neon(&q7[qb + 1])];
        for (c, w) in w_cols.iter().enumerate() {
            let w_lo = w[qb];
            let w_hi = w[qb + 1];
            let xt0 = vdupq_n_f32(x_inputs[0][c]);
            let xt1 = vdupq_n_f32(x_inputs[1][c]);
            let xt2 = vdupq_n_f32(x_inputs[2][c]);
            let xt3 = vdupq_n_f32(x_inputs[3][c]);
            let xt4 = vdupq_n_f32(x_inputs[4][c]);
            let xt5 = vdupq_n_f32(x_inputs[5][c]);
            let xt6 = vdupq_n_f32(x_inputs[6][c]);
            let xt7 = vdupq_n_f32(x_inputs[7][c]);
            a0[0] = vfmaq_f32(a0[0], w_lo, xt0);
            a0[1] = vfmaq_f32(a0[1], w_hi, xt0);
            a1[0] = vfmaq_f32(a1[0], w_lo, xt1);
            a1[1] = vfmaq_f32(a1[1], w_hi, xt1);
            a2[0] = vfmaq_f32(a2[0], w_lo, xt2);
            a2[1] = vfmaq_f32(a2[1], w_hi, xt2);
            a3[0] = vfmaq_f32(a3[0], w_lo, xt3);
            a3[1] = vfmaq_f32(a3[1], w_hi, xt3);
            a4[0] = vfmaq_f32(a4[0], w_lo, xt4);
            a4[1] = vfmaq_f32(a4[1], w_hi, xt4);
            a5[0] = vfmaq_f32(a5[0], w_lo, xt5);
            a5[1] = vfmaq_f32(a5[1], w_hi, xt5);
            a6[0] = vfmaq_f32(a6[0], w_lo, xt6);
            a6[1] = vfmaq_f32(a6[1], w_hi, xt6);
            a7[0] = vfmaq_f32(a7[0], w_lo, xt7);
            a7[1] = vfmaq_f32(a7[1], w_hi, xt7);
        }
        store_f32x4_neon(a0[0], &mut q0[qb]);
        store_f32x4_neon(a0[1], &mut q0[qb + 1]);
        store_f32x4_neon(a1[0], &mut q1[qb]);
        store_f32x4_neon(a1[1], &mut q1[qb + 1]);
        store_f32x4_neon(a2[0], &mut q2[qb]);
        store_f32x4_neon(a2[1], &mut q2[qb + 1]);
        store_f32x4_neon(a3[0], &mut q3[qb]);
        store_f32x4_neon(a3[1], &mut q3[qb + 1]);
        store_f32x4_neon(a4[0], &mut q4[qb]);
        store_f32x4_neon(a4[1], &mut q4[qb + 1]);
        store_f32x4_neon(a5[0], &mut q5[qb]);
        store_f32x4_neon(a5[1], &mut q5[qb + 1]);
        store_f32x4_neon(a6[0], &mut q6[qb]);
        store_f32x4_neon(a6[1], &mut q6[qb + 1]);
        store_f32x4_neon(a7[0], &mut q7[qb]);
        store_f32x4_neon(a7[1], &mut q7[qb + 1]);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_accumulate_tile_4tokens(
    w_cols: &[[core::arch::aarch64::float32x4_t; 4]; 16],
    x_inputs: [&[f32]; 4],
    out_batch: &mut [&mut [f32; 16]],
) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32};

    let [o0, o1, o2, o3] = out_batch else {
        return;
    };
    let q0 = o0.as_chunks_mut::<4>().0;
    let q1 = o1.as_chunks_mut::<4>().0;
    let q2 = o2.as_chunks_mut::<4>().0;
    let q3 = o3.as_chunks_mut::<4>().0;
    let mut a0 = [
        load_f32x4_neon(&q0[0]),
        load_f32x4_neon(&q0[1]),
        load_f32x4_neon(&q0[2]),
        load_f32x4_neon(&q0[3]),
    ];
    let mut a1 = [
        load_f32x4_neon(&q1[0]),
        load_f32x4_neon(&q1[1]),
        load_f32x4_neon(&q1[2]),
        load_f32x4_neon(&q1[3]),
    ];
    let mut a2 = [
        load_f32x4_neon(&q2[0]),
        load_f32x4_neon(&q2[1]),
        load_f32x4_neon(&q2[2]),
        load_f32x4_neon(&q2[3]),
    ];
    let mut a3 = [
        load_f32x4_neon(&q3[0]),
        load_f32x4_neon(&q3[1]),
        load_f32x4_neon(&q3[2]),
        load_f32x4_neon(&q3[3]),
    ];
    for (c, w) in w_cols.iter().enumerate() {
        let xt0 = vdupq_n_f32(x_inputs[0][c]);
        let xt1 = vdupq_n_f32(x_inputs[1][c]);
        let xt2 = vdupq_n_f32(x_inputs[2][c]);
        let xt3 = vdupq_n_f32(x_inputs[3][c]);
        for q in 0..4 {
            a0[q] = vfmaq_f32(a0[q], w[q], xt0);
            a1[q] = vfmaq_f32(a1[q], w[q], xt1);
            a2[q] = vfmaq_f32(a2[q], w[q], xt2);
            a3[q] = vfmaq_f32(a3[q], w[q], xt3);
        }
    }
    for q in 0..4 {
        store_f32x4_neon(a0[q], &mut q0[q]);
        store_f32x4_neon(a1[q], &mut q1[q]);
        store_f32x4_neon(a2[q], &mut q2[q]);
        store_f32x4_neon(a3[q], &mut q3[q]);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn trellis_accumulate_tile_tokens(
    w_cols: &[[core::arch::aarch64::float32x4_t; 4]; 16],
    x_base: usize,
    x_tokens: &[&[f32]],
    out_tokens: &mut [&mut [f32; 16]],
) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32};

    let mut t = 0_usize;
    while t + 8 <= x_tokens.len() {
        let x_inputs = [
            &x_tokens[t][x_base..x_base + 16],
            &x_tokens[t + 1][x_base..x_base + 16],
            &x_tokens[t + 2][x_base..x_base + 16],
            &x_tokens[t + 3][x_base..x_base + 16],
            &x_tokens[t + 4][x_base..x_base + 16],
            &x_tokens[t + 5][x_base..x_base + 16],
            &x_tokens[t + 6][x_base..x_base + 16],
            &x_tokens[t + 7][x_base..x_base + 16],
        ];
        trellis_accumulate_tile_8tokens(w_cols, x_inputs, &mut out_tokens[t..t + 8]);
        t += 8;
    }
    while t + 4 <= x_tokens.len() {
        let x_inputs = [
            &x_tokens[t][x_base..x_base + 16],
            &x_tokens[t + 1][x_base..x_base + 16],
            &x_tokens[t + 2][x_base..x_base + 16],
            &x_tokens[t + 3][x_base..x_base + 16],
        ];
        trellis_accumulate_tile_4tokens(w_cols, x_inputs, &mut out_tokens[t..t + 4]);
        t += 4;
    }
    while t < x_tokens.len() {
        let q_out = out_tokens[t].as_chunks_mut::<4>().0;
        let mut acc = [
            load_f32x4_neon(&q_out[0]),
            load_f32x4_neon(&q_out[1]),
            load_f32x4_neon(&q_out[2]),
            load_f32x4_neon(&q_out[3]),
        ];
        let x = &x_tokens[t][x_base..x_base + 16];
        for (c, w) in w_cols.iter().enumerate() {
            let xt = vdupq_n_f32(x[c]);
            for q in 0..4 {
                acc[q] = vfmaq_f32(acc[q], w[q], xt);
            }
        }
        for q in 0..4 {
            store_f32x4_neon(acc[q], &mut q_out[q]);
        }
        t += 1;
    }
}

#[target_feature(enable = "neon")]
fn trellis_matvec_const_neon<const BITS: usize>(
    row_tiles: &[u8],
    per_tile: usize,
    x_scaled: &[f32],
    out: &mut [f32; 16],
) {
    use core::arch::aarch64::{vdupq_n_f32, vdupq_n_u32, vfmaq_f32};

    let mut planar = [[0_u32; 16]; BITS];
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let low16 = vdupq_n_u32(0xffff);
    let lcg = vdupq_n_u32(super::trellis::LCG_MULTIPLIER);
    let mask63 = vdupq_n_u32(63);
    let bias126 = vdupq_n_s32(126);
    let tile_cols = x_scaled.len() / 16;

    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        if tile_idx + 2 < tile_cols {
            prefetch_l1(x_scaled[(tile_idx + 2) * 16..].as_ptr().cast::<u8>());
        }
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        scatter_tile_planar_const::<BITS>(tile, &mut planar);
        let x_tile = &x_scaled[tile_idx * 16..(tile_idx + 1) * 16];
        macro_rules! step_col {
            ($c:expr, $i0:expr, $i1:expr) => {{
                let [w0, w1, w2, w3] = trellis_decode_col_const_neon::<BITS, $i0, $i1>(
                    &planar, low16, lcg, mask63, bias126,
                );
                let xc = vdupq_n_f32(x_tile[$c]);
                acc0 = vfmaq_f32(acc0, w0, xc);
                acc1 = vfmaq_f32(acc1, w1, xc);
                acc2 = vfmaq_f32(acc2, w2, xc);
                acc3 = vfmaq_f32(acc3, w3, xc);
            }};
        }
        step_col!(0, 0, 1);
        step_col!(1, 2, 3);
        step_col!(2, 4, 5);
        step_col!(3, 6, 7);
        step_col!(4, 8, 9);
        step_col!(5, 10, 11);
        step_col!(6, 12, 13);
        step_col!(7, 14, 15);
        step_col!(8, 16, 17);
        step_col!(9, 18, 19);
        step_col!(10, 20, 21);
        step_col!(11, 22, 23);
        step_col!(12, 24, 25);
        step_col!(13, 26, 27);
        step_col!(14, 28, 29);
        step_col!(15, 30, 31);
    }

    let quads = out.as_chunks_mut::<4>().0;
    store_f32x4_neon(acc0, &mut quads[0]);
    store_f32x4_neon(acc1, &mut quads[1]);
    store_f32x4_neon(acc2, &mut quads[2]);
    store_f32x4_neon(acc3, &mut quads[3]);
}

#[target_feature(enable = "neon,dotprod")]
fn trellis_matvec_const_dotprod<const BITS: usize>(
    row_tiles: &[u8],
    per_tile: usize,
    x_scaled: &[f32],
    out: &mut [f32; 16],
) {
    use core::arch::aarch64::{vdupq_n_f32, vdupq_n_s8, vdupq_n_u32, vfmaq_f32};

    let mut planar = [[0_u32; 16]; BITS];
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let low16 = vdupq_n_u32(0xffff);
    let lcg = vdupq_n_u32(super::trellis::LCG_MULTIPLIER);
    let bias_neg126 = vdupq_n_s32(-126);
    let ones = vdupq_n_s8(1);
    let tile_cols = x_scaled.len() / 16;

    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        if tile_idx + 2 < tile_cols {
            prefetch_l1(x_scaled[(tile_idx + 2) * 16..].as_ptr().cast::<u8>());
        }
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        scatter_tile_planar_const::<BITS>(tile, &mut planar);
        let x_tile = &x_scaled[tile_idx * 16..(tile_idx + 1) * 16];
        macro_rules! step_col {
            ($c:expr, $i0:expr, $i1:expr) => {{
                let [w0, w1, w2, w3] = trellis_decode_col_const_dotprod::<BITS, $i0, $i1>(
                    &planar,
                    low16,
                    lcg,
                    bias_neg126,
                    ones,
                );
                let xc = vdupq_n_f32(x_tile[$c]);
                acc0 = vfmaq_f32(acc0, w0, xc);
                acc1 = vfmaq_f32(acc1, w1, xc);
                acc2 = vfmaq_f32(acc2, w2, xc);
                acc3 = vfmaq_f32(acc3, w3, xc);
            }};
        }
        step_col!(0, 0, 1);
        step_col!(1, 2, 3);
        step_col!(2, 4, 5);
        step_col!(3, 6, 7);
        step_col!(4, 8, 9);
        step_col!(5, 10, 11);
        step_col!(6, 12, 13);
        step_col!(7, 14, 15);
        step_col!(8, 16, 17);
        step_col!(9, 18, 19);
        step_col!(10, 20, 21);
        step_col!(11, 22, 23);
        step_col!(12, 24, 25);
        step_col!(13, 26, 27);
        step_col!(14, 28, 29);
        step_col!(15, 30, 31);
    }

    let quads = out.as_chunks_mut::<4>().0;
    store_f32x4_neon(acc0, &mut quads[0]);
    store_f32x4_neon(acc1, &mut quads[1]);
    store_f32x4_neon(acc2, &mut quads[2]);
    store_f32x4_neon(acc3, &mut quads[3]);
}

#[target_feature(enable = "neon")]
fn trellis_matmul_tokens_const_neon<const BITS: usize>(
    row_tiles: &[u8],
    per_tile: usize,
    cols: usize,
    x_tokens: &[&[f32]],
    out_tokens: &mut [&mut [f32; 16]],
) {
    let mut planar = [[0_u32; 16]; BITS];
    for out in out_tokens.iter_mut() {
        **out = [0.0_f32; 16];
    }
    let tile_cols = cols / 16;
    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        scatter_tile_planar_const::<BITS>(tile, &mut planar);
        let w_cols = trellis_decode_tile_const_neon::<BITS>(&planar);
        trellis_accumulate_tile_tokens(&w_cols, tile_idx * 16, x_tokens, out_tokens);
    }
}

#[target_feature(enable = "neon,dotprod")]
fn trellis_matmul_tokens_const_dotprod<const BITS: usize>(
    row_tiles: &[u8],
    per_tile: usize,
    cols: usize,
    x_tokens: &[&[f32]],
    out_tokens: &mut [&mut [f32; 16]],
) {
    let mut planar = [[0_u32; 16]; BITS];
    for out in out_tokens.iter_mut() {
        **out = [0.0_f32; 16];
    }
    let tile_cols = cols / 16;
    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        scatter_tile_planar_const::<BITS>(tile, &mut planar);
        let w_cols = trellis_decode_tile_const_dotprod::<BITS>(&planar);
        trellis_accumulate_tile_tokens(&w_cols, tile_idx * 16, x_tokens, out_tokens);
    }
}

#[target_feature(enable = "neon")]
fn trellis_matvec_generic_neon(
    row_tiles: &[u8],
    bits: usize,
    per_tile: usize,
    x_scaled: &[f32],
    out: &mut [f32; 16],
) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32};

    let schedule = super::trellis::schedule_for(bits);
    let mut planar = [[0_u32; 16]; 6];
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let tile_cols = x_scaled.len() / 16;

    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        if tile_idx + 2 < tile_cols {
            prefetch_l1(x_scaled[(tile_idx + 2) * 16..].as_ptr().cast::<u8>());
        }
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        super::trellis::scatter_tile_planar(tile, bits, &mut planar);
        let x_base = tile_idx * 16;
        for c in 0..16 {
            let xc = vdupq_n_f32(x_scaled[x_base + c]);
            let (w0, w1) = trellis_decode_half_column(&planar, &schedule[c * 2]);
            let (w2, w3) = trellis_decode_half_column(&planar, &schedule[c * 2 + 1]);
            acc0 = vfmaq_f32(acc0, w0, xc);
            acc1 = vfmaq_f32(acc1, w1, xc);
            acc2 = vfmaq_f32(acc2, w2, xc);
            acc3 = vfmaq_f32(acc3, w3, xc);
        }
    }

    let quads = out.as_chunks_mut::<4>().0;
    store_f32x4_neon(acc0, &mut quads[0]);
    store_f32x4_neon(acc1, &mut quads[1]);
    store_f32x4_neon(acc2, &mut quads[2]);
    store_f32x4_neon(acc3, &mut quads[3]);
}

#[target_feature(enable = "neon,dotprod")]
fn trellis_matvec_generic_dotprod(
    row_tiles: &[u8],
    bits: usize,
    per_tile: usize,
    x_scaled: &[f32],
    out: &mut [f32; 16],
) {
    use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32};

    let schedule = super::trellis::schedule_for(bits);
    let mut planar = [[0_u32; 16]; 6];
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let tile_cols = x_scaled.len() / 16;

    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        if tile_idx + 2 < tile_cols {
            prefetch_l1(x_scaled[(tile_idx + 2) * 16..].as_ptr().cast::<u8>());
        }
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        super::trellis::scatter_tile_planar(tile, bits, &mut planar);
        let x_base = tile_idx * 16;
        for c in 0..16 {
            let xc = vdupq_n_f32(x_scaled[x_base + c]);
            let (w0, w1) = trellis_decode_half_column_dotprod(&planar, &schedule[c * 2]);
            let (w2, w3) = trellis_decode_half_column_dotprod(&planar, &schedule[c * 2 + 1]);
            acc0 = vfmaq_f32(acc0, w0, xc);
            acc1 = vfmaq_f32(acc1, w1, xc);
            acc2 = vfmaq_f32(acc2, w2, xc);
            acc3 = vfmaq_f32(acc3, w3, xc);
        }
    }

    let quads = out.as_chunks_mut::<4>().0;
    store_f32x4_neon(acc0, &mut quads[0]);
    store_f32x4_neon(acc1, &mut quads[1]);
    store_f32x4_neon(acc2, &mut quads[2]);
    store_f32x4_neon(acc3, &mut quads[3]);
}

/// Evaluates one `16`-row `NariQ` trellis strip against a single `s16`-scaled activation vector.
pub(crate) fn trellis_tile_row_matvec(
    row_tiles: &[u8],
    bits: usize,
    per_tile: usize,
    x_scaled: &[f32],
    out: &mut [f32; 16],
) {
    if has_dotprod() {
        match bits {
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            2 => unsafe { trellis_matvec_const_dotprod::<2>(row_tiles, per_tile, x_scaled, out) },
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            3 => unsafe { trellis_matvec_const_dotprod::<3>(row_tiles, per_tile, x_scaled, out) },
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            4 => unsafe { trellis_matvec_const_dotprod::<4>(row_tiles, per_tile, x_scaled, out) },
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            _ => unsafe {
                trellis_matvec_generic_dotprod(row_tiles, bits, per_tile, x_scaled, out);
            },
        }
    } else {
        match bits {
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            2 => unsafe { trellis_matvec_const_neon::<2>(row_tiles, per_tile, x_scaled, out) },
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            3 => unsafe { trellis_matvec_const_neon::<3>(row_tiles, per_tile, x_scaled, out) },
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            4 => unsafe { trellis_matvec_const_neon::<4>(row_tiles, per_tile, x_scaled, out) },
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            _ => unsafe { trellis_matvec_generic_neon(row_tiles, bits, per_tile, x_scaled, out) },
        }
    }
}

#[target_feature(enable = "neon")]
fn trellis_matmul_tokens_generic_neon(
    row_tiles: &[u8],
    bits: usize,
    per_tile: usize,
    cols: usize,
    x_tokens: &[&[f32]],
    out_tokens: &mut [&mut [f32; 16]],
) {
    let schedule = super::trellis::schedule_for(bits);
    let mut planar = [[0_u32; 16]; 6];
    for out in out_tokens.iter_mut() {
        **out = [0.0_f32; 16];
    }
    let tile_cols = cols / 16;
    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        super::trellis::scatter_tile_planar(tile, bits, &mut planar);
        let w_cols = trellis_decode_tile_neon(&planar, schedule);
        trellis_accumulate_tile_tokens(&w_cols, tile_idx * 16, x_tokens, out_tokens);
    }
}

#[target_feature(enable = "neon,dotprod")]
fn trellis_matmul_tokens_generic_dotprod(
    row_tiles: &[u8],
    bits: usize,
    per_tile: usize,
    cols: usize,
    x_tokens: &[&[f32]],
    out_tokens: &mut [&mut [f32; 16]],
) {
    let schedule = super::trellis::schedule_for(bits);
    let mut planar = [[0_u32; 16]; 6];
    for out in out_tokens.iter_mut() {
        **out = [0.0_f32; 16];
    }
    let tile_cols = cols / 16;
    for tile_idx in 0..tile_cols {
        prefetch_trellis_tile(row_tiles, tile_idx, tile_cols, per_tile);
        let tile = &row_tiles[tile_idx * per_tile..(tile_idx + 1) * per_tile];
        super::trellis::scatter_tile_planar(tile, bits, &mut planar);
        let w_cols = trellis_decode_tile_dotprod(&planar, schedule);
        trellis_accumulate_tile_tokens(&w_cols, tile_idx * 16, x_tokens, out_tokens);
    }
}

/// Evaluates one `16`-row `NariQ` trellis strip across all `s16`-scaled tokens,
/// decoding each `16 × 16` tile once and reusing it across `8`-token and `4`-token batches.
pub(crate) fn trellis_tile_row_matmul_tokens(
    row_tiles: &[u8],
    bits: usize,
    per_tile: usize,
    cols: usize,
    x_tokens: &[&[f32]],
    out_tokens: &mut [&mut [f32; 16]],
) {
    if has_dotprod() {
        match bits {
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            2 => unsafe {
                trellis_matmul_tokens_const_dotprod::<2>(
                    row_tiles, per_tile, cols, x_tokens, out_tokens,
                );
            },
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            3 => unsafe {
                trellis_matmul_tokens_const_dotprod::<3>(
                    row_tiles, per_tile, cols, x_tokens, out_tokens,
                );
            },
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            4 => unsafe {
                trellis_matmul_tokens_const_dotprod::<4>(
                    row_tiles, per_tile, cols, x_tokens, out_tokens,
                );
            },
            // SAFETY: `has_dotprod()` verified CPU/OS `dotprod` and baseline `neon`.
            _ => unsafe {
                trellis_matmul_tokens_generic_dotprod(
                    row_tiles, bits, per_tile, cols, x_tokens, out_tokens,
                );
            },
        }
    } else {
        match bits {
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            2 => unsafe {
                trellis_matmul_tokens_const_neon::<2>(
                    row_tiles, per_tile, cols, x_tokens, out_tokens,
                );
            },
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            3 => unsafe {
                trellis_matmul_tokens_const_neon::<3>(
                    row_tiles, per_tile, cols, x_tokens, out_tokens,
                );
            },
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            4 => unsafe {
                trellis_matmul_tokens_const_neon::<4>(
                    row_tiles, per_tile, cols, x_tokens, out_tokens,
                );
            },
            // SAFETY: ARMv8-A always provides baseline NEON instructions on `aarch64` targets.
            _ => unsafe {
                trellis_matmul_tokens_generic_neon(
                    row_tiles, bits, per_tile, cols, x_tokens, out_tokens,
                );
            },
        }
    }
}

macro_rules! gdn_pass2_asm {
    ($store:literal) => {
        concat!(
            "movi v0.2d, #0\n",
            "movi v1.2d, #0\n",
            "movi v2.2d, #0\n",
            "movi v3.2d, #0\n",
            "movi v4.2d, #0\n",
            "movi v5.2d, #0\n",
            "movi v6.2d, #0\n",
            "movi v7.2d, #0\n",
            "1:\n",
            "ldp q11, q12, [{k}]\n",
            "ldp q13, q14, [{k}, #32]\n",
            "add {k}, {k}, #64\n",
            "ldp q19, q20, [{q}]\n",
            "ldp q21, q22, [{q}, #32]\n",
            "add {q}, {q}, #64\n",
            "ldp q15, q16, [{p0}]\n",
            "ldp q17, q18, [{p0}, #32]\n",
            "add {p0}, {p0}, #64\n",
            "fmul v15.4s, v15.4s, v8.4s\n",
            "fmul v16.4s, v16.4s, v8.4s\n",
            "fmul v17.4s, v17.4s, v8.4s\n",
            "fmul v18.4s, v18.4s, v8.4s\n",
            "fmla v15.4s, v11.4s, v9.4s\n",
            "fmla v16.4s, v12.4s, v9.4s\n",
            "fmla v17.4s, v13.4s, v9.4s\n",
            "fmla v18.4s, v14.4s, v9.4s\n",
            $store,
            " q15, q16, [{s0}]\n",
            $store,
            " q17, q18, [{s0}, #32]\n",
            "add {s0}, {s0}, #64\n",
            "fmla v0.4s, v15.4s, v19.4s\n",
            "fmla v1.4s, v16.4s, v20.4s\n",
            "fmla v2.4s, v17.4s, v21.4s\n",
            "fmla v3.4s, v18.4s, v22.4s\n",
            "ldp q15, q16, [{p1}]\n",
            "ldp q17, q18, [{p1}, #32]\n",
            "add {p1}, {p1}, #64\n",
            "fmul v15.4s, v15.4s, v8.4s\n",
            "fmul v16.4s, v16.4s, v8.4s\n",
            "fmul v17.4s, v17.4s, v8.4s\n",
            "fmul v18.4s, v18.4s, v8.4s\n",
            "fmla v15.4s, v11.4s, v10.4s\n",
            "fmla v16.4s, v12.4s, v10.4s\n",
            "fmla v17.4s, v13.4s, v10.4s\n",
            "fmla v18.4s, v14.4s, v10.4s\n",
            $store,
            " q15, q16, [{s1}]\n",
            $store,
            " q17, q18, [{s1}, #32]\n",
            "add {s1}, {s1}, #64\n",
            "fmla v4.4s, v15.4s, v19.4s\n",
            "fmla v5.4s, v16.4s, v20.4s\n",
            "fmla v6.4s, v17.4s, v21.4s\n",
            "fmla v7.4s, v18.4s, v22.4s\n",
            "subs {cnt}, {cnt}, #1\n",
            "b.ne 1b\n",
        )
    };
}

/// Reduces both rows with the pinned (0 + 2) + (1 + 3) register tree followed
/// by adjacent lane pairs. Each of the final two FADDPs serves both rows.
#[inline]
#[target_feature(enable = "neon")]
fn gdn_reduce_row_pair(
    row0: [core::arch::aarch64::float32x4_t; 4],
    row1: [core::arch::aarch64::float32x4_t; 4],
) -> core::arch::aarch64::float32x2_t {
    use core::arch::aarch64::{vaddq_f32, vget_low_f32, vpaddq_f32};

    let combine = |[a, b, c, d]: [core::arch::aarch64::float32x4_t; 4]| {
        vaddq_f32(vaddq_f32(a, c), vaddq_f32(b, d))
    };
    let pairs = vpaddq_f32(combine(row0), combine(row1));
    vget_low_f32(vpaddq_f32(pairs, pairs))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Zero-spill two-pass NEON GDN step keeps Pass 1 (17 regs) and Pass 2 (23 regs) in separate asm blocks."
)]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn gdn_step_two_rows_pinned_neon_impl<const PROVISIONAL_HEAD: bool>(
    previous: [&[f32]; 2],
    states: [&mut [f32]; 2],
    key: &[f32],
    query: &[f32],
    decay: f32,
    values: [f32; 2],
    beta: f32,
    outputs: &mut [f32; 2],
) -> bool {
    use core::arch::aarch64::{
        float32x4_t, vdupq_lane_f32, vdupq_n_f32, vget_lane_f32, vld1_f32, vmul_n_f32, vst1_f32,
        vsub_f32,
    };

    // The callers admit matching rows, query and key at widths 16..=256
    // divisible by 16, and supply disjoint mutable state rows.
    let width = key.len();
    let blocks = width / 16;
    let stride2 = width * 2 * size_of::<f32>();
    let decays = vdupq_n_f32(decay);
    let p0_orig = previous[0].as_ptr();
    let p1_orig = previous[1].as_ptr();
    let k_orig = key.as_ptr();

    let s0_r0: float32x4_t;
    let s1_r0: float32x4_t;
    let s2_r0: float32x4_t;
    let s3_r0: float32x4_t;
    let s0_r1: float32x4_t;
    let s1_r1: float32x4_t;
    let s2_r1: float32x4_t;
    let s3_r1: float32x4_t;

    // SAFETY: Validated `previous[0..2]` and `key` cover `blocks * 16` `f32` elements;
    // `prfm` is architecturally non-faulting; all clobbered SIMD registers are listed.
    unsafe {
        core::arch::asm!(
            "movi v0.2d, #0",
            "movi v1.2d, #0",
            "movi v2.2d, #0",
            "movi v3.2d, #0",
            "movi v4.2d, #0",
            "movi v5.2d, #0",
            "movi v6.2d, #0",
            "movi v7.2d, #0",
            "1:",
            "prfm pldl1keep, [{p0}, {stride2}]",
            "prfm pldl1keep, [{p1}, {stride2}]",
            "ldp q9, q10, [{k}]",
            "ldp q11, q12, [{k}, #32]",
            "add {k}, {k}, #64",
            "ldp q13, q14, [{p0}]",
            "ldp q15, q16, [{p0}, #32]",
            "add {p0}, {p0}, #64",
            "fmul v13.4s, v13.4s, v8.4s",
            "fmul v14.4s, v14.4s, v8.4s",
            "fmul v15.4s, v15.4s, v8.4s",
            "fmul v16.4s, v16.4s, v8.4s",
            "fmla v0.4s, v13.4s, v9.4s",
            "fmla v1.4s, v14.4s, v10.4s",
            "fmla v2.4s, v15.4s, v11.4s",
            "fmla v3.4s, v16.4s, v12.4s",
            "ldp q13, q14, [{p1}]",
            "ldp q15, q16, [{p1}, #32]",
            "add {p1}, {p1}, #64",
            "fmul v13.4s, v13.4s, v8.4s",
            "fmul v14.4s, v14.4s, v8.4s",
            "fmul v15.4s, v15.4s, v8.4s",
            "fmul v16.4s, v16.4s, v8.4s",
            "fmla v4.4s, v13.4s, v9.4s",
            "fmla v5.4s, v14.4s, v10.4s",
            "fmla v6.4s, v15.4s, v11.4s",
            "fmla v7.4s, v16.4s, v12.4s",
            "subs {cnt}, {cnt}, #1",
            "b.ne 1b",
            p0 = inout(reg) p0_orig => _,
            p1 = inout(reg) p1_orig => _,
            k = inout(reg) k_orig => _,
            cnt = inout(reg) blocks => _,
            stride2 = in(reg) stride2,
            in("v8") decays,
            out("v0") s0_r0,
            out("v1") s1_r0,
            out("v2") s2_r0,
            out("v3") s3_r0,
            out("v4") s0_r1,
            out("v5") s1_r1,
            out("v6") s2_r1,
            out("v7") s3_r1,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            options(nostack, readonly),
        );
    }

    let dots = gdn_reduce_row_pair([s0_r0, s1_r0, s2_r0, s3_r0], [s0_r1, s1_r1, s2_r1, s3_r1]);
    let both_finite =
        |pair| vget_lane_f32::<0>(pair).is_finite() && vget_lane_f32::<1>(pair).is_finite();
    if !PROVISIONAL_HEAD && !both_finite(dots) {
        return false;
    }
    // SAFETY: the fixed array contains both row values for the unaligned load.
    let values = unsafe { vld1_f32(values.as_ptr()) };
    let scales = vmul_n_f32(vsub_f32(values, dots), beta);
    if !PROVISIONAL_HEAD && !both_finite(scales) {
        return false;
    }

    // A nonfinite key dot produces a nonfinite scale. A nonfinite scale
    // makes every updated cell in its row nonfinite, including with a zero
    // key. The complete query sum below must reject that row. Only a head
    // with disposable state may defer these checks until after its stores.

    let sc0 = vdupq_lane_f32::<0>(scales);
    let sc1 = vdupq_lane_f32::<1>(scales);
    let [st0, st1] = states;
    let s0_ptr = st0.as_mut_ptr();
    let s1_ptr = st1.as_mut_ptr();
    let q_ptr = query.as_ptr();
    let q0_r0: float32x4_t;
    let q1_r0: float32x4_t;
    let q2_r0: float32x4_t;
    let q3_r0: float32x4_t;
    let q0_r1: float32x4_t;
    let q1_r1: float32x4_t;
    let q2_r1: float32x4_t;
    let q3_r1: float32x4_t;

    if width >= 64 {
        // SAFETY: Validated `previous`, `states`, `key`, and `query` each cover `blocks * 16` `f32`
        // elements; `states[0]` and `states[1]` are distinct mutable borrows.
        unsafe {
            core::arch::asm!(
                gdn_pass2_asm!("stnp"),
                p0 = inout(reg) p0_orig => _,
                p1 = inout(reg) p1_orig => _,
                s0 = inout(reg) s0_ptr => _,
                s1 = inout(reg) s1_ptr => _,
                k = inout(reg) k_orig => _,
                q = inout(reg) q_ptr => _,
                cnt = inout(reg) blocks => _,
                in("v8") decays,
                in("v9") sc0,
                in("v10") sc1,
                out("v0") q0_r0,
                out("v1") q1_r0,
                out("v2") q2_r0,
                out("v3") q3_r0,
                out("v4") q0_r1,
                out("v5") q1_r1,
                out("v6") q2_r1,
                out("v7") q3_r1,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: Validated `previous`, `states`, `key`, and `query` each cover `blocks * 16` `f32`
        // elements; `states[0]` and `states[1]` are distinct mutable borrows.
        unsafe {
            core::arch::asm!(
                gdn_pass2_asm!("stp"),
                p0 = inout(reg) p0_orig => _,
                p1 = inout(reg) p1_orig => _,
                s0 = inout(reg) s0_ptr => _,
                s1 = inout(reg) s1_ptr => _,
                k = inout(reg) k_orig => _,
                q = inout(reg) q_ptr => _,
                cnt = inout(reg) blocks => _,
                in("v8") decays,
                in("v9") sc0,
                in("v10") sc1,
                out("v0") q0_r0,
                out("v1") q1_r0,
                out("v2") q2_r0,
                out("v3") q3_r0,
                out("v4") q0_r1,
                out("v5") q1_r1,
                out("v6") q2_r1,
                out("v7") q3_r1,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                options(nostack),
            );
        }
    }

    let results = gdn_reduce_row_pair([q0_r0, q1_r0, q2_r0, q3_r0], [q0_r1, q1_r1, q2_r1, q3_r1]);
    if !both_finite(results) {
        return false;
    }
    // SAFETY: the exclusive two-element destination covers both lanes.
    unsafe { vst1_f32(outputs.as_mut_ptr(), results) };
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "Checked 2-row GDN step keeps immutable source, mutable state, key, query, scalars, and outputs explicit."
)]
#[inline]
pub(super) fn gdn_step_two_rows_pinned_neon(
    previous: [&[f32]; 2],
    states: [&mut [f32]; 2],
    key: &[f32],
    query: &[f32],
    decay: f32,
    values: [f32; 2],
    beta: f32,
    outputs: &mut [f32; 2],
) -> bool {
    let width = key.len();
    if !(16..=256).contains(&width)
        || !width.is_multiple_of(16)
        || query.len() != width
        || previous.iter().any(|row| row.len() != width)
        || states.iter().any(|row| row.len() != width)
    {
        return false;
    }
    // SAFETY: ARMv8-A supplies baseline NEON, and all input and output rows
    // have the admitted width. The mutable slices cannot alias each other.
    unsafe {
        gdn_step_two_rows_pinned_neon_impl::<false>(
            previous, states, key, query, decay, values, beta, outputs,
        )
    }
}

pub(super) fn gdn_step_eight_rows_provisional(
    previous: &[f32],
    states: &mut [f32],
    key: &[f32],
    query: &[f32],
    decay: f32,
    values: [f32; 8],
    beta: f32,
) -> Option<[f32; 8]> {
    let width = key.len();
    if !(16..=256).contains(&width)
        || !width.is_multiple_of(16)
        || query.len() != width
        || previous.len() != width * 8
        || states.len() != previous.len()
    {
        return None;
    }
    gdn_step_eight_rows_impl::<false>(previous, states, key, query, decay, values, beta)
}

#[inline]
fn gdn_step_eight_rows_impl<const PROVISIONAL_HEAD: bool>(
    previous: &[f32],
    states: &mut [f32],
    key: &[f32],
    query: &[f32],
    decay: f32,
    values: [f32; 8],
    beta: f32,
) -> Option<[f32; 8]> {
    let width = key.len();
    let mut outputs = [0.0_f32; 8];
    if PROVISIONAL_HEAD && width == 128 {
        let key = key.try_into().ok()?;
        let query = query.try_into().ok()?;
        let source = previous.as_chunks::<128>().0.try_into().ok()?;
        let target = states.as_chunks_mut::<128>().0.try_into().ok()?;
        // SAFETY: ARMv8-A supplies baseline NEON. Typed rows cover both
        // passes, and only this unpublished group's state may be dirtied.
        return unsafe { gdn128::step_group(source, target, key, query, decay, values, beta) };
    }
    for (((previous, states), values), output) in previous
        .chunks_exact(width * 2)
        .zip(states.chunks_exact_mut(width * 2))
        .zip(values.as_chunks::<2>().0)
        .zip(outputs.as_chunks_mut::<2>().0)
    {
        let previous = previous.split_at(width).into();
        let states = states.split_at_mut(width).into();
        // SAFETY: ARMv8-A supplies baseline NEON. Each pair contains two
        // exact-width rows and splitting the state pair keeps stores disjoint.
        if !unsafe {
            gdn_step_two_rows_pinned_neon_impl::<PROVISIONAL_HEAD>(
                previous, states, key, query, decay, *values, beta, output,
            )
        } {
            return None;
        }
    }
    Some(outputs)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep immutable source, provisional state and output, and step operands explicit."
)]
pub(super) fn gdn_step_head_provisional(
    previous: &[f32],
    states: &mut [f32],
    key: &[f32],
    query: &[f32],
    decay: f32,
    values: &[f32],
    beta: f32,
    scale: f32,
    output: &mut [f32],
) -> Option<usize> {
    let width = key.len();
    if !super::gdn_head_geometry(
        previous,
        states,
        width,
        query.len(),
        values.len(),
        output.len(),
    ) {
        return None;
    }
    let mut completed = 0;
    for (((previous, states), values), output) in previous
        .chunks_exact(width * 8)
        .zip(states.chunks_exact_mut(width * 8))
        .zip(values.as_chunks::<8>().0)
        .zip(output.as_chunks_mut::<8>().0)
    {
        let Some(group) =
            gdn_step_eight_rows_impl::<true>(previous, states, key, query, decay, *values, beta)
        else {
            break;
        };
        *output = group.map(|value| value * scale);
        completed += 8;
    }
    Some(completed)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep immutable source, provisional state and output, and per-token operands explicit."
)]
pub(super) fn gdn_step_temporal_head_provisional(
    previous: &[f32],
    states: &mut [f32],
    keys: &[&[f32]],
    queries: &[&[f32]],
    decays: &[f32],
    values: &[&[f32]],
    betas: &[f32],
    scale: f32,
    output: &mut [f32],
) -> Option<usize> {
    gdn128::step_temporal_head(
        previous, states, keys, queries, decays, values, betas, scale, output,
    )
}

const fn build_q1_sign_table() -> [u64; 256] {
    let mut table = [0_u64; 256];
    let mut byte = 0_usize;
    while byte < 256 {
        let mut lanes = [0_u8; 8];
        let mut bit = 0_usize;
        while bit < 8 {
            lanes[bit] = if ((byte >> bit) & 1) != 0 { 0x01 } else { 0xff };
            bit += 1;
        }
        table[byte] = u64::from_le_bytes(lanes);
        byte += 1;
    }
    table
}

/// 256-entry `Q1_0` lookup table expanding 1 byte (`8` weight bits) into `8` signed `±1` bytes.
static TABLE_Q1_SIGNS: [u64; 256] = build_q1_sign_table();

#[inline]
#[target_feature(enable = "neon")]
fn q2_sign_lut() -> int8x16_t {
    load_s8x16(&[-1_i8, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_q1_group(bytes4: [u8; 4]) -> [int8x16_t; 2] {
    use core::arch::aarch64::{vld1q_u64, vreinterpretq_s8_u64};
    let lo_pair = [
        TABLE_Q1_SIGNS[usize::from(bytes4[0])],
        TABLE_Q1_SIGNS[usize::from(bytes4[1])],
    ];
    let hi_pair = [
        TABLE_Q1_SIGNS[usize::from(bytes4[2])],
        TABLE_Q1_SIGNS[usize::from(bytes4[3])],
    ];
    // SAFETY: `lo_pair` is an initialized 16-byte `[u64; 2]` buffer.
    let lo = vreinterpretq_s8_u64(unsafe { vld1q_u64(lo_pair.as_ptr()) });
    // SAFETY: `hi_pair` is an initialized 16-byte `[u64; 2]` buffer.
    let hi = vreinterpretq_s8_u64(unsafe { vld1q_u64(hi_pair.as_ptr()) });
    [lo, hi]
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_q2_16bytes(chunk16: &[u8; 16], lut: int8x16_t) -> [[int8x16_t; 2]; 2] {
    use core::arch::aarch64::{
        vqtbl1q_s8, vreinterpretq_u8_u16, vreinterpretq_u16_u8, vzip1q_u8, vzip1q_u16, vzip2q_u8,
        vzip2q_u16,
    };
    let raw = load_u8x16(chunk16);
    let mask = vdupq_n_u8(0x03);
    let d0 = vandq_u8(raw, mask);
    let d1 = vandq_u8(vshrq_n_u8::<2>(raw), mask);
    let d2 = vandq_u8(vshrq_n_u8::<4>(raw), mask);
    let d3 = vshrq_n_u8::<6>(raw);

    let z01_lo = vzip1q_u8(d0, d1);
    let z23_lo = vzip1q_u8(d2, d3);
    let idx_g0_lo = vreinterpretq_u8_u16(vzip1q_u16(
        vreinterpretq_u16_u8(z01_lo),
        vreinterpretq_u16_u8(z23_lo),
    ));
    let idx_g0_hi = vreinterpretq_u8_u16(vzip2q_u16(
        vreinterpretq_u16_u8(z01_lo),
        vreinterpretq_u16_u8(z23_lo),
    ));

    let z01_hi = vzip2q_u8(d0, d1);
    let z23_hi = vzip2q_u8(d2, d3);
    let idx_g1_lo = vreinterpretq_u8_u16(vzip1q_u16(
        vreinterpretq_u16_u8(z01_hi),
        vreinterpretq_u16_u8(z23_hi),
    ));
    let idx_g1_hi = vreinterpretq_u8_u16(vzip2q_u16(
        vreinterpretq_u16_u8(z01_hi),
        vreinterpretq_u16_u8(z23_hi),
    ));

    [
        [vqtbl1q_s8(lut, idx_g0_lo), vqtbl1q_s8(lut, idx_g0_hi)],
        [vqtbl1q_s8(lut, idx_g1_lo), vqtbl1q_s8(lut, idx_g1_hi)],
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_q1_group_at(blk: &[u8], g: usize) -> [int8x16_t; 2] {
    let base = 2 + g * 4;
    unpack_q1_group([blk[base], blk[base + 1], blk[base + 2], blk[base + 3]])
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_q2_half_at(blk: &[u8], half: usize, lut: int8x16_t) -> [[int8x16_t; 2]; 2] {
    let base = 2 + half * 16;
    let mut arr = [0_u8; 16];
    arr.copy_from_slice(&blk[base..base + 16]);
    unpack_q2_16bytes(&arr, lut)
}

#[inline]
#[target_feature(enable = "neon")]
fn widen_sign_quant_scales_x4(blocks: [&[u8]; 4]) -> Option<core::arch::aarch64::float32x4_t> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vmaxv_u16, vreinterpret_f16_u16, vset_lane_u16,
    };
    let mut v = vdup_n_u16(u16::from_le_bytes([blocks[0][0], blocks[0][1]]));
    v = vset_lane_u16::<1>(u16::from_le_bytes([blocks[1][0], blocks[1][1]]), v);
    v = vset_lane_u16::<2>(u16::from_le_bytes([blocks[2][0], blocks[2][1]]), v);
    v = vset_lane_u16::<3>(u16::from_le_bytes([blocks[3][0], blocks[3][1]]), v);
    if vmaxv_u16(vand_u16(v, vdup_n_u16(0x7fff))) >= 0x7c00 {
        return None;
    }
    Some(vcvt_f32_f16(vreinterpret_f16_u16(v)))
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sign_quant_quad_group_sdot<A: super::Q8ActivationView>(
    w0: [int8x16_t; 2],
    w1: [int8x16_t; 2],
    w2: [int8x16_t; 2],
    w3: [int8x16_t; 2],
    act: &A,
    local: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32};
    let a = act.values().as_chunks::<16>().0;
    let a0 = load_s8x16(&a[0]);
    let a1 = load_s8x16(&a[1]);
    let d0 = sdot32_vec(w0[0], w0[1], a0, a1);
    let d1 = sdot32_vec(w1[0], w1[1], a0, a1);
    let d2 = sdot32_vec(w2[0], w2[1], a0, a1);
    let d3 = sdot32_vec(w3[0], w3[1], a0, a1);
    let dots = vcvtq_f32_s32(reduce4_s32x4_addp(d0, d1, d2, d3));
    f32x4_scale_step::<false>(local, vdupq_n_f32(act.scale()), dots)
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn pack_sign_quant_row_pair(r0: [int8x16_t; 2], r1: [int8x16_t; 2]) -> [int8x16_t; 4] {
    let (lo0, lo1) = pair_s8_lo_hi(r0[0], r1[0]);
    let (hi0, hi1) = pair_s8_lo_hi(r0[1], r1[1]);
    [lo0, lo1, hi0, hi1]
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn sign_quant_pair_smmla_local_step(
    w_packed: [int8x16_t; 4],
    a_planes: [int8x16_t; 4],
    as_vec: core::arch::aarch64::float32x4_t,
    zero_s32: int32x4_t,
    local: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::vcvtq_f32_s32;
    let mut int_dot = smmla_s32(zero_s32, w_packed[0], a_planes[0]);
    int_dot = smmla_s32(int_dot, w_packed[1], a_planes[1]);
    int_dot = smmla_s32(int_dot, w_packed[2], a_planes[2]);
    int_dot = smmla_s32(int_dot, w_packed[3], a_planes[3]);
    f32x4_scale_step::<false>(local, as_vec, vcvtq_f32_s32(int_dot))
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    clippy::suboptimal_flops,
    reason = "128-element sign/2-bit dot fits in f32 mantissa and non-FMA multiply-then-add matches scalar rounding."
)]
fn sign_quant_1row_sdot<A: super::Q8ActivationView>(
    kind: super::scaled::SignQuantKind,
    row: &[u8],
    activation: &[A],
) -> Option<[f32; 1]> {
    let (block_bytes, groups) = kind.layout();
    let lut = q2_sign_lut();
    let mut sum = 0.0_f32;
    for (blk, act_slice) in row
        .chunks_exact(block_bytes)
        .zip(activation.chunks_exact(groups))
    {
        let row_scale = bonsai_ternary::half_to_float(u16::from_le_bytes([blk[0], blk[1]]));
        if !row_scale.is_finite() {
            return None;
        }
        let mut local = 0.0_f32;
        match kind {
            super::scaled::SignQuantKind::Q1_0 => {
                for (g, act) in act_slice.iter().enumerate() {
                    let ah = act.values().as_chunks::<16>().0;
                    let [w0, w1] = unpack_q1_group_at(blk, g);
                    let int_dot =
                        vaddvq_s32(sdot32_vec(w0, w1, load_s8x16(&ah[0]), load_s8x16(&ah[1])));
                    local += act.scale() * (int_dot as f32);
                }
            }
            super::scaled::SignQuantKind::Q2_0 | super::scaled::SignQuantKind::Pq2Odd => {
                for half in 0..groups / 2 {
                    let pair = unpack_q2_half_at(blk, half, lut);
                    for (sub, act) in act_slice[half * 2..half * 2 + 2].iter().enumerate() {
                        let ah = act.values().as_chunks::<16>().0;
                        let [w0, w1] = pair[sub];
                        let int_dot =
                            vaddvq_s32(sdot32_vec(w0, w1, load_s8x16(&ah[0]), load_s8x16(&ah[1])));
                        local += act.scale() * (int_dot as f32);
                    }
                }
            }
        }
        sum += row_scale * local;
    }
    sum.is_finite().then_some([sum])
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sign_quant_4rows_block_sdot<A: super::Q8ActivationView>(
    kind: super::scaled::SignQuantKind,
    blocks: [&[u8]; 4],
    act_slice: &[A],
    lut: int8x16_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::vdupq_n_f32;
    let mut local = vdupq_n_f32(0.0);
    match kind {
        super::scaled::SignQuantKind::Q1_0 => {
            for (g, act) in act_slice.iter().enumerate() {
                local = sign_quant_quad_group_sdot(
                    unpack_q1_group_at(blocks[0], g),
                    unpack_q1_group_at(blocks[1], g),
                    unpack_q1_group_at(blocks[2], g),
                    unpack_q1_group_at(blocks[3], g),
                    act,
                    local,
                );
            }
        }
        super::scaled::SignQuantKind::Q2_0 | super::scaled::SignQuantKind::Pq2Odd => {
            let halves = act_slice.len() / 2;
            for half in 0..halves {
                let u0 = unpack_q2_half_at(blocks[0], half, lut);
                let u1 = unpack_q2_half_at(blocks[1], half, lut);
                let u2 = unpack_q2_half_at(blocks[2], half, lut);
                let u3 = unpack_q2_half_at(blocks[3], half, lut);
                for (sub, act) in act_slice[half * 2..half * 2 + 2].iter().enumerate() {
                    local =
                        sign_quant_quad_group_sdot(u0[sub], u1[sub], u2[sub], u3[sub], act, local);
                }
            }
        }
    }
    local
}

#[target_feature(enable = "neon,dotprod")]
fn sign_quant_4rows_sdot<A: super::Q8ActivationView>(
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 4],
    activation: &[A],
) -> Option<[f32; 4]> {
    use core::arch::aarch64::vdupq_n_f32;
    let (block_bytes, groups) = kind.layout();
    let weight_blocks = activation.len() / groups;
    let lut = q2_sign_lut();
    let mut sum = vdupq_n_f32(0.0);
    for blk_idx in 0..weight_blocks {
        let off = blk_idx * block_bytes;
        let blocks = [
            &rows[0][off..off + block_bytes],
            &rows[1][off..off + block_bytes],
            &rows[2][off..off + block_bytes],
            &rows[3][off..off + block_bytes],
        ];
        let row_scales = widen_sign_quant_scales_x4(blocks)?;
        let act_slice = &activation[blk_idx * groups..(blk_idx + 1) * groups];
        let local = sign_quant_4rows_block_sdot(kind, blocks, act_slice, lut);
        sum = f32x4_scale_step::<false>(sum, row_scales, local);
    }
    let mut out = [0.0_f32; 4];
    store_f32x4_neon(sum, &mut out);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

#[target_feature(enable = "neon,dotprod")]
fn sign_quant_8rows_sdot<A: super::Q8ActivationView>(
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 8],
    activation: &[A],
) -> Option<[f32; 8]> {
    use core::arch::aarch64::vdupq_n_f32;
    let (block_bytes, groups) = kind.layout();
    let weight_blocks = activation.len() / groups;
    let lut = q2_sign_lut();
    let mut sum_lo = vdupq_n_f32(0.0);
    let mut sum_hi = vdupq_n_f32(0.0);
    for blk_idx in 0..weight_blocks {
        let off = blk_idx * block_bytes;
        let blocks_lo = [
            &rows[0][off..off + block_bytes],
            &rows[1][off..off + block_bytes],
            &rows[2][off..off + block_bytes],
            &rows[3][off..off + block_bytes],
        ];
        let blocks_hi = [
            &rows[4][off..off + block_bytes],
            &rows[5][off..off + block_bytes],
            &rows[6][off..off + block_bytes],
            &rows[7][off..off + block_bytes],
        ];
        let rs_lo = widen_sign_quant_scales_x4(blocks_lo)?;
        let rs_hi = widen_sign_quant_scales_x4(blocks_hi)?;
        let act_slice = &activation[blk_idx * groups..(blk_idx + 1) * groups];
        let local_lo = sign_quant_4rows_block_sdot(kind, blocks_lo, act_slice, lut);
        let local_hi = sign_quant_4rows_block_sdot(kind, blocks_hi, act_slice, lut);
        sum_lo = f32x4_scale_step::<false>(sum_lo, rs_lo, local_lo);
        sum_hi = f32x4_scale_step::<false>(sum_hi, rs_hi, local_hi);
    }
    let mut out = [0.0_f32; 8];
    let (lo, hi) = out.split_at_mut(4);
    store_f32x4_neon(sum_lo, lo.try_into().ok()?);
    store_f32x4_neon(sum_hi, hi.try_into().ok()?);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

#[target_feature(enable = "neon,dotprod")]
fn sign_quant_scaled_8x_n_sdot<const TOKENS: usize, A: super::Q8ActivationView>(
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::vdupq_n_f32;
    let (block_bytes, groups) = kind.layout();
    let weight_blocks = tokens[0].len() / groups;
    let lut = q2_sign_lut();
    let mut acc_lo = [vdupq_n_f32(0.0); TOKENS];
    let mut acc_hi = [vdupq_n_f32(0.0); TOKENS];
    for blk_idx in 0..weight_blocks {
        let off = blk_idx * block_bytes;
        let blocks_lo = [
            &rows[0][off..off + block_bytes],
            &rows[1][off..off + block_bytes],
            &rows[2][off..off + block_bytes],
            &rows[3][off..off + block_bytes],
        ];
        let blocks_hi = [
            &rows[4][off..off + block_bytes],
            &rows[5][off..off + block_bytes],
            &rows[6][off..off + block_bytes],
            &rows[7][off..off + block_bytes],
        ];
        let rs_lo = widen_sign_quant_scales_x4(blocks_lo)?;
        let rs_hi = widen_sign_quant_scales_x4(blocks_hi)?;
        for t in 0..TOKENS {
            let act_slice = &tokens[t][blk_idx * groups..(blk_idx + 1) * groups];
            let local_lo = sign_quant_4rows_block_sdot(kind, blocks_lo, act_slice, lut);
            let local_hi = sign_quant_4rows_block_sdot(kind, blocks_hi, act_slice, lut);
            acc_lo[t] = f32x4_scale_step::<false>(acc_lo[t], rs_lo, local_lo);
            acc_hi[t] = f32x4_scale_step::<false>(acc_hi[t], rs_hi, local_hi);
        }
    }
    let mut tmp = [[0.0_f32; 8]; 8];
    for t in 0..TOKENS {
        let mut lo = [0.0_f32; 4];
        let mut hi = [0.0_f32; 4];
        store_f32x4_neon(acc_lo[t], &mut lo);
        store_f32x4_neon(acc_hi[t], &mut hi);
        for r in 0..4 {
            tmp[r][t] = lo[r];
            tmp[4 + r][t] = hi[r];
        }
    }
    if tmp.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    *out = tmp;
    Some(())
}

#[inline]
#[target_feature(enable = "neon")]
fn store_sign_quant_i8mm_outputs<const PAIRS: usize, const HAS_ODD: bool>(
    acc: [[core::arch::aarch64::float32x4_t; 4]; PAIRS],
    acc_odd: [core::arch::aarch64::float32x4_t; 4],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    let mut tmp = [[0.0_f32; 8]; 8];
    for rp in 0..4 {
        let row_base = rp * 2;
        for (p, acc_pair) in acc.iter().enumerate() {
            let mut vals = [0.0_f32; 4];
            store_f32x4_neon(acc_pair[rp], &mut vals);
            tmp[row_base][2 * p] = vals[0];
            tmp[row_base][2 * p + 1] = vals[1];
            tmp[row_base + 1][2 * p] = vals[2];
            tmp[row_base + 1][2 * p + 1] = vals[3];
        }
        if HAS_ODD {
            let odd_col = PAIRS * 2;
            let mut vals = [0.0_f32; 4];
            store_f32x4_neon(acc_odd[rp], &mut vals);
            tmp[row_base][odd_col] = vals[0];
            tmp[row_base + 1][odd_col] = vals[2];
        }
    }
    if tmp.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    *out = tmp;
    Some(())
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn sign_quant_i8mm_row_pair_step<
    const PAIRS: usize,
    const HAS_ODD: bool,
    A: super::Q8ActivationView,
>(
    wp: [int8x16_t; 4],
    q8_idx: usize,
    rp: usize,
    tokens: &[&[A]],
    panels: Option<&[&[super::Q8I8mmPairBlock]]>,
    local: &mut [[core::arch::aarch64::float32x4_t; 4]; PAIRS],
    local_odd: &mut [core::arch::aarch64::float32x4_t; 4],
) {
    use core::arch::aarch64::vdupq_n_s8;
    let zero_s32 = vdupq_n_s32(0);
    let zero_s8 = vdupq_n_s8(0);
    for p in 0..PAIRS {
        let (a_planes, as_vec) = panels.map_or_else(
            || q8_0_pair_load_token_planes(&tokens[2 * p][q8_idx], &tokens[2 * p + 1][q8_idx]),
            |panel_slices| q8_0_pair_load_panel_planes(&panel_slices[p][q8_idx]),
        );
        local[p][rp] =
            sign_quant_pair_smmla_local_step(wp, a_planes, as_vec, zero_s32, local[p][rp]);
    }
    if HAS_ODD {
        let odd_act = &tokens[tokens.len() - 1][q8_idx];
        let ah = odd_act.values().as_chunks::<16>().0;
        let (a0, a1) = pair_s8_lo_hi(load_s8x16(&ah[0]), zero_s8);
        let (a2, a3) = pair_s8_lo_hi(load_s8x16(&ah[1]), zero_s8);
        let odd_planes = [a0, a1, a2, a3];
        let scale_odd = load_f32x2_dup_neon(&[odd_act.scale(), 0.0]);
        local_odd[rp] =
            sign_quant_pair_smmla_local_step(wp, odd_planes, scale_odd, zero_s32, local_odd[rp]);
    }
}

#[target_feature(enable = "neon,i8mm")]
fn sign_quant_scaled_8x_n_i8mm<
    const PAIRS: usize,
    const HAS_ODD: bool,
    A: super::Q8ActivationView,
>(
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: Option<&[&[super::Q8I8mmPairBlock]]>,
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vdupq_n_f32, vzip1q_f32, vzip2q_f32};
    let (block_bytes, groups) = kind.layout();
    let weight_blocks = tokens[0].len() / groups;
    let lut = q2_sign_lut();
    let mut acc = [[vdupq_n_f32(0.0); 4]; PAIRS];
    let mut acc_odd = [vdupq_n_f32(0.0); 4];

    for blk_idx in 0..weight_blocks {
        let off = blk_idx * block_bytes;
        let blocks_lo = std::array::from_fn(|r| &rows[r][off..off + block_bytes]);
        let blocks_hi = std::array::from_fn(|r| &rows[4 + r][off..off + block_bytes]);
        let rs_lo = widen_sign_quant_scales_x4(blocks_lo)?;
        let rs_hi = widen_sign_quant_scales_x4(blocks_hi)?;
        let rs_pairs = [
            vzip1q_f32(rs_lo, rs_lo),
            vzip2q_f32(rs_lo, rs_lo),
            vzip1q_f32(rs_hi, rs_hi),
            vzip2q_f32(rs_hi, rs_hi),
        ];
        let mut local = [[vdupq_n_f32(0.0); 4]; PAIRS];
        let mut local_odd = [vdupq_n_f32(0.0); 4];

        match kind {
            super::scaled::SignQuantKind::Q1_0 => {
                for g in 0..groups {
                    let q8_idx = blk_idx * groups + g;
                    for rp in 0..4 {
                        let r0 = &rows[2 * rp][off..off + block_bytes];
                        let r1 = &rows[2 * rp + 1][off..off + block_bytes];
                        let wp = pack_sign_quant_row_pair(
                            unpack_q1_group_at(r0, g),
                            unpack_q1_group_at(r1, g),
                        );
                        sign_quant_i8mm_row_pair_step::<PAIRS, HAS_ODD, A>(
                            wp,
                            q8_idx,
                            rp,
                            tokens,
                            panels,
                            &mut local,
                            &mut local_odd,
                        );
                    }
                }
            }
            super::scaled::SignQuantKind::Q2_0 | super::scaled::SignQuantKind::Pq2Odd => {
                for half in 0..groups / 2 {
                    for rp in 0..4 {
                        let r0 = &rows[2 * rp][off..off + block_bytes];
                        let r1 = &rows[2 * rp + 1][off..off + block_bytes];
                        let u0 = unpack_q2_half_at(r0, half, lut);
                        let u1 = unpack_q2_half_at(r1, half, lut);
                        for sub in 0..2 {
                            let q8_idx = blk_idx * groups + half * 2 + sub;
                            let wp = pack_sign_quant_row_pair(u0[sub], u1[sub]);
                            sign_quant_i8mm_row_pair_step::<PAIRS, HAS_ODD, A>(
                                wp,
                                q8_idx,
                                rp,
                                tokens,
                                panels,
                                &mut local,
                                &mut local_odd,
                            );
                        }
                    }
                }
            }
        }

        for p in 0..PAIRS {
            for rp in 0..4 {
                acc[p][rp] = f32x4_scale_step::<false>(acc[p][rp], rs_pairs[rp], local[p][rp]);
            }
        }
        if HAS_ODD {
            for rp in 0..4 {
                acc_odd[rp] = f32x4_scale_step::<false>(acc_odd[rp], rs_pairs[rp], local_odd[rp]);
            }
        }
    }

    store_sign_quant_i8mm_outputs::<PAIRS, HAS_ODD>(acc, acc_odd, out)
}

#[target_feature(enable = "neon,dotprod")]
fn sign_quant_scaled_8x_tokens_dotprod<A: super::Q8ActivationView>(
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => sign_quant_scaled_8x_n_sdot::<1, A>(kind, rows, tokens, out),
        2 => sign_quant_scaled_8x_n_sdot::<2, A>(kind, rows, tokens, out),
        3 => sign_quant_scaled_8x_n_sdot::<3, A>(kind, rows, tokens, out),
        4 => sign_quant_scaled_8x_n_sdot::<4, A>(kind, rows, tokens, out),
        5 => sign_quant_scaled_8x_n_sdot::<5, A>(kind, rows, tokens, out),
        6 => sign_quant_scaled_8x_n_sdot::<6, A>(kind, rows, tokens, out),
        7 => sign_quant_scaled_8x_n_sdot::<7, A>(kind, rows, tokens, out),
        8 => sign_quant_scaled_8x_n_sdot::<8, A>(kind, rows, tokens, out),
        _ => None,
    }
}

#[target_feature(enable = "neon,i8mm")]
fn sign_quant_scaled_8x_tokens_i8mm<A: super::Q8ActivationView>(
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: Option<&[&[super::Q8I8mmPairBlock]]>,
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => sign_quant_scaled_8x_n_i8mm::<0, true, A>(kind, rows, tokens, panels, out),
        2 => sign_quant_scaled_8x_n_i8mm::<1, false, A>(kind, rows, tokens, panels, out),
        3 => sign_quant_scaled_8x_n_i8mm::<1, true, A>(kind, rows, tokens, panels, out),
        4 => sign_quant_scaled_8x_n_i8mm::<2, false, A>(kind, rows, tokens, panels, out),
        5 => sign_quant_scaled_8x_n_i8mm::<2, true, A>(kind, rows, tokens, panels, out),
        6 => sign_quant_scaled_8x_n_i8mm::<3, false, A>(kind, rows, tokens, panels, out),
        7 => sign_quant_scaled_8x_n_i8mm::<3, true, A>(kind, rows, tokens, panels, out),
        8 => sign_quant_scaled_8x_n_i8mm::<4, false, A>(kind, rows, tokens, panels, out),
        _ => None,
    }
}

#[inline]
pub(super) fn sign_quant_detected_dot_scaled_rows<const ROWS: usize, A: super::Q8ActivationView>(
    detected: super::Q8Dotprod,
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; ROWS],
    activation: &[A],
) -> Option<[f32; ROWS]> {
    if !detected.dotprod {
        return super::scaled::portable_sign_quant_rows_validated::<ROWS, A>(
            kind, rows, activation,
        );
    }
    match ROWS {
        1 => {
            let r1: [&[u8]; 1] = rows.as_slice().try_into().ok()?;
            // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon`
            // on AArch64; the safe caller validated row/activation extents and finite scales.
            let res = unsafe { sign_quant_1row_sdot::<A>(kind, r1[0], activation)? };
            res.as_slice().try_into().ok()
        }
        4 => {
            let r4: [&[u8]; 4] = rows.as_slice().try_into().ok()?;
            // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon`
            // on AArch64; the safe caller validated row/activation extents and finite scales.
            let res = unsafe { sign_quant_4rows_sdot::<A>(kind, r4, activation)? };
            res.as_slice().try_into().ok()
        }
        8 => {
            let r8: [&[u8]; 8] = rows.as_slice().try_into().ok()?;
            // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon`
            // on AArch64; the safe caller validated row/activation extents and finite scales.
            let res = unsafe { sign_quant_8rows_sdot::<A>(kind, r8, activation)? };
            res.as_slice().try_into().ok()
        }
        _ => None,
    }
}

#[inline]
pub(super) fn sign_quant_detected_dot_scaled_8x_tokens<A: super::Q8ActivationView>(
    detected: super::Q8Dotprod,
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm && (tokens.len() >= 2 || !detected.dotprod) {
        // SAFETY: `detected.i8mm` was established by `has_i8mm()` and baseline `neon` on AArch64;
        // the safe caller validated row/token extents, token count `1..=8`, and finite scales.
        unsafe { sign_quant_scaled_8x_tokens_i8mm::<A>(kind, rows, tokens, None, out) }
    } else if detected.dotprod {
        // SAFETY: `detected.dotprod` was established by `has_dotprod()` and baseline `neon` on
        // AArch64; the safe caller validated row/token extents, token count `1..=8`, and finite scales.
        unsafe { sign_quant_scaled_8x_tokens_dotprod::<A>(kind, rows, tokens, out) }
    } else {
        None
    }
}

#[inline]
pub(super) fn sign_quant_detected_dot_scaled_8x_tokens_with_panels<A: super::Q8ActivationView>(
    detected: super::Q8Dotprod,
    kind: super::scaled::SignQuantKind,
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: &[&[super::Q8I8mmPairBlock]],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if detected.i8mm && tokens.len() >= 2 {
        // SAFETY: `detected.i8mm` was established by `has_i8mm()` and baseline `neon` on AArch64;
        // the safe caller validated row/token/panel extents and finite scales.
        unsafe { sign_quant_scaled_8x_tokens_i8mm::<A>(kind, rows, tokens, Some(panels), out) }
    } else {
        sign_quant_detected_dot_scaled_8x_tokens(detected, kind, rows, tokens, out)
    }
}

const PREFILL_16_K_TILE: usize = 16;

#[target_feature(enable = "neon,i8mm")]
fn pq2_8x8_chunks_panels_tile_i8mm<const FUSED: bool>(
    rows: [&[u8]; 8],
    panels: &[[&[super::Pq2I8mmPairBlock]; 4]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vdup_n_u16, vdupq_n_f32, vdupq_n_s8, vmaxv_u16};
    let tile_len = k_end - k_start;
    let mask = vdupq_n_u8(3);
    let mask_7fff = vdup_n_u16(0x7fff);
    let mut umax_scales = vdup_n_u16(0);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);

    for row_half in 0..2 {
        let rbase = row_half * 4;
        let half_chunks: [&[[u8; 34]]; 4] = [
            row_chunks[rbase],
            row_chunks[rbase + 1],
            row_chunks[rbase + 2],
            row_chunks[rbase + 3],
        ];
        let mut tile_scales = [vdupq_n_f32(0.0); PREFILL_16_K_TILE];
        let mut tile_weights = [[([vdupq_n_s8(0); 2], [vdupq_n_s8(0); 2]); 8]; PREFILL_16_K_TILE];
        unpack_pq2_4rows_tile_i8mm::<PREFILL_16_K_TILE>(
            half_chunks,
            k_start..k_end,
            mask,
            mask_7fff,
            &mut umax_scales,
            &mut tile_weights,
            &mut tile_scales,
        );
        if vmaxv_u16(umax_scales) >= 0x7c00 {
            return None;
        }
        for (chunk_panels, out_chunk) in panels.iter().zip(outputs.iter_mut()) {
            let out_halves = out_chunk.as_chunks_mut::<4>().0;
            let mut f_acc = load_pq2_f_acc_4x8(&out_halves[row_half], is_first);
            for k_off in 0..tile_len {
                let block_idx = k_start + k_off;
                if block_idx + 2 < k_end {
                    for pair_slice in chunk_panels {
                        let ptr = pair_slice[block_idx + 2].planes.as_ptr().cast::<u8>();
                        prefetch_l1(ptr);
                        prefetch_l1(ptr.wrapping_add(128));
                        prefetch_l1(ptr.wrapping_add(256));
                    }
                }
                pq2_4x_panel_8tok_i8mm_step::<FUSED>(
                    &tile_weights[k_off],
                    chunk_panels,
                    block_idx,
                    tile_scales[k_off],
                    &mut f_acc,
                );
            }
            if is_last && !projection_quads_finite(f_acc.as_flattened()) {
                return None;
            }
            store_pq2_f_acc_4x8(&f_acc, &mut out_halves[row_half]);
        }
    }
    Some(())
}

#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    reason = "K-tiled 8-row PQ2 I8MM remainder-token accumulator preserves partial sums across K tiles."
)]
fn pq2_8x_tokens_panels_tile_i8mm<const FUSED: bool, const PAIRS: usize, const HAS_ODD: bool>(
    rows: [&[u8]; 8],
    panels: &[&[super::Pq2I8mmPairBlock]; PAIRS],
    tail: &[super::Pq2Activation],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{
        vand_u16, vcvt_f32_f16, vdup_n_u16, vdupq_n_f32, vmax_u16, vmaxv_u16, vreinterpret_f16_u16,
        vzip1q_f32, vzip2q_f32,
    };
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    let mut max_scale = vdup_n_u16(0);
    for (half, group) in row_chunks.as_chunks::<4>().0.iter().enumerate() {
        let rbase = half * 4;
        let mut sums: [[core::arch::aarch64::float32x4_t; 2]; PAIRS] = if is_first {
            [[vdupq_n_f32(0.0); 2]; PAIRS]
        } else {
            std::array::from_fn(|p| {
                let c0 = 2 * p;
                [
                    load_f32x4_neon(&[
                        out[rbase][c0],
                        out[rbase][c0 + 1],
                        out[rbase + 1][c0],
                        out[rbase + 1][c0 + 1],
                    ]),
                    load_f32x4_neon(&[
                        out[rbase + 2][c0],
                        out[rbase + 2][c0 + 1],
                        out[rbase + 3][c0],
                        out[rbase + 3][c0 + 1],
                    ]),
                ]
            })
        };
        let mut odd_sums: [core::arch::aarch64::float32x4_t; 2] = if HAS_ODD && !is_first {
            let c0 = 2 * PAIRS;
            [
                load_f32x4_neon(&[out[rbase][c0], 0.0, out[rbase + 1][c0], 0.0]),
                load_f32x4_neon(&[out[rbase + 2][c0], 0.0, out[rbase + 3][c0], 0.0]),
            ]
        } else {
            [vdupq_n_f32(0.0); 2]
        };
        for k in k_start..k_end {
            prefetch_row_blocks(group, k, k_end);
            if k + 2 < k_end {
                for panel in panels {
                    let ptr = panel[k + 2].planes.as_ptr().cast::<u8>();
                    prefetch_l1(ptr);
                    prefetch_l1(ptr.wrapping_add(128));
                    prefetch_l1(ptr.wrapping_add(256));
                }
                if HAS_ODD {
                    let tail_ptr = tail[k + 2].values.as_ptr().cast::<u8>();
                    prefetch_l1(tail_ptr);
                    prefetch_l1(tail_ptr.wrapping_add(64));
                }
            }
            let blocks = group.map(|row| &row[k]);
            let bits = load_f16_scales_x4_pq2(blocks);
            max_scale = vmax_u16(max_scale, vand_u16(bits, vdup_n_u16(0x7fff)));
            let active = panels.map(|pair| &pair[k]);
            let (dots, odd_dots) = pq2_stream_panel_dots::<PAIRS, HAS_ODD>(blocks, active, tail, k);
            let scales = vcvt_f32_f16(vreinterpret_f16_u16(bits));
            let paired = [vzip1q_f32(scales, scales), vzip2q_f32(scales, scales)];
            for ((acc, dot), panel) in sums.iter_mut().zip(dots).zip(active) {
                pq2_scale_panel::<FUSED>(acc, dot, paired, panel.scales);
            }
            if HAS_ODD {
                pq2_scale_panel::<FUSED>(&mut odd_sums, odd_dots, paired, [tail[k].scale, 0.0]);
            }
        }
        if vmaxv_u16(max_scale) >= 0x7c00 {
            return None;
        }
        if is_last
            && (!projection_quads_finite(sums.as_flattened())
                || (HAS_ODD && !projection_quads_finite(&odd_sums)))
        {
            return None;
        }
        for (pair, acc) in sums.into_iter().enumerate() {
            let mut tmp = [[0.0_f32; 8]; 8];
            store_pq2_panel::<false>(acc, &mut tmp, half, pair);
            for (out_row, tmp_row) in out[rbase..rbase + 4].iter_mut().zip(&tmp[rbase..rbase + 4]) {
                out_row[2 * pair] = tmp_row[2 * pair];
                out_row[2 * pair + 1] = tmp_row[2 * pair + 1];
            }
        }
        if HAS_ODD {
            let mut tmp = [[0.0_f32; 8]; 8];
            store_pq2_panel::<true>(odd_sums, &mut tmp, half, PAIRS);
            for (out_row, tmp_row) in out[rbase..rbase + 4].iter_mut().zip(&tmp[rbase..rbase + 4]) {
                out_row[2 * PAIRS] = tmp_row[2 * PAIRS];
            }
        }
    }
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
fn pq2_8x8_chunks_tile_dotprod<const FUSED: bool>(
    rows: [&[u8]; 8],
    chunks: &[[&[super::Pq2Activation]; 8]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::vld1q_f32;
    if is_first {
        outputs.fill([[0.0_f32; 8]; 8]);
    }
    let mask = vdupq_n_u8(3);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);

    for block_idx in k_start..k_end {
        prefetch_row_blocks(&row_chunks, block_idx, k_end);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = widen_row_scales_f16(&blocks)?;
        for (row_half, half_scales_arr) in row_scales.iter().enumerate() {
            let rbase = row_half * 4;
            let (r0_h0, r0_h1) = load_pq2_block_halves(blocks[rbase]);
            let (r1_h0, r1_h1) = load_pq2_block_halves(blocks[rbase + 1]);
            let (r2_h0, r2_h1) = load_pq2_block_halves(blocks[rbase + 2]);
            let (r3_h0, r3_h1) = load_pq2_block_halves(blocks[rbase + 3]);
            let raw_halves = [[r0_h0, r1_h0, r2_h0, r3_h0], [r0_h1, r1_h1, r2_h1, r3_h1]];
            for (chunk, out_chunk) in chunks.iter().zip(outputs.iter_mut()) {
                if row_half == 0 {
                    prefetch_pq2_tokens_block(chunk, block_idx, k_end);
                }
                let a = [
                    &chunk[0][block_idx],
                    &chunk[1][block_idx],
                    &chunk[2][block_idx],
                    &chunk[3][block_idx],
                    &chunk[4][block_idx],
                    &chunk[5][block_idx],
                    &chunk[6][block_idx],
                    &chunk[7][block_idx],
                ];
                let quads = [
                    (
                        [&a[0].values, &a[1].values, &a[2].values, &a[3].values],
                        load_s32x4(&[a[0].sum, a[1].sum, a[2].sum, a[3].sum]),
                        [a[0].scale, a[1].scale, a[2].scale, a[3].scale],
                    ),
                    (
                        [&a[4].values, &a[5].values, &a[6].values, &a[7].values],
                        load_s32x4(&[a[4].sum, a[5].sum, a[6].sum, a[7].sum]),
                        [a[4].scale, a[5].scale, a[6].scale, a[7].scale],
                    ),
                ];
                let out_halves = out_chunk.as_chunks_mut::<4>().0;
                for (tok_quad, (planes, sums_vec, scales_arr)) in quads.into_iter().enumerate() {
                    let mut acc = [[vdupq_n_s32(0); 4]; 4];
                    for (half, &raw_rows) in raw_halves.iter().enumerate() {
                        let plane_base = half * 4;
                        for plane in 0..4 {
                            let chunk_idx = plane_base + plane;
                            let a0 = plane_s8x16(planes[0], chunk_idx);
                            let a1 = plane_s8x16(planes[1], chunk_idx);
                            let a2 = plane_s8x16(planes[2], chunk_idx);
                            let a3 = plane_s8x16(planes[3], chunk_idx);
                            for r in 0..4 {
                                let w = unpack_pq2_plane_s8(raw_rows[r], plane, mask);
                                acc[r][0] = vdotq_s32(acc[r][0], w, a0);
                                acc[r][1] = vdotq_s32(acc[r][1], w, a1);
                                acc[r][2] = vdotq_s32(acc[r][2], w, a2);
                                acc[r][3] = vdotq_s32(acc[r][3], w, a3);
                            }
                        }
                    }
                    // SAFETY: `scales_arr` is an initialized 4-element `f32` array.
                    let act_scales = unsafe { vld1q_f32(scales_arr.as_ptr()) };
                    for r in 0..4 {
                        let reduced = vsubq_s32(
                            reduce4_s32x4_addp(acc[r][0], acc[r][1], acc[r][2], acc[r][3]),
                            sums_vec,
                        );
                        let row_quads = out_halves[row_half][r].as_chunks_mut::<4>().0;
                        update_scaled_row4::<FUSED>(
                            reduced,
                            half_scales_arr[r],
                            act_scales,
                            &mut row_quads[tok_quad],
                        );
                    }
                }
            }
        }
    }
    if is_last && !outputs.iter().flatten().flatten().all(|v| v.is_finite()) {
        return None;
    }
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
fn pq2_8x_tokens_tile_dotprod<const FUSED: bool>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if is_first {
        *out = [[0.0_f32; 8]; 8];
    }
    let mask = vdupq_n_u8(3);
    let row_chunks = rows.map(|row| row.as_chunks::<34>().0);
    for block_idx in k_start..k_end {
        prefetch_row_blocks(&row_chunks, block_idx, k_end);
        let blocks: [&[u8; 34]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = widen_row_scales_f16(&blocks)?;
        let flat_scales = [
            row_scales[0][0],
            row_scales[0][1],
            row_scales[0][2],
            row_scales[0][3],
            row_scales[1][0],
            row_scales[1][1],
            row_scales[1][2],
            row_scales[1][3],
        ];
        for (r, (&block, &rs)) in blocks.iter().zip(flat_scales.iter()).enumerate() {
            let (h0, h1) = load_pq2_block_halves(block);
            let mut w_planes = [core::arch::aarch64::vdupq_n_s8(0); 8];
            for plane in 0..4 {
                w_planes[plane] = unpack_pq2_plane_s8(h0, plane, mask);
                w_planes[4 + plane] = unpack_pq2_plane_s8(h1, plane, mask);
            }
            for (t, tok) in tokens.iter().enumerate() {
                let act = &tok[block_idx];
                let mut acc = vdupq_n_s32(0);
                for (plane, &w) in w_planes.iter().enumerate() {
                    acc = vdotq_s32(acc, w, plane_s8x16(&act.values, plane));
                }
                let dot_int = vaddvq_s32(acc) - act.sum;
                let dot_f32 = f32::from(i16::try_from(dot_int).unwrap_or(0));
                let d = rs * act.scale;
                out[r][t] = if FUSED {
                    d.mul_add(dot_f32, out[r][t])
                } else {
                    #[expect(
                        clippy::suboptimal_flops,
                        reason = "Non-fused PQ2 preserves separate multiply and add rounding."
                    )]
                    let next = out[r][t] + d * dot_f32;
                    next
                };
            }
        }
    }
    if is_last && !out.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    Some(())
}

#[target_feature(enable = "neon,i8mm,dotprod")]
#[expect(
    clippy::too_many_arguments,
    reason = "Dispatches runtime remainder token counts 2..=8 to const-specialized I8MM tile helpers."
)]
fn pq2_8x_tokens_panels_tile_dispatch_i8mm<const FUSED: bool>(
    rows: [&[u8]; 8],
    tokens: &[&[super::Pq2Activation]],
    panels: &[&[super::Pq2I8mmPairBlock]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    match tokens.len() {
        1 => pq2_8x_tokens_tile_dotprod::<FUSED>(
            rows, tokens, k_start, k_end, is_first, is_last, out,
        ),
        2 => pq2_8x_tokens_panels_tile_i8mm::<FUSED, 1, false>(
            rows,
            panels.first_chunk()?,
            &[],
            k_start,
            k_end,
            is_first,
            is_last,
            out,
        ),
        3 => pq2_8x_tokens_panels_tile_i8mm::<FUSED, 1, true>(
            rows,
            panels.first_chunk()?,
            tokens[2],
            k_start,
            k_end,
            is_first,
            is_last,
            out,
        ),
        4 => pq2_8x_tokens_panels_tile_i8mm::<FUSED, 2, false>(
            rows,
            panels.first_chunk()?,
            &[],
            k_start,
            k_end,
            is_first,
            is_last,
            out,
        ),
        5 => pq2_8x_tokens_panels_tile_i8mm::<FUSED, 2, true>(
            rows,
            panels.first_chunk()?,
            tokens[4],
            k_start,
            k_end,
            is_first,
            is_last,
            out,
        ),
        6 => pq2_8x_tokens_panels_tile_i8mm::<FUSED, 3, false>(
            rows,
            panels.first_chunk()?,
            &[],
            k_start,
            k_end,
            is_first,
            is_last,
            out,
        ),
        7 => pq2_8x_tokens_panels_tile_i8mm::<FUSED, 3, true>(
            rows,
            panels.first_chunk()?,
            tokens[6],
            k_start,
            k_end,
            is_first,
            is_last,
            out,
        ),
        8 => pq2_8x_tokens_panels_tile_i8mm::<FUSED, 4, false>(
            rows,
            panels.first_chunk()?,
            &[],
            k_start,
            k_end,
            is_first,
            is_last,
            out,
        ),
        _ => None,
    }
}

/// K-tiled 16-row PQ2 prefill across full 8-token chunks, reusing each L1-hot
/// packed activation panel across both 8-row halves before advancing K.
#[inline]
pub(super) fn pq2_detected_dot_scaled_16x_chunks<const FUSED: bool>(
    detected: super::Pq2Dotprod,
    rows: [&[u8]; 16],
    chunks: &[[&[super::Pq2Activation]; 8]],
    panels: Option<&[[&[super::Pq2I8mmPairBlock]; 4]]>,
    outputs_lo: &mut [[[f32; 8]; 8]],
    outputs_hi: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    let block_count = chunks[0][0].len();
    let rows_lo: [&[u8]; 8] = std::array::from_fn(|r| rows[r]);
    let rows_hi: [&[u8]; 8] = std::array::from_fn(|r| rows[8 + r]);
    let use_i8mm = detected.i8mm && panels.is_some();
    for k_base in (0..block_count).step_by(PREFILL_16_K_TILE) {
        let k_end = (k_base + PREFILL_16_K_TILE).min(block_count);
        let is_first = k_base == 0;
        let is_last = k_end == block_count;
        let byte_off = k_base * 34;
        for &row in &rows_hi {
            // SAFETY: Safe caller validated every row covers `block_count * 34` bytes.
            prefetch_l1(unsafe { row.as_ptr().add(byte_off) });
        }
        if use_i8mm && let Some(panel_chunks) = panels {
            // SAFETY: `detected.i8mm` was established by CPU/OS `i8mm` detection.
            unsafe {
                pq2_8x8_chunks_panels_tile_i8mm::<FUSED>(
                    rows_lo,
                    panel_chunks,
                    k_base,
                    k_end,
                    is_first,
                    is_last,
                    outputs_lo,
                )?;
            }
            // SAFETY: `detected.i8mm` was established by CPU/OS `i8mm` detection.
            unsafe {
                pq2_8x8_chunks_panels_tile_i8mm::<FUSED>(
                    rows_hi,
                    panel_chunks,
                    k_base,
                    k_end,
                    is_first,
                    is_last,
                    outputs_hi,
                )?;
            }
        } else {
            // SAFETY: Unforgeable `Pq2Dotprod` establishes CPU/OS `dotprod` detection.
            unsafe {
                pq2_8x8_chunks_tile_dotprod::<FUSED>(
                    rows_lo, chunks, k_base, k_end, is_first, is_last, outputs_lo,
                )?;
            }
            // SAFETY: Unforgeable `Pq2Dotprod` establishes CPU/OS `dotprod` detection.
            unsafe {
                pq2_8x8_chunks_tile_dotprod::<FUSED>(
                    rows_hi, chunks, k_base, k_end, is_first, is_last, outputs_hi,
                )?;
            }
        }
    }
    Some(())
}

/// K-tiled 16-row PQ2 prefill across `1..=8` remainder tokens, reusing each L1-hot
/// packed activation panel across both 8-row halves before advancing K.
#[inline]
pub(super) fn pq2_detected_dot_scaled_16x_tokens<const FUSED: bool>(
    detected: super::Pq2Dotprod,
    rows: [&[u8]; 16],
    tokens: &[&[super::Pq2Activation]],
    panels: Option<&[&[super::Pq2I8mmPairBlock]]>,
    out_lo: &mut [[f32; 8]; 8],
    out_hi: &mut [[f32; 8]; 8],
) -> Option<()> {
    let block_count = tokens[0].len();
    let rows_lo: [&[u8]; 8] = std::array::from_fn(|r| rows[r]);
    let rows_hi: [&[u8]; 8] = std::array::from_fn(|r| rows[8 + r]);
    let use_i8mm = detected.i8mm && panels.is_some() && tokens.len() >= 2;
    for k_base in (0..block_count).step_by(PREFILL_16_K_TILE) {
        let k_end = (k_base + PREFILL_16_K_TILE).min(block_count);
        let is_first = k_base == 0;
        let is_last = k_end == block_count;
        let byte_off = k_base * 34;
        for &row in &rows_hi {
            // SAFETY: Safe caller validated every row covers `block_count * 34` bytes.
            prefetch_l1(unsafe { row.as_ptr().add(byte_off) });
        }
        if use_i8mm && let Some(panel_slice) = panels {
            // SAFETY: `detected.i8mm` and `dotprod` were verified at capability construction.
            unsafe {
                pq2_8x_tokens_panels_tile_dispatch_i8mm::<FUSED>(
                    rows_lo,
                    tokens,
                    panel_slice,
                    k_base,
                    k_end,
                    is_first,
                    is_last,
                    out_lo,
                )?;
            }
            // SAFETY: `detected.i8mm` and `dotprod` were verified at capability construction.
            unsafe {
                pq2_8x_tokens_panels_tile_dispatch_i8mm::<FUSED>(
                    rows_hi,
                    tokens,
                    panel_slice,
                    k_base,
                    k_end,
                    is_first,
                    is_last,
                    out_hi,
                )?;
            }
        } else {
            // SAFETY: Unforgeable `Pq2Dotprod` establishes CPU/OS `dotprod` detection.
            unsafe {
                pq2_8x_tokens_tile_dotprod::<FUSED>(
                    rows_lo, tokens, k_base, k_end, is_first, is_last, out_lo,
                )?;
            }
            // SAFETY: Unforgeable `Pq2Dotprod` establishes CPU/OS `dotprod` detection.
            unsafe {
                pq2_8x_tokens_tile_dotprod::<FUSED>(
                    rows_hi, tokens, k_base, k_end, is_first, is_last, out_hi,
                )?;
            }
        }
    }
    Some(())
}

#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "K-tiled 8-row PTQ1 pinned I8MM chunk kernel keeps 4-lane FP32 accumulators live across K tiles."
)]
fn ptq1_8x8_chunks_pinned_panels_tile_i8mm(
    rows: [&[u8]; 8],
    panels: &[[&[super::Ptq1PinnedI8mmPairBlock]; 4]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    lanes: &mut [[[[f32; 4]; 8]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{
        vandq_u16, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vdupq_n_s8, vdupq_n_u16,
        vget_low_f16, vld1q_u16, vmaxq_u16, vmaxvq_u16, vreinterpretq_f16_u16, vzip1q_f32,
        vzip2q_f32,
    };
    let tile_len = k_end - k_start;
    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let zero_s32 = vdupq_n_s32(0);
    let mask_7fff = vdupq_n_u16(0x7fff);
    let mut umax_scales = vdupq_n_u16(0);

    let mut tile_rs = [[vdupq_n_f32(0.0); 4]; PREFILL_16_K_TILE];
    for (k_off, rs_slot) in tile_rs.iter_mut().enumerate().take(tile_len) {
        let block_idx = k_start + k_off;
        prefetch_row_blocks(&row_chunks, block_idx, k_end);
        let bits: [u16; 8] = std::array::from_fn(|r| ptq1_scale_u16(&row_chunks[r][block_idx]));
        // SAFETY: `bits` is an initialized eight-element `u16` array.
        let raw = unsafe { vld1q_u16(bits.as_ptr()) };
        umax_scales = vmaxq_u16(umax_scales, vandq_u16(raw, mask_7fff));
        let half = vreinterpretq_f16_u16(raw);
        let f_lo = vcvt_f32_f16(vget_low_f16(half));
        let f_hi = vcvt_high_f32_f16(half);
        *rs_slot = [
            vzip1q_f32(f_lo, f_lo),
            vzip2q_f32(f_lo, f_lo),
            vzip1q_f32(f_hi, f_hi),
            vzip2q_f32(f_hi, f_hi),
        ];
    }
    if vmaxvq_u16(umax_scales) >= 0x7c00 {
        return None;
    }

    for row_half in 0..2 {
        let rp_base = row_half * 2;
        let r0 = row_half * 4;
        let mut tile_w = [[[[vdupq_n_s8(0); 4]; 2]; 4]; PREFILL_16_K_TILE];
        for (k_off, w_groups) in tile_w.iter_mut().enumerate().take(tile_len) {
            let block_idx = k_start + k_off;
            for rp_local in 0..2 {
                let r = r0 + rp_local * 2;
                let t_r0 = unpack_ptq1_vectors(&row_chunks[r][block_idx]);
                let t_r1 = unpack_ptq1_vectors(&row_chunks[r + 1][block_idx]);
                for (group, group_pair) in w_groups.iter_mut().enumerate() {
                    group_pair[rp_local] = pack_pinned_lane_pair(
                        t_r0[group * 2],
                        t_r0[group * 2 + 1],
                        t_r1[group * 2],
                        t_r1[group * 2 + 1],
                    );
                }
            }
        }
        for (c, chunk_panels) in panels.iter().enumerate() {
            for p_half in 0..2 {
                let p_base = p_half * 2;
                let (mut acc0, mut acc1) = if is_first {
                    ([[vdupq_n_f32(0.0); 4]; 2], [[vdupq_n_f32(0.0); 4]; 2])
                } else {
                    (
                        load_ptq1_lanes_half_pair(&lanes[c], r0, p_base),
                        load_ptq1_lanes_half_pair(&lanes[c], r0 + 2, p_base),
                    )
                };
                for (k_off, (rs_quad, w_groups)) in
                    tile_rs.iter().zip(tile_w.iter()).enumerate().take(tile_len)
                {
                    let act_base = (k_start + k_off) * 4;
                    let rs_pair = [rs_quad[rp_base], rs_quad[rp_base + 1]];
                    for (dp, pair_slice) in chunk_panels[p_base..p_base + 2].iter().enumerate() {
                        if k_off + 1 < tile_len {
                            let next_ptr = pair_slice[act_base + 4].planes.as_ptr().cast::<u8>();
                            prefetch_l1(next_ptr);
                            prefetch_l1(next_ptr.wrapping_add(64));
                            prefetch_l1(next_ptr.wrapping_add(128));
                            prefetch_l1(next_ptr.wrapping_add(192));
                            prefetch_l1(next_ptr.wrapping_add(256));
                        }
                        for (group, w_pair) in w_groups.iter().enumerate() {
                            ptq1_pinned_smmla_planes_dual(
                                w_pair,
                                &pair_slice[act_base + group],
                                rs_pair,
                                zero_s32,
                                &mut acc0[dp],
                                &mut acc1[dp],
                            );
                        }
                    }
                }
                if is_last {
                    for dp in 0..2 {
                        ptq1_pinned_reduce_pair_acc(&acc0[dp], r0, p_base + dp, &mut outputs[c])?;
                        ptq1_pinned_reduce_pair_acc(
                            &acc1[dp],
                            r0 + 2,
                            p_base + dp,
                            &mut outputs[c],
                        )?;
                    }
                } else {
                    store_ptq1_lanes_half_pair(&acc0, &mut lanes[c], r0, p_base);
                    store_ptq1_lanes_half_pair(&acc1, &mut lanes[c], r0 + 2, p_base);
                }
            }
        }
    }
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::too_many_arguments,
    reason = "K-tiled 8-row PTQ1 pinned SDOT chunk kernel preserves 4-lane FP32 accumulators across K tiles."
)]
fn ptq1_8x8_chunks_pinned_tile_dotprod<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    chunks: &[[&[A]; 8]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    lanes: &mut [[[[f32; 4]; 8]; 8]],
    outputs: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    use core::arch::aarch64::{vdupq_n_f32, vdupq_n_s8};
    let tile_len = k_end - k_start;
    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let mut scales_lo = [[0.0_f32; 4]; PREFILL_16_K_TILE];
    let mut scales_hi = [[0.0_f32; 4]; PREFILL_16_K_TILE];
    for k_off in 0..tile_len {
        let block_idx = k_start + k_off;
        prefetch_row_blocks(&row_chunks, block_idx, k_end);
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        scales_lo[k_off] = [row_scales[0], row_scales[1], row_scales[2], row_scales[3]];
        scales_hi[k_off] = [row_scales[4], row_scales[5], row_scales[6], row_scales[7]];
    }
    for row_half in 0..2 {
        let rbase = row_half * 4;
        let half_scales = if row_half == 0 {
            &scales_lo[..tile_len]
        } else {
            &scales_hi[..tile_len]
        };
        let mut half_trits = [[[vdupq_n_s8(0); 8]; 4]; PREFILL_16_K_TILE];
        for (k_off, dst_block) in half_trits.iter_mut().take(tile_len).enumerate() {
            let block_idx = k_start + k_off;
            for (r, dst_row) in dst_block.iter_mut().enumerate() {
                *dst_row = unpack_ptq1_vectors(&row_chunks[rbase + r][block_idx]);
            }
        }
        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            for tok_half in 0..2 {
                let tbase = tok_half * 4;
                let tok_quad = [
                    chunk[tbase],
                    chunk[tbase + 1],
                    chunk[tbase + 2],
                    chunk[tbase + 3],
                ];
                let acc_init = if is_first {
                    [[vdupq_n_f32(0.0); 4]; 4]
                } else {
                    std::array::from_fn(|r| {
                        std::array::from_fn(|t| {
                            load_f32x4_neon(&lanes[chunk_idx][rbase + r][tbase + t])
                        })
                    })
                };
                let acc = ptq1_pinned_quad_k_tile(
                    &half_trits[..tile_len],
                    half_scales,
                    tok_quad,
                    k_start,
                    acc_init,
                );
                if is_last {
                    for r in 0..4 {
                        for t in 0..4 {
                            let mut l = [0.0_f32; 4];
                            store_f32x4_neon(acc[r][t], &mut l);
                            let val = (l[0] + l[1]) + (l[2] + l[3]);
                            if !val.is_finite() {
                                return None;
                            }
                            outputs[chunk_idx][rbase + r][tbase + t] = val;
                        }
                    }
                } else {
                    for r in 0..4 {
                        for t in 0..4 {
                            store_f32x4_neon(
                                acc[r][t],
                                &mut lanes[chunk_idx][rbase + r][tbase + t],
                            );
                        }
                    }
                }
            }
        }
    }
    Some(())
}

#[target_feature(enable = "neon,i8mm,dotprod")]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "K-tiled 8-row PTQ1 pinned I8MM kernel preserves 4-lane FP32 accumulators over lockstep K blocks."
)]
fn ptq1_8x_tokens_pinned_tile_i8mm<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    panels: Option<&[&[super::Ptq1PinnedI8mmPairBlock]]>,
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    lanes: &mut [[[f32; 4]; 8]; 8],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32};
    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    let zero_s32 = vdupq_n_s32(0);
    let pairs = tokens.len() / 2;
    let has_odd = !tokens.len().is_multiple_of(2);
    for block_idx in k_start..k_end {
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        let act_base = block_idx * 4;
        if let Some(panel_slice) = panels
            && pairs > 0
        {
            for rp in 0..4 {
                let r0 = rp * 2;
                let t_r0 = unpack_ptq1_vectors(blocks[r0]);
                let t_r1 = unpack_ptq1_vectors(blocks[r0 + 1]);
                let rs_vec = load_f32x4_neon(&[
                    row_scales[r0],
                    row_scales[r0],
                    row_scales[r0 + 1],
                    row_scales[r0 + 1],
                ]);
                for (p, pair_panel) in panel_slice.iter().enumerate().take(pairs) {
                    let t0 = 2 * p;
                    let mut acc = if is_first && block_idx == k_start {
                        [vdupq_n_f32(0.0); 4]
                    } else {
                        [
                            load_f32x4_neon(&lanes[r0][t0]),
                            load_f32x4_neon(&lanes[r0][t0 + 1]),
                            load_f32x4_neon(&lanes[r0 + 1][t0]),
                            load_f32x4_neon(&lanes[r0 + 1][t0 + 1]),
                        ]
                    };
                    for group in 0..4 {
                        let w_pair = pack_pinned_lane_pair(
                            t_r0[group * 2],
                            t_r0[group * 2 + 1],
                            t_r1[group * 2],
                            t_r1[group * 2 + 1],
                        );
                        let panel = &pair_panel[act_base + group];
                        let p_vecs = [
                            load_s8x16(&panel.planes[0]),
                            load_s8x16(&panel.planes[1]),
                            load_s8x16(&panel.planes[2]),
                            load_s8x16(&panel.planes[3]),
                        ];
                        let as_vec = load_f32x2_dup_neon(&panel.scales);
                        ptq1_pinned_smmla_planes(
                            w_pair, p_vecs, as_vec, rs_vec, zero_s32, &mut acc,
                        );
                    }
                    store_f32x4_neon(acc[0], &mut lanes[r0][t0]);
                    store_f32x4_neon(acc[1], &mut lanes[r0][t0 + 1]);
                    store_f32x4_neon(acc[2], &mut lanes[r0 + 1][t0]);
                    store_f32x4_neon(acc[3], &mut lanes[r0 + 1][t0 + 1]);
                }
            }
        }
        let odd_start = if panels.is_some() { pairs * 2 } else { 0 };
        if has_odd || panels.is_none() {
            for group in 0..4 {
                for (r, (&block, &rs)) in blocks.iter().zip(row_scales.iter()).enumerate() {
                    let (w0, w1) = unpack_ptq1_group(block, group);
                    for (t, tok) in tokens.iter().enumerate().skip(odd_start) {
                        let act = &tok[act_base + group];
                        let ah = act.values().as_chunks::<16>().0;
                        let sdot = sdot32_vec(w0, w1, load_s8x16(&ah[0]), load_s8x16(&ah[1]));
                        let cur = if is_first && block_idx == k_start && group == 0 {
                            vdupq_n_f32(0.0)
                        } else {
                            load_f32x4_neon(&lanes[r][t])
                        };
                        let next =
                            vfmaq_f32(cur, vcvtq_f32_s32(sdot), vdupq_n_f32(rs * act.scale()));
                        store_f32x4_neon(next, &mut lanes[r][t]);
                    }
                }
            }
        }
    }
    if is_last {
        *out = [[0.0_f32; 8]; 8];
        for (row_lanes, out_row) in lanes.iter().zip(out.iter_mut()) {
            for (l, dst) in row_lanes.iter().zip(out_row.iter_mut()).take(tokens.len()) {
                let val = (l[0] + l[1]) + (l[2] + l[3]);
                if !val.is_finite() {
                    return None;
                }
                *dst = val;
            }
        }
    }
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "K-tiled 8-row PTQ1 pinned SDOT kernel preserves 4-lane FP32 accumulators over lockstep K blocks."
)]
fn ptq1_8x_tokens_pinned_tile_dotprod<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    lanes: &mut [[[f32; 4]; 8]; 8],
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    use core::arch::aarch64::{vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32};
    if is_first {
        *lanes = [[[0.0_f32; 4]; 8]; 8];
    }
    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    for block_idx in k_start..k_end {
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        for group in 0..4 {
            let act_idx = block_idx * 4 + group;
            for (r, (&block, &rs)) in blocks.iter().zip(row_scales.iter()).enumerate() {
                let (w0, w1) = unpack_ptq1_group(block, group);
                for (t, tok) in tokens.iter().enumerate() {
                    let act = &tok[act_idx];
                    let ah = act.values().as_chunks::<16>().0;
                    let sdot = sdot32_vec(w0, w1, load_s8x16(&ah[0]), load_s8x16(&ah[1]));
                    let cur = load_f32x4_neon(&lanes[r][t]);
                    let next = vfmaq_f32(cur, vcvtq_f32_s32(sdot), vdupq_n_f32(rs * act.scale()));
                    store_f32x4_neon(next, &mut lanes[r][t]);
                }
            }
        }
    }
    if is_last {
        *out = [[0.0_f32; 8]; 8];
        for (row_lanes, out_row) in lanes.iter().zip(out.iter_mut()) {
            for (l, dst) in row_lanes.iter().zip(out_row.iter_mut()).take(tokens.len()) {
                let val = (l[0] + l[1]) + (l[2] + l[3]);
                if !val.is_finite() {
                    return None;
                }
                *dst = val;
            }
        }
    }
    Some(())
}

#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    reason = "Source PTQ1 kernel traverses lockstep K blocks with separate multiply and add rounding."
)]
fn ptq1_8x_tokens_source_tile_dotprod<A: super::Q8ActivationView>(
    rows: [&[u8]; 8],
    tokens: &[&[A]],
    k_start: usize,
    k_end: usize,
    is_first: bool,
    is_last: bool,
    out: &mut [[f32; 8]; 8],
) -> Option<()> {
    if is_first {
        *out = [[0.0_f32; 8]; 8];
    }
    let row_chunks = rows.map(|row| row.as_chunks::<28>().0);
    for block_idx in k_start..k_end {
        let blocks: [&[u8; 28]; 8] = std::array::from_fn(|r| &row_chunks[r][block_idx]);
        let row_scales = ptq1_validate_row_scales(&blocks)?;
        let act_base = block_idx * 4;
        for (r, (&block, &rs)) in blocks.iter().zip(row_scales.iter()).enumerate() {
            let weights: [(int8x16_t, int8x16_t); 4] =
                std::array::from_fn(|group| unpack_ptq1_group(block, group));
            for (t, tok) in tokens.iter().enumerate() {
                let mut dot_sum = 0.0_f32;
                for (group, &(w0, w1)) in weights.iter().enumerate() {
                    let act = &tok[act_base + group];
                    let ah = act.values().as_chunks::<16>().0;
                    let sdot =
                        vaddvq_s32(sdot32_vec(w0, w1, load_s8x16(&ah[0]), load_s8x16(&ah[1])));
                    let dot_f32 = f32::from(i16::try_from(sdot).unwrap_or(0));
                    dot_sum += dot_f32 * act.scale();
                }
                out[r][t] += rs * dot_sum;
            }
        }
    }
    if is_last && !out.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    Some(())
}

/// K-tiled 16-row `PTQ1_0` prefill across full 8-token chunks, reusing each L1-hot
/// packed activation panel across both 8-row halves before advancing K.
#[inline]
pub(super) fn ptq1_detected_dot_scaled_16x_chunks<
    const PINNED: bool,
    A: super::Q8ActivationView,
>(
    detected: super::Ptq1Dotprod,
    rows: [&[u8]; 16],
    chunks: &[[&[A]; 8]],
    panels: Option<&[[&[super::Ptq1PinnedI8mmPairBlock]; 4]]>,
    outputs_lo: &mut [[[f32; 8]; 8]],
    outputs_hi: &mut [[[f32; 8]; 8]],
) -> Option<()> {
    let block_count = rows[0].len() / 28;
    let rows_lo: [&[u8]; 8] = std::array::from_fn(|r| rows[r]);
    let rows_hi: [&[u8]; 8] = std::array::from_fn(|r| rows[8 + r]);
    let chunk_count = chunks.len();
    if PINNED {
        let mut lanes_lo_2 = [[[[0.0_f32; 4]; 8]; 8]; 2];
        let mut lanes_hi_2 = [[[[0.0_f32; 4]; 8]; 8]; 2];
        let mut lanes_lo_8 = [[[[0.0_f32; 4]; 8]; 8]; 8];
        let mut lanes_hi_8 = [[[[0.0_f32; 4]; 8]; 8]; 8];
        let (lanes_lo, lanes_hi) = if chunk_count <= 2 {
            (
                &mut lanes_lo_2[..chunk_count],
                &mut lanes_hi_2[..chunk_count],
            )
        } else {
            (
                &mut lanes_lo_8[..chunk_count],
                &mut lanes_hi_8[..chunk_count],
            )
        };
        let use_i8mm = detected.i8mm && panels.is_some();
        for k_base in (0..block_count).step_by(PREFILL_16_K_TILE) {
            let k_end = (k_base + PREFILL_16_K_TILE).min(block_count);
            let is_first = k_base == 0;
            let is_last = k_end == block_count;
            let byte_off = k_base * 28;
            for &row in &rows_hi {
                // SAFETY: Safe caller validated every row covers `block_count * 28` bytes.
                prefetch_l1(unsafe { row.as_ptr().add(byte_off) });
            }
            if use_i8mm && let Some(panel_chunks) = panels {
                // SAFETY: `detected.i8mm` was established by CPU/OS `i8mm` detection.
                unsafe {
                    ptq1_8x8_chunks_pinned_panels_tile_i8mm(
                        rows_lo,
                        panel_chunks,
                        k_base,
                        k_end,
                        is_first,
                        is_last,
                        lanes_lo,
                        outputs_lo,
                    )?;
                }
                // SAFETY: `detected.i8mm` was established by CPU/OS `i8mm` detection.
                unsafe {
                    ptq1_8x8_chunks_pinned_panels_tile_i8mm(
                        rows_hi,
                        panel_chunks,
                        k_base,
                        k_end,
                        is_first,
                        is_last,
                        lanes_hi,
                        outputs_hi,
                    )?;
                }
            } else {
                // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
                unsafe {
                    ptq1_8x8_chunks_pinned_tile_dotprod(
                        rows_lo, chunks, k_base, k_end, is_first, is_last, lanes_lo, outputs_lo,
                    )?;
                }
                // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
                unsafe {
                    ptq1_8x8_chunks_pinned_tile_dotprod(
                        rows_hi, chunks, k_base, k_end, is_first, is_last, lanes_hi, outputs_hi,
                    )?;
                }
            }
        }
        return Some(());
    }
    for k_base in (0..block_count).step_by(PREFILL_16_K_TILE) {
        let k_end = (k_base + PREFILL_16_K_TILE).min(block_count);
        let is_first = k_base == 0;
        let is_last = k_end == block_count;
        let byte_off = k_base * 28;
        for &row in &rows_hi {
            // SAFETY: Safe caller validated every row covers `block_count * 28` bytes.
            prefetch_l1(unsafe { row.as_ptr().add(byte_off) });
        }
        for ((chunk, out_lo), out_hi) in chunks
            .iter()
            .zip(outputs_lo.iter_mut())
            .zip(outputs_hi.iter_mut())
        {
            // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
            unsafe {
                ptq1_8x_tokens_source_tile_dotprod(
                    rows_lo, chunk, k_base, k_end, is_first, is_last, out_lo,
                )?;
            }
            // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
            unsafe {
                ptq1_8x_tokens_source_tile_dotprod(
                    rows_hi, chunk, k_base, k_end, is_first, is_last, out_hi,
                )?;
            }
        }
    }
    Some(())
}

/// K-tiled 16-row `PTQ1_0` prefill across `1..=8` remainder tokens, reusing each L1-hot
/// packed activation panel across both 8-row halves before advancing K.
#[inline]
pub(super) fn ptq1_detected_dot_scaled_16x_tokens<
    const PINNED: bool,
    A: super::Q8ActivationView,
>(
    detected: super::Ptq1Dotprod,
    rows: [&[u8]; 16],
    tokens: &[&[A]],
    panels: Option<&[&[super::Ptq1PinnedI8mmPairBlock]]>,
    out_lo: &mut [[f32; 8]; 8],
    out_hi: &mut [[f32; 8]; 8],
) -> Option<()> {
    let block_count = rows[0].len() / 28;
    let rows_lo: [&[u8]; 8] = std::array::from_fn(|r| rows[r]);
    let rows_hi: [&[u8]; 8] = std::array::from_fn(|r| rows[8 + r]);
    if PINNED {
        let mut lanes_lo = [[[0.0_f32; 4]; 8]; 8];
        let mut lanes_hi = [[[0.0_f32; 4]; 8]; 8];
        let use_i8mm = detected.i8mm && panels.is_some() && tokens.len() >= 2;
        for k_base in (0..block_count).step_by(PREFILL_16_K_TILE) {
            let k_end = (k_base + PREFILL_16_K_TILE).min(block_count);
            let is_first = k_base == 0;
            let is_last = k_end == block_count;
            let byte_off = k_base * 28;
            for &row in &rows_hi {
                // SAFETY: Safe caller validated every row covers `block_count * 28` bytes.
                prefetch_l1(unsafe { row.as_ptr().add(byte_off) });
            }
            if use_i8mm {
                // SAFETY: `detected.i8mm` and `dotprod` were verified at capability construction.
                unsafe {
                    ptq1_8x_tokens_pinned_tile_i8mm(
                        rows_lo,
                        tokens,
                        panels,
                        k_base,
                        k_end,
                        is_first,
                        is_last,
                        &mut lanes_lo,
                        out_lo,
                    )?;
                }
                // SAFETY: `detected.i8mm` and `dotprod` were verified at capability construction.
                unsafe {
                    ptq1_8x_tokens_pinned_tile_i8mm(
                        rows_hi,
                        tokens,
                        panels,
                        k_base,
                        k_end,
                        is_first,
                        is_last,
                        &mut lanes_hi,
                        out_hi,
                    )?;
                }
            } else {
                // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
                unsafe {
                    ptq1_8x_tokens_pinned_tile_dotprod(
                        rows_lo,
                        tokens,
                        k_base,
                        k_end,
                        is_first,
                        is_last,
                        &mut lanes_lo,
                        out_lo,
                    )?;
                }
                // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
                unsafe {
                    ptq1_8x_tokens_pinned_tile_dotprod(
                        rows_hi,
                        tokens,
                        k_base,
                        k_end,
                        is_first,
                        is_last,
                        &mut lanes_hi,
                        out_hi,
                    )?;
                }
            }
        }
        return Some(());
    }
    for k_base in (0..block_count).step_by(PREFILL_16_K_TILE) {
        let k_end = (k_base + PREFILL_16_K_TILE).min(block_count);
        let is_first = k_base == 0;
        let is_last = k_end == block_count;
        let byte_off = k_base * 28;
        for &row in &rows_hi {
            // SAFETY: Safe caller validated every row covers `block_count * 28` bytes.
            prefetch_l1(unsafe { row.as_ptr().add(byte_off) });
        }
        // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
        unsafe {
            ptq1_8x_tokens_source_tile_dotprod(
                rows_lo, tokens, k_base, k_end, is_first, is_last, out_lo,
            )?;
        }
        // SAFETY: Constructing `Ptq1Dotprod` verified CPU/OS `dotprod` detection.
        unsafe {
            ptq1_8x_tokens_source_tile_dotprod(
                rows_hi, tokens, k_base, k_end, is_first, is_last, out_hi,
            )?;
        }
    }
    Some(())
}

#[cfg(test)]
mod pq2_sve_tests {
    use super::{has_dotprod, has_sve, pq2_scaled_1row_asm, pq2_scaled_rows_with_sve};
    use crate::scaled::{Pq2Activation, portable};

    fn make_activation(block_count: usize) -> Vec<Pq2Activation> {
        let scales = [
            0.125_f32,
            f32::from_bits(0x3f80_0001),
            -0.375,
            0.0625,
            -0.0,
            1.25,
            -0.5,
            0.3125,
        ];
        (0..block_count)
            .map(|b| {
                let values: [i8; 128] = std::array::from_fn(|i| match (b * 17 + i) % 31 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    n => i8::from_ne_bytes([u8::try_from(
                        (n.wrapping_mul(13).wrapping_add(b * 7)) % 256,
                    )
                    .unwrap_or(0)]),
                });
                Pq2Activation {
                    scale: scales[b % scales.len()],
                    values,
                    sum: values.into_iter().map(i32::from).sum(),
                }
            })
            .collect()
    }

    fn make_rows<const ROWS: usize>(block_count: usize, include_code_two: bool) -> Vec<Vec<u8>> {
        let scale_bits = [
            0x3c00_u16, 0x3555, 0xbc00, 0x3801, 0x3e00, 0xb666, 0x3c01, 0x3400,
        ];
        (0..ROWS)
            .map(|r| {
                let mut row = vec![0_u8; block_count * 34];
                for (b, block) in row.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                    let sb = scale_bits[(r + b) % scale_bits.len()];
                    block[..2].copy_from_slice(&sb.to_le_bytes());
                    for (j, byte) in block[2..].iter_mut().enumerate() {
                        *byte = if include_code_two && b == 0 && j < 4 {
                            0xff
                        } else if include_code_two && b == block_count - 1 && j >= 28 {
                            0xaa
                        } else {
                            u8::try_from((r * 37 + b * 19 + j * 11) % 256).unwrap_or(0)
                        };
                    }
                }
                row
            })
            .collect()
    }

    fn check_pq2_rows<const ROWS: usize, const FUSED: bool>(block_count: usize) {
        let act = make_activation(block_count);
        let owned_rows = make_rows::<ROWS>(block_count, true);
        let rows: [&[u8]; ROWS] = std::array::from_fn(|r| owned_rows[r].as_slice());
        let expected_scalar = portable::<ROWS, FUSED>(rows, &act).map(|v| v.map(f32::to_bits));
        let expected_1row: Option<[u32; ROWS]> = {
            let mut out = [0_u32; ROWS];
            let mut ok = true;
            for (slot, row) in out.iter_mut().zip(rows) {
                // SAFETY: `has_dotprod()` was verified by the caller.
                if let Some([v]) = unsafe { pq2_scaled_1row_asm::<FUSED>(row, &act) } {
                    *slot = v.to_bits();
                } else {
                    ok = false;
                    break;
                }
            }
            ok.then_some(out)
        };
        assert_eq!(expected_1row, expected_scalar);

        // SAFETY: `has_dotprod()` was verified and `use_sve = false` selects the NEON/DOTPROD fallback.
        let fallback = unsafe { pq2_scaled_rows_with_sve::<ROWS, FUSED>(rows, &act, false) }
            .map(|v| v.map(f32::to_bits));
        assert_eq!(
            fallback, expected_scalar,
            "fallback mismatch ROWS={ROWS} FUSED={FUSED} blocks={block_count}"
        );

        if has_sve() {
            // SAFETY: `has_dotprod()` and `has_sve()` were verified by this test.
            let sve = unsafe { pq2_scaled_rows_with_sve::<ROWS, FUSED>(rows, &act, true) }
                .map(|v| v.map(f32::to_bits));
            assert_eq!(
                sve, expected_scalar,
                "SVE mismatch ROWS={ROWS} FUSED={FUSED} blocks={block_count}"
            );
        }
    }

    #[test]
    fn pq2_sve_8_and_16_rows_match_1row_and_scalar_zero_ulp() {
        if !has_dotprod() {
            return;
        }
        for block_count in [1, 2, 3, 4, 15, 16, 17, 32, 33] {
            check_pq2_rows::<8, true>(block_count);
            check_pq2_rows::<8, false>(block_count);
            check_pq2_rows::<16, true>(block_count);
            check_pq2_rows::<16, false>(block_count);
        }
    }

    #[test]
    fn pq2_sve_rejects_nonfinite_scales_and_bad_extents() {
        if !has_dotprod() {
            return;
        }
        let act = make_activation(17);
        for bad_scale in [0x7c00_u16, 0xfc00, 0x7c01, 0x7e00, 0xffff] {
            for bad_row in [0_usize, 7, 8, 15] {
                for bad_block in [0_usize, 15, 16] {
                    let mut owned_rows = make_rows::<16>(17, true);
                    owned_rows[bad_row][bad_block * 34..bad_block * 34 + 2]
                        .copy_from_slice(&bad_scale.to_le_bytes());
                    let rows16: [&[u8]; 16] = std::array::from_fn(|r| owned_rows[r].as_slice());
                    // SAFETY: `has_dotprod()` was verified; `use_sve = false`.
                    let res16_fused =
                        unsafe { pq2_scaled_rows_with_sve::<16, true>(rows16, &act, false) };
                    assert!(res16_fused.is_none());
                    // SAFETY: `has_dotprod()` was verified; `use_sve = false`.
                    let res16_sep =
                        unsafe { pq2_scaled_rows_with_sve::<16, false>(rows16, &act, false) };
                    assert!(res16_sep.is_none());
                    if has_sve() {
                        // SAFETY: `has_dotprod()` and `has_sve()` were verified.
                        let res16_sve_fused =
                            unsafe { pq2_scaled_rows_with_sve::<16, true>(rows16, &act, true) };
                        assert!(res16_sve_fused.is_none());
                        // SAFETY: `has_dotprod()` and `has_sve()` were verified.
                        let res16_sve_sep =
                            unsafe { pq2_scaled_rows_with_sve::<16, false>(rows16, &act, true) };
                        assert!(res16_sve_sep.is_none());
                    }
                    if bad_row < 8 {
                        let rows8: [&[u8]; 8] = std::array::from_fn(|r| owned_rows[r].as_slice());
                        // SAFETY: `has_dotprod()` was verified; `use_sve = false`.
                        let res8_f =
                            unsafe { pq2_scaled_rows_with_sve::<8, true>(rows8, &act, false) };
                        assert!(res8_f.is_none());
                        if has_sve() {
                            // SAFETY: `has_dotprod()` and `has_sve()` were verified.
                            let res8_sve_nf =
                                unsafe { pq2_scaled_rows_with_sve::<8, false>(rows8, &act, true) };
                            assert!(res8_sve_nf.is_none());
                        }
                    }
                }
            }
        }
        let empty: [&[u8]; 8] = [&[]; 8];
        // SAFETY: `has_dotprod()` was verified; `use_sve = false`.
        assert!(unsafe { pq2_scaled_rows_with_sve::<8, true>(empty, &[], false) }.is_none());
        if has_sve() {
            // SAFETY: `has_dotprod()` and `has_sve()` were verified.
            assert!(unsafe { pq2_scaled_rows_with_sve::<8, true>(empty, &[], true) }.is_none());
        }
    }
}
