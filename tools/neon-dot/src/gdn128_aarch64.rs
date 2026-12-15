//! Single-pass single-token and register-resident temporal GDN kernels for 128-column Bonsai state.

use core::arch::aarch64::{
    float32x4_t, vabsq_f32, vandq_u32, vcltq_f32, vdupq_n_f32, vgetq_lane_f32, vld1q_f32,
    vminvq_u32,
};
use core::mem::MaybeUninit;

/// Cache-line-aligned L1 stack buffer holding the 2 spilled 16-float blocks (128 bytes).
#[repr(C, align(64))]
struct SpillBlocks(MaybeUninit<[[f32; 16]; 2]>);

impl SpillBlocks {
    #[inline]
    const fn uninit() -> Self {
        Self(MaybeUninit::uninit())
    }
}

macro_rules! pass1_reg_block {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $off:literal, $off32:literal) => {
        concat!(
            "prfm pldl1strm, [{pf}, #",
            $off,
            "]\n",
            "ldp q",
            $r0,
            ", q",
            $r1,
            ", [{p}, #",
            $off,
            "]\n",
            "ldp q",
            $r2,
            ", q",
            $r3,
            ", [{p}, #",
            $off32,
            "]\n",
            "fmul v",
            $r0,
            ".4s, v",
            $r0,
            ".4s, v4.4s\n",
            "fmul v",
            $r1,
            ".4s, v",
            $r1,
            ".4s, v4.4s\n",
            "fmul v",
            $r2,
            ".4s, v",
            $r2,
            ".4s, v4.4s\n",
            "fmul v",
            $r3,
            ".4s, v",
            $r3,
            ".4s, v4.4s\n",
            "ldp q5, q6, [{k}, #",
            $off,
            "]\n",
            "fmla v0.4s, v",
            $r0,
            ".4s, v5.4s\n",
            "fmla v1.4s, v",
            $r1,
            ".4s, v6.4s\n",
            "ldp q5, q6, [{k}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v",
            $r2,
            ".4s, v5.4s\n",
            "fmla v3.4s, v",
            $r3,
            ".4s, v6.4s\n",
        )
    };
}

macro_rules! pass1_spill_block {
    (
        $off:literal,
        $off16:literal,
        $off32:literal,
        $off48:literal,
        $boff:literal,
        $boff32:literal
    ) => {
        concat!(
            "prfm pldl1strm, [{pf}, #",
            $off,
            "]\n",
            "ldp q5, q6, [{p}, #",
            $off,
            "]\n",
            "fmul v5.4s, v5.4s, v4.4s\n",
            "fmul v6.4s, v6.4s, v4.4s\n",
            "stp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "ldr q7, [{k}, #",
            $off,
            "]\n",
            "fmla v0.4s, v5.4s, v7.4s\n",
            "ldr q7, [{k}, #",
            $off16,
            "]\n",
            "fmla v1.4s, v6.4s, v7.4s\n",
            "ldp q5, q6, [{p}, #",
            $off32,
            "]\n",
            "fmul v5.4s, v5.4s, v4.4s\n",
            "fmul v6.4s, v6.4s, v4.4s\n",
            "stp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
            "ldr q7, [{k}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v5.4s, v7.4s\n",
            "ldr q7, [{k}, #",
            $off48,
            "]\n",
            "fmla v3.4s, v6.4s, v7.4s\n",
        )
    };
}

macro_rules! pass2_reg_block {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $off:literal, $off32:literal) => {
        concat!(
            "ldp q5, q6, [{k}, #",
            $off,
            "]\n",
            "fmla v",
            $r0,
            ".4s, v5.4s, v4.4s\n",
            "fmla v",
            $r1,
            ".4s, v6.4s, v4.4s\n",
            "ldp q5, q6, [{q}, #",
            $off,
            "]\n",
            "fmla v0.4s, v",
            $r0,
            ".4s, v5.4s\n",
            "fmla v1.4s, v",
            $r1,
            ".4s, v6.4s\n",
            "ldp q5, q6, [{k}, #",
            $off32,
            "]\n",
            "fmla v",
            $r2,
            ".4s, v5.4s, v4.4s\n",
            "fmla v",
            $r3,
            ".4s, v6.4s, v4.4s\n",
            "ldp q5, q6, [{q}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v",
            $r2,
            ".4s, v5.4s\n",
            "fmla v3.4s, v",
            $r3,
            ".4s, v6.4s\n",
            "stnp q",
            $r0,
            ", q",
            $r1,
            ", [{s}, #",
            $off,
            "]\n",
            "stnp q",
            $r2,
            ", q",
            $r3,
            ", [{s}, #",
            $off32,
            "]\n",
        )
    };
}

macro_rules! pass2_spill_block {
    (
        $off:literal,
        $off16:literal,
        $off32:literal,
        $off48:literal,
        $boff:literal,
        $boff32:literal
    ) => {
        concat!(
            "ldp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "ldr q7, [{k}, #",
            $off,
            "]\n",
            "fmla v5.4s, v7.4s, v4.4s\n",
            "ldr q7, [{k}, #",
            $off16,
            "]\n",
            "fmla v6.4s, v7.4s, v4.4s\n",
            "stnp q5, q6, [{s}, #",
            $off,
            "]\n",
            "ldr q7, [{q}, #",
            $off,
            "]\n",
            "fmla v0.4s, v5.4s, v7.4s\n",
            "ldr q7, [{q}, #",
            $off16,
            "]\n",
            "fmla v1.4s, v6.4s, v7.4s\n",
            "ldp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
            "ldr q7, [{k}, #",
            $off32,
            "]\n",
            "fmla v5.4s, v7.4s, v4.4s\n",
            "ldr q7, [{k}, #",
            $off48,
            "]\n",
            "fmla v6.4s, v7.4s, v4.4s\n",
            "stnp q5, q6, [{s}, #",
            $off32,
            "]\n",
            "ldr q7, [{q}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v5.4s, v7.4s\n",
            "ldr q7, [{q}, #",
            $off48,
            "]\n",
            "fmla v3.4s, v6.4s, v7.4s\n",
        )
    };
}

macro_rules! gdn128_single_row_asm {
    () => {
        concat!(
            "movi v0.2d, #0\n",
            "movi v1.2d, #0\n",
            "movi v2.2d, #0\n",
            "movi v3.2d, #0\n",
            pass1_reg_block!(8, 9, 10, 11, 0, 32),
            pass1_reg_block!(12, 13, 14, 15, 64, 96),
            pass1_reg_block!(16, 17, 18, 19, 128, 160),
            pass1_reg_block!(20, 21, 22, 23, 192, 224),
            pass1_reg_block!(24, 25, 26, 27, 256, 288),
            pass1_reg_block!(28, 29, 30, 31, 320, 352),
            pass1_spill_block!(384, 400, 416, 432, 0, 32),
            pass1_spill_block!(448, 464, 480, 496, 64, 96),
            "fadd v0.4s, v0.4s, v2.4s\n",
            "fadd v1.4s, v1.4s, v3.4s\n",
            "fadd v0.4s, v0.4s, v1.4s\n",
            "faddp v0.4s, v0.4s, v0.4s\n",
            "faddp s0, v0.2s\n",
            "fmov s5, {val:w}\n",
            "fmov s6, {beta:w}\n",
            "fsub s0, s5, s0\n",
            "fmul s4, s0, s6\n",
            "dup v4.4s, v4.s[0]\n",
            "movi v0.2d, #0\n",
            "movi v1.2d, #0\n",
            "movi v2.2d, #0\n",
            "movi v3.2d, #0\n",
            pass2_reg_block!(8, 9, 10, 11, 0, 32),
            pass2_reg_block!(12, 13, 14, 15, 64, 96),
            pass2_reg_block!(16, 17, 18, 19, 128, 160),
            pass2_reg_block!(20, 21, 22, 23, 192, 224),
            pass2_reg_block!(24, 25, 26, 27, 256, 288),
            pass2_reg_block!(28, 29, 30, 31, 320, 352),
            pass2_spill_block!(384, 400, 416, 432, 0, 32),
            pass2_spill_block!(448, 464, 480, 496, 64, 96),
            "fadd v0.4s, v0.4s, v2.4s\n",
            "fadd v1.4s, v1.4s, v3.4s\n",
            "fadd v0.4s, v0.4s, v1.4s\n",
            "faddp v0.4s, v0.4s, v0.4s\n",
            "faddp s0, v0.2s\n",
        )
    };
}

macro_rules! temporal_prologue_reg_block {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $off:literal, $off32:literal) => {
        concat!(
            "prfm pldl1strm, [{pf}, #",
            $off,
            "]\n",
            "ldp q",
            $r0,
            ", q",
            $r1,
            ", [{p}, #",
            $off,
            "]\n",
            "ldp q",
            $r2,
            ", q",
            $r3,
            ", [{p}, #",
            $off32,
            "]\n",
        )
    };
}

macro_rules! temporal_prologue_spill_block {
    ($off:literal, $off32:literal, $boff:literal, $boff32:literal) => {
        concat!(
            "prfm pldl1strm, [{pf}, #",
            $off,
            "]\n",
            "ldp q5, q6, [{p}, #",
            $off,
            "]\n",
            "stp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "ldp q5, q6, [{p}, #",
            $off32,
            "]\n",
            "stp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
        )
    };
}

macro_rules! temporal_pass1_reg_block {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $off:literal, $off32:literal) => {
        concat!(
            "fmul v",
            $r0,
            ".4s, v",
            $r0,
            ".4s, v4.4s\n",
            "fmul v",
            $r1,
            ".4s, v",
            $r1,
            ".4s, v4.4s\n",
            "fmul v",
            $r2,
            ".4s, v",
            $r2,
            ".4s, v4.4s\n",
            "fmul v",
            $r3,
            ".4s, v",
            $r3,
            ".4s, v4.4s\n",
            "ldp q5, q6, [{k}, #",
            $off,
            "]\n",
            "fmla v0.4s, v",
            $r0,
            ".4s, v5.4s\n",
            "fmla v1.4s, v",
            $r1,
            ".4s, v6.4s\n",
            "ldp q5, q6, [{k}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v",
            $r2,
            ".4s, v5.4s\n",
            "fmla v3.4s, v",
            $r3,
            ".4s, v6.4s\n",
        )
    };
}

macro_rules! temporal_pass1_spill_block {
    (
        $off:literal,
        $off16:literal,
        $off32:literal,
        $off48:literal,
        $boff:literal,
        $boff32:literal
    ) => {
        concat!(
            "ldp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "fmul v5.4s, v5.4s, v4.4s\n",
            "fmul v6.4s, v6.4s, v4.4s\n",
            "stp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "ldr q7, [{k}, #",
            $off,
            "]\n",
            "fmla v0.4s, v5.4s, v7.4s\n",
            "ldr q7, [{k}, #",
            $off16,
            "]\n",
            "fmla v1.4s, v6.4s, v7.4s\n",
            "ldp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
            "fmul v5.4s, v5.4s, v4.4s\n",
            "fmul v6.4s, v6.4s, v4.4s\n",
            "stp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
            "ldr q7, [{k}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v5.4s, v7.4s\n",
            "ldr q7, [{k}, #",
            $off48,
            "]\n",
            "fmla v3.4s, v6.4s, v7.4s\n",
        )
    };
}

macro_rules! temporal_pass2_reg_block {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $off:literal, $off32:literal) => {
        concat!(
            "ldp q5, q6, [{k}, #",
            $off,
            "]\n",
            "fmla v",
            $r0,
            ".4s, v5.4s, v4.4s\n",
            "fmla v",
            $r1,
            ".4s, v6.4s, v4.4s\n",
            "ldp q5, q6, [{q}, #",
            $off,
            "]\n",
            "fmla v0.4s, v",
            $r0,
            ".4s, v5.4s\n",
            "fmla v1.4s, v",
            $r1,
            ".4s, v6.4s\n",
            "ldp q5, q6, [{k}, #",
            $off32,
            "]\n",
            "fmla v",
            $r2,
            ".4s, v5.4s, v4.4s\n",
            "fmla v",
            $r3,
            ".4s, v6.4s, v4.4s\n",
            "ldp q5, q6, [{q}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v",
            $r2,
            ".4s, v5.4s\n",
            "fmla v3.4s, v",
            $r3,
            ".4s, v6.4s\n",
        )
    };
}

macro_rules! temporal_pass2_spill_block {
    (
        $off:literal,
        $off16:literal,
        $off32:literal,
        $off48:literal,
        $boff:literal,
        $boff32:literal
    ) => {
        concat!(
            "ldp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "ldr q7, [{k}, #",
            $off,
            "]\n",
            "fmla v5.4s, v7.4s, v4.4s\n",
            "ldr q7, [{k}, #",
            $off16,
            "]\n",
            "fmla v6.4s, v7.4s, v4.4s\n",
            "stp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "ldr q7, [{q}, #",
            $off,
            "]\n",
            "fmla v0.4s, v5.4s, v7.4s\n",
            "ldr q7, [{q}, #",
            $off16,
            "]\n",
            "fmla v1.4s, v6.4s, v7.4s\n",
            "ldp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
            "ldr q7, [{k}, #",
            $off32,
            "]\n",
            "fmla v5.4s, v7.4s, v4.4s\n",
            "ldr q7, [{k}, #",
            $off48,
            "]\n",
            "fmla v6.4s, v7.4s, v4.4s\n",
            "stp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
            "ldr q7, [{q}, #",
            $off32,
            "]\n",
            "fmla v2.4s, v5.4s, v7.4s\n",
            "ldr q7, [{q}, #",
            $off48,
            "]\n",
            "fmla v3.4s, v6.4s, v7.4s\n",
        )
    };
}

macro_rules! temporal_epilogue_reg_block {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $off:literal, $off32:literal) => {
        concat!(
            "stnp q",
            $r0,
            ", q",
            $r1,
            ", [{s}, #",
            $off,
            "]\n",
            "stnp q",
            $r2,
            ", q",
            $r3,
            ", [{s}, #",
            $off32,
            "]\n",
        )
    };
}

macro_rules! temporal_epilogue_spill_block {
    ($off:literal, $off32:literal, $boff:literal, $boff32:literal) => {
        concat!(
            "ldp q5, q6, [{buf}, #",
            $boff,
            "]\n",
            "stnp q5, q6, [{s}, #",
            $off,
            "]\n",
            "ldp q5, q6, [{buf}, #",
            $boff32,
            "]\n",
            "stnp q5, q6, [{s}, #",
            $off32,
            "]\n",
        )
    };
}

macro_rules! gdn128_temporal_row_asm {
    () => {
        concat!(
            temporal_prologue_reg_block!(8, 9, 10, 11, 0, 32),
            temporal_prologue_reg_block!(12, 13, 14, 15, 64, 96),
            temporal_prologue_reg_block!(16, 17, 18, 19, 128, 160),
            temporal_prologue_reg_block!(20, 21, 22, 23, 192, 224),
            temporal_prologue_reg_block!(24, 25, 26, 27, 256, 288),
            temporal_prologue_reg_block!(28, 29, 30, 31, 320, 352),
            temporal_prologue_spill_block!(384, 416, 0, 32),
            temporal_prologue_spill_block!(448, 480, 64, 96),
            "1:\n",
            "ldr {k}, [{kp}], #8\n",
            "ldr s4, [{dp}], #4\n",
            "dup v4.4s, v4.s[0]\n",
            "movi v0.2d, #0\n",
            "movi v1.2d, #0\n",
            "movi v2.2d, #0\n",
            "movi v3.2d, #0\n",
            temporal_pass1_reg_block!(8, 9, 10, 11, 0, 32),
            temporal_pass1_reg_block!(12, 13, 14, 15, 64, 96),
            temporal_pass1_reg_block!(16, 17, 18, 19, 128, 160),
            temporal_pass1_reg_block!(20, 21, 22, 23, 192, 224),
            temporal_pass1_reg_block!(24, 25, 26, 27, 256, 288),
            temporal_pass1_reg_block!(28, 29, 30, 31, 320, 352),
            temporal_pass1_spill_block!(384, 400, 416, 432, 0, 32),
            temporal_pass1_spill_block!(448, 464, 480, 496, 64, 96),
            "fadd v0.4s, v0.4s, v2.4s\n",
            "fadd v1.4s, v1.4s, v3.4s\n",
            "fadd v0.4s, v0.4s, v1.4s\n",
            "faddp v0.4s, v0.4s, v0.4s\n",
            "faddp s0, v0.2s\n",
            "ldr s5, [{vp}], #4\n",
            "ldr s6, [{bp}], #4\n",
            "fsub s0, s5, s0\n",
            "fmul s4, s0, s6\n",
            "dup v4.4s, v4.s[0]\n",
            "movi v0.2d, #0\n",
            "movi v1.2d, #0\n",
            "movi v2.2d, #0\n",
            "movi v3.2d, #0\n",
            "ldr {q}, [{qp}], #8\n",
            temporal_pass2_reg_block!(8, 9, 10, 11, 0, 32),
            temporal_pass2_reg_block!(12, 13, 14, 15, 64, 96),
            temporal_pass2_reg_block!(16, 17, 18, 19, 128, 160),
            temporal_pass2_reg_block!(20, 21, 22, 23, 192, 224),
            temporal_pass2_reg_block!(24, 25, 26, 27, 256, 288),
            temporal_pass2_reg_block!(28, 29, 30, 31, 320, 352),
            temporal_pass2_spill_block!(384, 400, 416, 432, 0, 32),
            temporal_pass2_spill_block!(448, 464, 480, 496, 64, 96),
            "fadd v0.4s, v0.4s, v2.4s\n",
            "fadd v1.4s, v1.4s, v3.4s\n",
            "fadd v0.4s, v0.4s, v1.4s\n",
            "faddp v0.4s, v0.4s, v0.4s\n",
            "faddp s0, v0.2s\n",
            "str s0, [{op}], #4\n",
            "subs {cnt}, {cnt}, #1\n",
            "b.ne 1b\n",
            temporal_epilogue_reg_block!(8, 9, 10, 11, 0, 32),
            temporal_epilogue_reg_block!(12, 13, 14, 15, 64, 96),
            temporal_epilogue_reg_block!(16, 17, 18, 19, 128, 160),
            temporal_epilogue_reg_block!(20, 21, 22, 23, 192, 224),
            temporal_epilogue_reg_block!(24, 25, 26, 27, 256, 288),
            temporal_epilogue_reg_block!(28, 29, 30, 31, 320, 352),
            temporal_epilogue_spill_block!(384, 416, 0, 32),
            temporal_epilogue_spill_block!(448, 480, 64, 96),
        )
    };
}

#[inline]
#[target_feature(enable = "neon")]
fn prefetch_row_strm(row: &[f32; 128]) {
    let ptr = row.as_ptr();
    // SAFETY: `row` covers 512 bytes (8 cache lines); `prfm` is architecturally non-faulting.
    unsafe {
        core::arch::asm!(
            "prfm pldl1strm, [{p}, #0]",
            "prfm pldl1strm, [{p}, #64]",
            "prfm pldl1strm, [{p}, #128]",
            "prfm pldl1strm, [{p}, #192]",
            "prfm pldl1strm, [{p}, #256]",
            "prfm pldl1strm, [{p}, #320]",
            "prfm pldl1strm, [{p}, #384]",
            "prfm pldl1strm, [{p}, #448]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
}

/// Processes one 128-column row in a single pass over `previous` by holding
/// 6 of 8 decayed blocks (24 NEON registers) in registers and 2 blocks (128 bytes)
/// in an aligned L1 stack buffer, writing `target` once via `stnp`.
#[expect(
    clippy::too_many_arguments,
    reason = "Keep single-row 128-col operands, lookahead prefetch, and aligned L1 buffer explicit."
)]
#[inline]
#[target_feature(enable = "neon")]
fn step_row(
    previous: &[f32; 128],
    target: &mut [f32; 128],
    key: &[f32; 128],
    query: &[f32; 128],
    prefetch_prev: &[f32; 128],
    decay: f32,
    value: f32,
    beta: f32,
    buf: &mut SpillBlocks,
) -> f32 {
    let decays = vdupq_n_f32(decay);
    let q_out: float32x4_t;
    // SAFETY: `previous`, `target`, `key`, `query`, and `prefetch_prev` each cover 512 bytes,
    // `buf` covers 128 bytes, `target` is an exclusive mutable borrow, and every clobbered
    // SIMD register is declared.
    unsafe {
        core::arch::asm!(
            gdn128_single_row_asm!(),
            p = in(reg) previous.as_ptr(),
            s = in(reg) target.as_mut_ptr(),
            k = in(reg) key.as_ptr(),
            q = in(reg) query.as_ptr(),
            pf = in(reg) prefetch_prev.as_ptr(),
            buf = in(reg) buf.0.as_mut_ptr(),
            val = in(reg) value.to_bits(),
            beta = in(reg) beta.to_bits(),
            inout("v4") decays => _,
            out("v0") q_out,
            out("v1") _,
            out("v2") _,
            out("v3") _,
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
            options(nostack, preserves_flags),
        );
    }
    vgetq_lane_f32::<0>(q_out)
}

/// Only unpublished rows enter this helper. Keep all eight row outputs
/// packed through the one finite check at the eight-row publication boundary.
#[allow(
    dead_code,
    reason = "Used by tools/neon-dot/src/aarch64.rs decode path; unused when mounted from lib.rs."
)]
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
    let mut buf = SpillBlocks::uninit();
    prefetch_row_strm(&previous[1]);
    let mut outputs = [0.0_f32; 8];
    for (row, (((prev_row, state_row), &value), out_slot)) in previous
        .iter()
        .zip(states.iter_mut())
        .zip(&values)
        .zip(&mut outputs)
        .enumerate()
    {
        let prefetch_prev = &previous[(row + 2).min(7)];
        *out_slot = step_row(
            prev_row,
            state_row,
            key,
            query,
            prefetch_prev,
            decay,
            value,
            beta,
            &mut buf,
        );
    }

    // SAFETY: `outputs[0..4]` holds 4 initialized `f32` values.
    let low = unsafe { vld1q_f32(outputs.as_ptr()) };
    // SAFETY: `outputs[4..8]` holds 4 initialized `f32` values.
    let high = unsafe { vld1q_f32(outputs[4..].as_ptr()) };
    let limit = vdupq_n_f32(f32::INFINITY);
    let finite = vandq_u32(
        vcltq_f32(vabsq_f32(low), limit),
        vcltq_f32(vabsq_f32(high), limit),
    );
    if vminvq_u32(finite) == 0 {
        return None;
    }
    Some(outputs)
}

#[inline]
#[target_feature(enable = "neon")]
fn all_finite_slice(values: &[f32]) -> bool {
    let limit = vdupq_n_f32(f32::INFINITY);
    let mut mask = vcltq_f32(vdupq_n_f32(0.0), limit);
    let (chunks, tail) = values.as_chunks::<4>();
    for chunk in chunks {
        // SAFETY: `chunk` is a valid 4-element `f32` array covering 16 bytes.
        let vec = unsafe { vld1q_f32(chunk.as_ptr()) };
        mask = vandq_u32(mask, vcltq_f32(vabsq_f32(vec), limit));
    }
    if vminvq_u32(mask) == 0 {
        return false;
    }
    tail.iter().all(|value| value.is_finite())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep immutable source, final state, token pointer tables, and raw dot output explicit."
)]
#[inline]
#[target_feature(enable = "neon")]
fn step_temporal_row(
    previous: &[f32; 128],
    target: &mut [f32; 128],
    prefetch_prev: &[f32; 128],
    key_ptrs: &[*const f32],
    query_ptrs: &[*const f32],
    row_vals: &[f32],
    decays: &[f32],
    betas: &[f32],
    row_dots: &mut [f32],
    buf: &mut SpillBlocks,
) {
    let tokens = key_ptrs.len();
    // SAFETY: Callers validate `tokens >= 1`, all pointer tables and per-token slices
    // have length `tokens`, every `key`/`query` pointer covers 512 bytes, `previous`,
    // `target`, and `prefetch_prev` cover 512 bytes, `buf` covers 128 bytes, and `target`
    // and `row_dots` are exclusive mutable borrows.
    unsafe {
        core::arch::asm!(
            gdn128_temporal_row_asm!(),
            kp = inout(reg) key_ptrs.as_ptr() => _,
            qp = inout(reg) query_ptrs.as_ptr() => _,
            vp = inout(reg) row_vals.as_ptr() => _,
            dp = inout(reg) decays.as_ptr() => _,
            bp = inout(reg) betas.as_ptr() => _,
            op = inout(reg) row_dots.as_mut_ptr() => _,
            cnt = inout(reg) tokens => _,
            k = inout(reg) 0_usize => _,
            q = inout(reg) 0_usize => _,
            p = in(reg) previous.as_ptr(),
            s = in(reg) target.as_mut_ptr(),
            pf = in(reg) prefetch_prev.as_ptr(),
            buf = in(reg) buf.0.as_mut_ptr(),
            out("v0") _,
            out("v1") _,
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
            options(nostack),
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep validated head slices, per-token tables, and stack/heap scratch explicit."
)]
#[target_feature(enable = "neon")]
fn run_temporal_head_neon(
    previous: &[[f32; 128]],
    states: &mut [[f32; 128]],
    key_ptrs: &[*const f32],
    query_ptrs: &[*const f32],
    decays: &[f32],
    values: &[&[f32]],
    betas: &[f32],
    scale: f32,
    row_vals: &mut [f32],
    group_dots: &mut [f32],
    output: &mut [f32],
) -> usize {
    let rows = previous.len();
    let tokens = key_ptrs.len();
    let mut buf = SpillBlocks::uninit();
    if rows > 1 {
        prefetch_row_strm(&previous[1]);
    }
    let mut completed = 0_usize;
    for (group_idx, state_group) in states.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let base_row = group_idx * 8;
        for (sub, state_row) in state_group.iter_mut().enumerate() {
            let row = base_row + sub;
            for (val_dst, value_row) in row_vals.iter_mut().zip(values) {
                *val_dst = value_row[row];
            }
            let prefetch_prev = &previous[(row + 2).min(rows - 1)];
            let row_dots = &mut group_dots[sub * tokens..(sub + 1) * tokens];
            step_temporal_row(
                &previous[row],
                state_row,
                prefetch_prev,
                key_ptrs,
                query_ptrs,
                row_vals,
                decays,
                betas,
                row_dots,
                &mut buf,
            );
            if !all_finite_slice(row_dots) {
                return completed;
            }
        }
        for (token, out_row) in output.chunks_exact_mut(rows).enumerate() {
            for (sub, out_slot) in out_row[base_row..base_row + 8].iter_mut().enumerate() {
                *out_slot = group_dots[sub * tokens + token] * scale;
            }
        }
        completed += 8;
    }
    completed
}

/// Steps an admitted 128-column provisional head across all `keys.len()` tokens,
/// keeping 6 blocks in NEON registers and 2 blocks in an aligned L1 stack buffer
/// across tokens, and writing each final state row once via `stnp`.
#[allow(
    dead_code,
    reason = "Used by tools/neon-dot/src/lib.rs temporal wrapper; unused when mounted from aarch64.rs."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Keep immutable source, provisional state and output, and per-token operands explicit."
)]
pub(super) fn step_temporal_head(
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
    let tokens = keys.len();
    if tokens == 0
        || queries.len() != tokens
        || decays.len() != tokens
        || values.len() != tokens
        || betas.len() != tokens
    {
        return None;
    }
    let rows = values[0].len();
    if rows == 0
        || !rows.is_multiple_of(8)
        || rows.checked_mul(128) != Some(previous.len())
        || states.len() != previous.len()
        || tokens.checked_mul(rows) != Some(output.len())
        || keys.iter().any(|k| k.len() != 128)
        || queries.iter().any(|q| q.len() != 128)
        || values.iter().any(|v| v.len() != rows)
    {
        return None;
    }
    let prev_rows = previous.as_chunks::<128>().0;
    let state_rows = states.as_chunks_mut::<128>().0;
    if tokens <= 64 {
        let mut key_ptrs = [core::ptr::null::<f32>(); 64];
        let mut query_ptrs = [core::ptr::null::<f32>(); 64];
        for ((k_dst, k_src), (q_dst, q_src)) in key_ptrs[..tokens]
            .iter_mut()
            .zip(keys)
            .zip(query_ptrs[..tokens].iter_mut().zip(queries))
        {
            *k_dst = k_src.as_ptr();
            *q_dst = q_src.as_ptr();
        }
        let mut row_vals = [0.0_f32; 64];
        let mut group_dots = [0.0_f32; 8 * 64];
        // SAFETY: ARMv8-A supplies baseline NEON, all slice geometries and lengths
        // match `tokens` and `rows`, and `state_rows` and `output` are exclusive.
        let completed = unsafe {
            run_temporal_head_neon(
                prev_rows,
                state_rows,
                &key_ptrs[..tokens],
                &query_ptrs[..tokens],
                decays,
                values,
                betas,
                scale,
                &mut row_vals[..tokens],
                &mut group_dots[..8 * tokens],
                output,
            )
        };
        return Some(completed);
    }
    let key_ptrs: Vec<*const f32> = keys.iter().map(|k| k.as_ptr()).collect();
    let query_ptrs: Vec<*const f32> = queries.iter().map(|q| q.as_ptr()).collect();
    let mut row_vals = vec![0.0_f32; tokens];
    let mut group_dots = vec![0.0_f32; 8 * tokens];
    // SAFETY: ARMv8-A supplies baseline NEON, all slice geometries and lengths
    // match `tokens` and `rows`, and `state_rows` and `output` are exclusive.
    let completed = unsafe {
        run_temporal_head_neon(
            prev_rows,
            state_rows,
            &key_ptrs,
            &query_ptrs,
            decays,
            values,
            betas,
            scale,
            &mut row_vals,
            &mut group_dots,
            output,
        )
    };
    Some(completed)
}
