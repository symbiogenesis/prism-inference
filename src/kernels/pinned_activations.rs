//! Safe scalar and NEON reproduction of pinned Windows ARM64 graph activation arithmetic.
//!
//! Reference: Prism `73bfe6cc485554822f80c473a3c0c4f25e80f41b`,
//! `ggml/src/ggml-cpu/vec.h` and `vec.cpp`. Upstream MIT terms are retained in
//! `PRISM-LICENSE.txt`.

#![expect(
    clippy::redundant_pub_crate,
    reason = "Keep graph-only activation helpers crate scoped while satisfying unreachable_pub."
)]

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
use fearless_simd::{Neon, f32x4, prelude::*, u32x4};

use crate::{Result, invalid};

// Reproduce the pinned ggml_v_expf NEON instructions lane by lane. Explicit
// mul_add retains their single rounding; bit arithmetic mirrors uint32 lanes.
// Scalar tails deliberately continue to call the ordinary exp implementation.
pub(super) fn vector_exp(value: f32) -> f32 {
    let z = value.mul_add(f32::from_bits(0x3fb8_aa3b), 12_582_912.0);
    let n = z - 12_582_912.0;
    let remainder = (-n).mul_add(f32::from_bits(0x3f31_7200), value);
    let remainder = (-n).mul_add(f32::from_bits(0x35bf_be8e), remainder);
    let exponent = z.to_bits().wrapping_shl(23);
    let k = f32::from_bits(exponent.wrapping_add(1.0_f32.to_bits()));
    let square = remainder * remainder;
    let inner = f32::from_bits(0x3c07_2010)
        .mul_add(remainder, f32::from_bits(0x3d2b_9f17))
        .mul_add(
            square,
            f32::from_bits(0x3e2a_af33).mul_add(remainder, f32::from_bits(0x3eff_fedb)),
        );
    let polynomial = inner.mul_add(square, f32::from_bits(0x3f7f_fff6) * remainder);
    if n.abs() > 126.0 {
        let shift = if n <= 0.0 { 0x8200_0000_u32 } else { 0 };
        let s1 = f32::from_bits(shift.wrapping_add(0x7f00_0000));
        if n.abs() > 192.0 {
            s1 * s1
        } else {
            let s2 = f32::from_bits(exponent.wrapping_sub(shift));
            s2.mul_add(polynomial, s2) * s1
        }
    } else {
        polynomial.mul_add(k, k)
    }
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
pub(super) fn vector_exp_x4(neon: Neon, value: f32x4<Neon>) -> f32x4<Neon> {
    let magic = f32x4::splat(neon, 12_582_912.0);
    let z = value.mul_add(f32x4::splat(neon, f32::from_bits(0x3fb8_aa3b)), magic);
    let n = z - magic;
    let neg_n = -n;
    let remainder = neg_n.mul_add(f32x4::splat(neon, f32::from_bits(0x3f31_7200)), value);
    let remainder = neg_n.mul_add(f32x4::splat(neon, f32::from_bits(0x35bf_be8e)), remainder);
    let exponent = z.bitcast::<u32x4<Neon>>() << 23;
    let k = (exponent + u32x4::splat(neon, 1.0_f32.to_bits())).bitcast::<f32x4<Neon>>();
    let square = remainder * remainder;
    let inner = f32x4::splat(neon, f32::from_bits(0x3c07_2010))
        .mul_add(remainder, f32x4::splat(neon, f32::from_bits(0x3d2b_9f17)))
        .mul_add(
            square,
            f32x4::splat(neon, f32::from_bits(0x3e2a_af33))
                .mul_add(remainder, f32x4::splat(neon, f32::from_bits(0x3eff_fedb))),
        );
    let polynomial = inner.mul_add(
        square,
        f32x4::splat(neon, f32::from_bits(0x3f7f_fff6)) * remainder,
    );
    let abs_n = n.abs();
    let gt_126 = abs_n.simd_gt(f32x4::splat(neon, 126.0));
    if gt_126.any_true() {
        let shift = n
            .simd_le(f32x4::splat(neon, 0.0))
            .select(u32x4::splat(neon, 0x8200_0000), u32x4::splat(neon, 0));
        let s1 = (shift + u32x4::splat(neon, 0x7f00_0000)).bitcast::<f32x4<Neon>>();
        let s2 = (exponent - shift).bitcast::<f32x4<Neon>>();
        let scaled = abs_n
            .simd_gt(f32x4::splat(neon, 192.0))
            .select(s1 * s1, s2.mul_add(polynomial, s2) * s1);
        gt_126.select(scaled, polynomial.mul_add(k, k))
    } else {
        polynomial.mul_add(k, k)
    }
}

fn denominator(value: f32, vectorized: bool) -> f32 {
    1.0 + if vectorized {
        vector_exp(0.0 - value)
    } else {
        (-value).exp()
    }
}

/// Applies the pinned native `SiLU` row contract without allocating.
pub(crate) fn silu_in_place(values: &mut [f32]) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(neon) = fearless_simd::Level::baseline().as_neon() {
        let zero = f32x4::splat(neon, 0.0);
        let one = f32x4::splat(neon, 1.0);
        let (chunks, tail) = values.as_chunks_mut::<4>();
        for chunk in chunks {
            let v = f32x4::from_slice(neon, chunk);
            (v / (one + vector_exp_x4(neon, zero - v))).store_slice(chunk);
        }
        for value in tail {
            *value /= denominator(*value, false);
        }
        return;
    }
    let vectorized = values.len() / 4 * 4;
    for (index, value) in values.iter_mut().enumerate() {
        *value /= denominator(*value, index < vectorized);
    }
}

/// Applies the pinned native `SwiGLU` row contract to the up projection.
///
/// # Errors
/// Rejects unequal row lengths before changing the up projection.
pub(crate) fn swiglu_in_place(gate: &[f32], up: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() {
        return Err(invalid("pinned SwiGLU requires matching gate and up rows"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(neon) = fearless_simd::Level::baseline().as_neon() {
        let zero = f32x4::splat(neon, 0.0);
        let one = f32x4::splat(neon, 1.0);
        let (gate_chunks, gate_tail) = gate.as_chunks::<4>();
        let (up_chunks, up_tail) = up.as_chunks_mut::<4>();
        for (g_chunk, u_chunk) in gate_chunks.iter().zip(up_chunks) {
            let g = f32x4::from_slice(neon, g_chunk);
            let u = f32x4::from_slice(neon, u_chunk);
            // The compiled pinned SwiGLU reassociates the numerator before division.
            ((g * u) / (one + vector_exp_x4(neon, zero - g))).store_slice(u_chunk);
        }
        for (&gate, up) in gate_tail.iter().zip(up_tail) {
            *up = (gate * *up) / denominator(gate, false);
        }
        return Ok(());
    }
    let vectorized = gate.len() / 4 * 4;
    for (index, (&gate, up)) in gate.iter().zip(up).enumerate() {
        // The compiled pinned SwiGLU reassociates the numerator before division.
        *up = (gate * *up) / denominator(gate, index < vectorized);
    }
    Ok(())
}

/// Applies the pinned native `SwiGLU` row contract into existing output storage.
///
/// # Errors
/// Rejects unequal row lengths before changing the output.
pub(crate) fn swiglu_into(gate: &[f32], up: &[f32], output: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() || gate.len() != output.len() {
        return Err(invalid(
            "pinned SwiGLU requires matching input and output rows",
        ));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(neon) = fearless_simd::Level::baseline().as_neon() {
        let zero = f32x4::splat(neon, 0.0);
        let one = f32x4::splat(neon, 1.0);
        let (gate_chunks, gate_tail) = gate.as_chunks::<4>();
        let (up_chunks, up_tail) = up.as_chunks::<4>();
        let (out_chunks, out_tail) = output.as_chunks_mut::<4>();
        for ((g_chunk, u_chunk), o_chunk) in gate_chunks.iter().zip(up_chunks).zip(out_chunks) {
            let g = f32x4::from_slice(neon, g_chunk);
            let u = f32x4::from_slice(neon, u_chunk);
            ((g * u) / (one + vector_exp_x4(neon, zero - g))).store_slice(o_chunk);
        }
        for ((&gate, &up), output) in gate_tail.iter().zip(up_tail).zip(out_tail) {
            *output = (gate * up) / denominator(gate, false);
        }
        return Ok(());
    }
    let vectorized = gate.len() / 4 * 4;
    for (index, ((&gate, &up), output)) in gate.iter().zip(up).zip(output).enumerate() {
        *output = (gate * up) / denominator(gate, index < vectorized);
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
#[inline]
fn transpose_4x4(
    r0: f32x4<Neon>,
    r1: f32x4<Neon>,
    r2: f32x4<Neon>,
    r3: f32x4<Neon>,
) -> [f32x4<Neon>; 4] {
    let t0 = r0.zip_low(r2);
    let t1 = r0.zip_high(r2);
    let t2 = r1.zip_low(r3);
    let t3 = r1.zip_high(r3);
    [
        t0.zip_low(t2),
        t0.zip_high(t2),
        t1.zip_low(t3),
        t1.zip_high(t3),
    ]
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn hadamard_16_rms_norm_step<const PINNED: bool>(
    neon: Neon,
    in_block: &[f32],
    w_block: &[f32],
    scale_vec: f32x4<Neon>,
    signs: Option<&[f32]>,
    norm_out: Option<&mut [f32]>,
) -> (
    [f32x4<Neon>; 4],
    fearless_simd::mask32x4<Neon>,
    fearless_simd::mask32x4<Neon>,
) {
    let x0 = f32x4::from_slice(neon, &in_block[0..4]);
    let x1 = f32x4::from_slice(neon, &in_block[4..8]);
    let x2 = f32x4::from_slice(neon, &in_block[8..12]);
    let x3 = f32x4::from_slice(neon, &in_block[12..16]);
    let w0 = f32x4::from_slice(neon, &w_block[0..4]);
    let w1 = f32x4::from_slice(neon, &w_block[4..8]);
    let w2 = f32x4::from_slice(neon, &w_block[8..12]);
    let w3 = f32x4::from_slice(neon, &w_block[12..16]);
    let (n0, n1, n2, n3) = if PINNED {
        (
            (x0 * w0) * scale_vec,
            (x1 * w1) * scale_vec,
            (x2 * w2) * scale_vec,
            (x3 * w3) * scale_vec,
        )
    } else {
        (
            (x0 * scale_vec) * w0,
            (x1 * scale_vec) * w1,
            (x2 * scale_vec) * w2,
            (x3 * scale_vec) * w3,
        )
    };
    if let Some(dst) = norm_out {
        n0.store_slice(&mut dst[0..4]);
        n1.store_slice(&mut dst[4..8]);
        n2.store_slice(&mut dst[8..12]);
        n3.store_slice(&mut dst[12..16]);
    }
    let norm_finite = n0.is_finite() & n1.is_finite() & n2.is_finite() & n3.is_finite();
    let (r0, r1, r2, r3) = signs.map_or((n0, n1, n2, n3), |s| {
        (
            n0 * f32x4::from_slice(neon, &s[0..4]),
            n1 * f32x4::from_slice(neon, &s[4..8]),
            n2 * f32x4::from_slice(neon, &s[8..12]),
            n3 * f32x4::from_slice(neon, &s[12..16]),
        )
    });
    let had_finite = r0.is_finite() & r1.is_finite() & r2.is_finite() & r3.is_finite();
    let [a0, a1, a2, a3] = transpose_4x4(r0, r1, r2, r3);
    let (b0, b1, b2, b3) = (a0 + a1, a0 - a1, a2 + a3, a2 - a3);
    let [v0, v1, v2, v3] = transpose_4x4(b0 + b2, b1 + b3, b0 - b2, b1 - b3);
    let (c0, c1, c2, c3) = (v0 + v1, v0 - v1, v2 + v3, v2 - v3);
    (
        [c0 + c2, c1 + c3, c0 - c2, c1 - c3],
        norm_finite,
        had_finite,
    )
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::too_many_lines,
    reason = "Single-pass NEON RMSNorm + sign + 10-stage WHT-1024 stays L1D-resident in one 4 KiB stack block."
)]
fn rms_norm_sign_wht_1024_neon<const PINNED: bool>(
    neon: Neon,
    input: &[f32; 1024],
    weight: &[f32; 1024],
    rms_scale: f32,
    signs: Option<&[f32; 1024]>,
    mut norm_out: Option<&mut [f32; 1024]>,
    buf: &mut [f32; 1024],
) -> Result<()> {
    let scale_vec = f32x4::splat(neon, rms_scale);
    let norm = f32x4::splat(neon, 0.03125_f32);
    let mut norm_finite = f32x4::splat(neon, 0.0).is_finite();
    let mut had_finite = norm_finite;
    let mut out_finite = norm_finite;

    for (block_idx, ((in_block, w_block), out_block)) in input
        .as_chunks::<64>()
        .0
        .iter()
        .zip(weight.as_chunks::<64>().0)
        .zip(buf.as_chunks_mut::<64>().0)
        .enumerate()
    {
        let s_block = signs.map(|s| &s[block_idx * 64..(block_idx + 1) * 64]);
        let mut n_block = norm_out
            .as_deref_mut()
            .map(|n| &mut n[block_idx * 64..(block_idx + 1) * 64]);
        let (q0, nf0, f0) = hadamard_16_rms_norm_step::<PINNED>(
            neon,
            &in_block[0..16],
            &w_block[0..16],
            scale_vec,
            s_block.map(|s| &s[0..16]),
            n_block.as_deref_mut().map(|n| &mut n[0..16]),
        );
        let (q1, nf1, f1) = hadamard_16_rms_norm_step::<PINNED>(
            neon,
            &in_block[16..32],
            &w_block[16..32],
            scale_vec,
            s_block.map(|s| &s[16..32]),
            n_block.as_deref_mut().map(|n| &mut n[16..32]),
        );
        let (q2, nf2, f2) = hadamard_16_rms_norm_step::<PINNED>(
            neon,
            &in_block[32..48],
            &w_block[32..48],
            scale_vec,
            s_block.map(|s| &s[32..48]),
            n_block.as_deref_mut().map(|n| &mut n[32..48]),
        );
        let (q3, nf3, f3) = hadamard_16_rms_norm_step::<PINNED>(
            neon,
            &in_block[48..64],
            &w_block[48..64],
            scale_vec,
            s_block.map(|s| &s[48..64]),
            n_block.as_deref_mut().map(|n| &mut n[48..64]),
        );
        norm_finite &= nf0 & nf1 & nf2 & nf3;
        had_finite &= f0 & f1 & f2 & f3;
        for i in 0..4 {
            let b0 = q0[i] + q1[i];
            let b1 = q0[i] - q1[i];
            let b2 = q2[i] + q3[i];
            let b3 = q2[i] - q3[i];
            let base = i * 4;
            (b0 + b2).store_slice(&mut out_block[base..base + 4]);
            (b1 + b3).store_slice(&mut out_block[16 + base..20 + base]);
            (b0 - b2).store_slice(&mut out_block[32 + base..36 + base]);
            (b1 - b3).store_slice(&mut out_block[48 + base..52 + base]);
        }
    }
    if !(norm_finite & had_finite).all_true() {
        return Err(invalid("nonfinite tensor or activation value"));
    }

    for quarter in buf.as_chunks_mut::<256>().0 {
        let (first_half, second_half) = quarter.split_at_mut(128);
        let (q0, q1) = first_half.split_at_mut(64);
        let (q2, q3) = second_half.split_at_mut(64);
        for (((c0, c1), c2), c3) in q0
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(q1.as_chunks_mut::<4>().0)
            .zip(q2.as_chunks_mut::<4>().0)
            .zip(q3.as_chunks_mut::<4>().0)
        {
            let v0 = f32x4::from_slice(neon, c0);
            let v1 = f32x4::from_slice(neon, c1);
            let v2 = f32x4::from_slice(neon, c2);
            let v3 = f32x4::from_slice(neon, c3);
            let b0 = v0 + v1;
            let b1 = v0 - v1;
            let b2 = v2 + v3;
            let b3 = v2 - v3;
            (b0 + b2).store_slice(c0);
            (b1 + b3).store_slice(c1);
            (b0 - b2).store_slice(c2);
            (b1 - b3).store_slice(c3);
        }
    }

    let (first_half, second_half) = buf.split_at_mut(512);
    let (q0, q1) = first_half.split_at_mut(256);
    let (q2, q3) = second_half.split_at_mut(256);
    for (((c0, c1), c2), c3) in q0
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(q1.as_chunks_mut::<4>().0)
        .zip(q2.as_chunks_mut::<4>().0)
        .zip(q3.as_chunks_mut::<4>().0)
    {
        let v0 = f32x4::from_slice(neon, c0);
        let v1 = f32x4::from_slice(neon, c1);
        let v2 = f32x4::from_slice(neon, c2);
        let v3 = f32x4::from_slice(neon, c3);
        let b0 = v0 + v1;
        let b1 = v0 - v1;
        let b2 = v2 + v3;
        let b3 = v2 - v3;
        let out0 = (b0 + b2) * norm;
        let out1 = (b1 + b3) * norm;
        let out2 = (b0 - b2) * norm;
        let out3 = (b1 - b3) * norm;
        out_finite &= out0.is_finite() & out1.is_finite() & out2.is_finite() & out3.is_finite();
        out0.store_slice(c0);
        out1.store_slice(c1);
        out2.store_slice(c2);
        out3.store_slice(c3);
    }
    if !out_finite.all_true() {
        return Err(invalid("nonfinite kernel output"));
    }
    Ok(())
}

#[cfg(feature = "experimental-neon")]
fn rms_norm_sign_wht_1024_buf<const PINNED: bool>(
    input: &[f32; 1024],
    weight: &[f32; 1024],
    rms_scale: f32,
    signs: Option<&[f32; 1024]>,
    mut norm_out: Option<&mut [f32; 1024]>,
    buf: &mut [f32; 1024],
) -> Result<()> {
    if !rms_scale.is_finite() {
        return Err(invalid("nonfinite RMSNorm scale"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(neon) = fearless_simd::Level::baseline().as_neon() {
        return rms_norm_sign_wht_1024_neon::<PINNED>(
            neon, input, weight, rms_scale, signs, norm_out, buf,
        );
    }
    for (i, ((&x, &w), dst)) in input.iter().zip(weight).zip(buf.iter_mut()).enumerate() {
        let scaled = if PINNED {
            (x * w) * rms_scale
        } else {
            (x * rms_scale) * w
        };
        if !scaled.is_finite() {
            return Err(invalid("nonfinite tensor or activation value"));
        }
        if let Some(out) = norm_out.as_deref_mut() {
            out[i] = scaled;
        }
        let signed = signs.map_or(scaled, |s| scaled * s[i]);
        if !signed.is_finite() {
            return Err(invalid("nonfinite tensor or activation value"));
        }
        *dst = signed;
    }
    let mut step = 1_usize;
    while step < 1024 {
        for chunk in buf.chunks_exact_mut(step * 2) {
            let (left, right) = chunk.split_at_mut(step);
            for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                let x = *a;
                let y = *b;
                *a = x + y;
                *b = x - y;
            }
        }
        step *= 2;
    }
    for value in buf.iter_mut() {
        *value *= 0.03125_f32;
        if !value.is_finite() {
            return Err(invalid("nonfinite kernel output"));
        }
    }
    Ok(())
}

/// Fuses weighted `RMSNorm` scaling, optional ±1 sign flip, 10-stage `WHT-1024`,
/// and `PQ2` (`Q8_K`-equivalent) quantization into one zero-allocation pass,
/// keeping the 4 KiB block hot in L1D.
///
/// # Errors
/// Rejects nonfinite `rms_scale`, inputs, weights, signs, transform outputs, or
/// out-of-range quantized codes.
#[cfg(feature = "experimental-neon")]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Ready for fused block-1024 activation prep callers outside this module's owned files."
    )
)]
pub(crate) fn rms_norm_sign_wht_1024_to_pq2<const PINNED: bool>(
    input: &[f32; 1024],
    weight: &[f32; 1024],
    rms_scale: f32,
    signs: Option<&[f32; 1024]>,
    norm_out: Option<&mut [f32; 1024]>,
) -> Result<[bonsai_neon_dot::Pq2Activation; 8]> {
    let mut buf = [0.0_f32; 1024];
    rms_norm_sign_wht_1024_buf::<PINNED>(input, weight, rms_scale, signs, norm_out, &mut buf)?;
    bonsai_neon_dot::quantize_pq2_block_1024::<PINNED>(&buf)
        .ok_or_else(|| invalid("nonfinite tensor or activation value"))
}

/// Fuses weighted `RMSNorm` scaling, optional ±1 sign flip, 10-stage `WHT-1024`,
/// and `Q8_0` quantization into one zero-allocation pass, keeping the 4 KiB block
/// hot in L1D.
///
/// # Errors
/// Rejects nonfinite `rms_scale`, inputs, weights, signs, transform outputs, or
/// out-of-range quantized codes.
#[cfg(feature = "experimental-neon")]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Ready for fused block-1024 activation prep callers outside this module's owned files."
    )
)]
pub(crate) fn rms_norm_sign_wht_1024_to_q8_0<const PINNED: bool, const NATIVE_SCALE: bool>(
    input: &[f32; 1024],
    weight: &[f32; 1024],
    rms_scale: f32,
    signs: Option<&[f32; 1024]>,
    norm_out: Option<&mut [f32; 1024]>,
) -> Result<[super::Q8Block; 32]> {
    let mut buf = [0.0_f32; 1024];
    rms_norm_sign_wht_1024_buf::<PINNED>(input, weight, rms_scale, signs, norm_out, &mut buf)?;
    let raw = bonsai_neon_dot::quantize_q8_0_block_1024::<PINNED, NATIVE_SCALE>(&buf)
        .ok_or_else(|| invalid("nonfinite tensor or activation value"))?;
    Ok(raw.map(|(scale, sum, values)| super::Q8Block { scale, sum, values }))
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::{silu_in_place, swiglu_in_place, swiglu_into};

    #[derive(Deserialize)]
    struct Capture {
        runtime_commit: String,
        ggml_cpu_sha256: String,
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        name: String,
        input_bits: Vec<u32>,
        weight_bits: Vec<u32>,
        silu_bits: Vec<u32>,
        swiglu_bits: Vec<u32>,
    }

    fn assert_native(actual: &[f32], expected: &[u32], case: &str) {
        assert_eq!(actual.len(), expected.len(), "{case}");
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            if f32::from_bits(expected).is_nan() {
                assert!(actual.is_nan(), "{case}, element {index}");
            } else {
                assert_eq!(actual.to_bits(), expected, "{case}, element {index}");
            }
        }
    }

    #[test]
    fn pinned_activations_match_native_random_tails_and_finite_edges() -> crate::Result<()> {
        let capture: Capture = serde_json::from_str(include_str!(
            "../../tests/fixtures/swift-activation-parity.json"
        ))?;
        assert_eq!(
            capture.runtime_commit,
            "73bfe6cc485554822f80c473a3c0c4f25e80f41b"
        );
        assert_eq!(
            capture.ggml_cpu_sha256,
            "701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab"
        );
        for case in capture.cases {
            let gate = case
                .input_bits
                .into_iter()
                .map(f32::from_bits)
                .collect::<Vec<_>>();
            let up = case
                .weight_bits
                .into_iter()
                .map(f32::from_bits)
                .collect::<Vec<_>>();
            let mut unary = gate.clone();
            silu_in_place(&mut unary);
            assert_native(&unary, &case.silu_bits, &case.name);
            let mut inplace = up.clone();
            swiglu_in_place(&gate, &mut inplace)?;
            assert_native(&inplace, &case.swiglu_bits, &case.name);
            let mut output = vec![99.0; up.len()];
            swiglu_into(&gate, &up, &mut output)?;
            assert_native(&output, &case.swiglu_bits, &case.name);
        }
        Ok(())
    }

    #[test]
    fn pinned_swiglu_rejects_mismatched_rows_before_mutation() {
        let mut output = [99.0];
        assert!(swiglu_in_place(&[], &mut output).is_err());
        assert_eq!(output[0].to_bits(), 99.0_f32.to_bits());
        assert!(swiglu_into(&[1.0], &[], &mut output).is_err());
        assert_eq!(output[0].to_bits(), 99.0_f32.to_bits());
    }

    #[cfg(feature = "experimental-neon")]
    #[test]
    fn fused_block_1024_rmsnorm_sign_wht_quant_matches_unfused_zero_ulp() -> crate::Result<()> {
        let input: [f32; 1024] = std::array::from_fn(|i| {
            let v = [-1.25_f32, 0.5, 2.75, -0.125, 0.0, -0.0, 3.5, -2.0][i % 8];
            v + f32::from(u8::try_from(i % 13).unwrap_or(0)) * 0.0625
        });
        let weight: [f32; 1024] =
            std::array::from_fn(|i| [1.0_f32, 0.75, -0.5, 1.25, 0.5][i % 5]);
        let signs: [f32; 1024] =
            std::array::from_fn(|i| if (i * 7 + 3) % 3 == 0 { -1.0 } else { 1.0 });

        for rms_scale in [0.25_f32, 0.0, -0.0] {
            for use_signs in [None, Some(&signs)] {
                let mut unfused_norm = [0.0_f32; 1024];
                let mut unfused_wht = [0.0_f32; 1024];
                for i in 0..1024 {
                    let s = (input[i] * weight[i]) * rms_scale;
                    unfused_norm[i] = s;
                    unfused_wht[i] = use_signs.map_or(s, |sg| s * sg[i]);
                }
                let mut step = 1_usize;
                while step < 1024 {
                    for chunk in unfused_wht.chunks_exact_mut(step * 2) {
                        let (l, r) = chunk.split_at_mut(step);
                        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
                            let x = *a;
                            let y = *b;
                            *a = x + y;
                            *b = x - y;
                        }
                    }
                    step *= 2;
                }
                for v in &mut unfused_wht {
                    *v *= 0.03125_f32;
                }

                let mut fused_norm = [0.0_f32; 1024];
                let got_pq2 = super::rms_norm_sign_wht_1024_to_pq2::<true>(
                    &input,
                    &weight,
                    rms_scale,
                    use_signs,
                    Some(&mut fused_norm),
                )?;
                for (a, b) in fused_norm.iter().zip(&unfused_norm) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                for (q, quarter) in unfused_wht.as_chunks::<256>().0.iter().enumerate() {
                    let exp = bonsai_neon_dot::quantize_pq2_activation_pair(quarter, true)
                        .ok_or_else(|| crate::invalid("expected finite pq2 quarter"))?;
                    for half in 0..2 {
                        assert_eq!(got_pq2[q * 2 + half].scale.to_bits(), exp[half].scale.to_bits());
                        assert_eq!(got_pq2[q * 2 + half].values, exp[half].values);
                        assert_eq!(got_pq2[q * 2 + half].sum, exp[half].sum);
                    }
                }

                let got_q8 = super::rms_norm_sign_wht_1024_to_q8_0::<true, true>(
                    &input,
                    &weight,
                    rms_scale,
                    use_signs,
                    None,
                )?;
                let exp_q8 = bonsai_neon_dot::quantize_q8_0_block_1024::<true, true>(&unfused_wht)
                    .ok_or_else(|| crate::invalid("expected finite q8_0"))?;
                for (a, b) in got_q8.iter().zip(&exp_q8) {
                    assert_eq!(a.scale.to_bits(), b.0.to_bits());
                    assert_eq!(a.sum.to_bits(), b.1.to_bits());
                    assert_eq!(a.values, b.2);
                }
            }
        }

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                super::rms_norm_sign_wht_1024_to_pq2::<true>(
                    &input, &weight, bad, None, None,
                )
                .is_err()
            );
            assert!(
                super::rms_norm_sign_wht_1024_to_q8_0::<true, true>(
                    &input, &weight, bad, None, None,
                )
                .is_err()
            );
            let mut bad_in = input;
            bad_in[1023] = bad;
            assert!(
                super::rms_norm_sign_wht_1024_to_pq2::<false>(
                    &bad_in, &weight, 0.25, None, None,
                )
                .is_err()
            );
            assert!(
                super::rms_norm_sign_wht_1024_to_q8_0::<false, false>(
                    &bad_in, &weight, 0.25, None, None,
                )
                .is_err()
            );
        }
        Ok(())
    }
}
